"""One Qdrant collection, private documents and a single publication point per document."""

import logging
import threading
import uuid
from dataclasses import asdict

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HasIdCondition,
    IsEmptyCondition,
    MatchAny,
    MatchValue,
    PayloadField,
    PointStruct,
    UpdateMode,
    UpdateStatus,
    VectorParams,
)

from app.auth import Principal
from app.chunking import Chunk

# Unrepresentable by the API key grammar. Local evaluation never joins an API namespace.
OFFLINE = Principal("@offline", "@offline")
log = logging.getLogger(__name__)


class VersionConflict(Exception):
    """A conditional mutation no longer targets the observed document."""


class WriteIncomplete(Exception):
    """Qdrant did not confirm a complete write."""


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def equals(key: str, value: str) -> FieldCondition:
    return FieldCondition(key=key, match=MatchValue(value=value))


class ChunkStore:
    def __init__(self, client: QdrantClient, collection: str = "chunks") -> None:
        self.client = client
        self.collection = collection
        self.principal = OFFLINE
        # One writer process. Prevent cleanup racing a reader between manifest and chunk reads.
        self.lock = threading.RLock()

    def scoped(self, principal: Principal) -> "ChunkStore":
        view = ChunkStore(self.client, self.collection)
        view.principal = principal
        view.lock = self.lock
        return view

    def _filter(self, kind: str, doc_id: str | None = None) -> Filter:
        must = [equals(k, v) for k, v in asdict(self.principal).items()]
        must.append(equals("kind", kind))
        if doc_id is not None:
            must.append(equals("doc_id", doc_id))
        return Filter(must=must)

    def _scroll(self, selector: Filter, fields: list[str] | None = None) -> list[dict]:
        out = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                scroll_filter=selector,
                limit=256,
                offset=offset,
                with_vectors=False,
                with_payload=fields or True,
            )
            out.extend(p.payload for p in points)
            if offset is None:
                return out

    def manifests(self, doc_id: str | None = None) -> list[dict]:
        with self.lock:
            if not self.client.collection_exists(self.collection):
                return []
            return self._scroll(self._filter("manifest", doc_id))

    def list_documents(self) -> dict[str, int]:
        return dict(sorted((m["doc_id"], m["chunks"]) for m in self.manifests()))

    def count(self, doc_id: str | None = None) -> int:
        return sum(m["chunks"] for m in self.manifests(doc_id))

    def _write(
        self,
        points: list[PointStruct],
        *,
        mode: UpdateMode | None = None,
        condition: Filter | None = None,
    ) -> None:
        result = self.client.upsert(
            self.collection, points=points, wait=True, update_mode=mode, update_filter=condition
        )
        if result.status != UpdateStatus.COMPLETED:
            raise WriteIncomplete

    def _remove(self, selector: Filter) -> None:
        result = self.client.delete(
            self.collection,
            points_selector=FilterSelector(filter=selector),
            wait=True,
        )
        if result.status != UpdateStatus.COMPLETED:
            raise WriteIncomplete

    def _cleanup(self, doc_id: str, keep: str | None = None) -> None:
        # Only unreachable versions. A failed cleanup can be retried on the next replacement.
        selector = self._filter("chunk", doc_id)
        try:
            # A delayed deletion must never match a version created after this call.
            versions = {p["version"] for p in self._scroll(selector, ["version"])}
            versions.discard(keep)
            if versions:
                selector.must.append(
                    FieldCondition(key="version", match=MatchAny(any=list(versions)))
                )
                self._remove(selector)
        except (ApiException, WriteIncomplete):
            log.warning("Inactive chunk cleanup pending")

    def evidence_id(self, hit: dict) -> str:
        mid = point_id(
            f"manifest:{self.principal.tenant_id}:{self.principal.owner_id}:{hit['doc_id']}"
        )
        return point_id(f"{mid}:{hit['version']}:{hit['chunk_id']}")

    def evidence(self, ref: str) -> dict | None:
        with self.lock:
            selector = self._filter("chunk")
            selector.must.append(HasIdCondition(has_id=[ref]))
            if not self.client.collection_exists(self.collection):
                return None
            rows = self._scroll(selector)
            if not rows:
                return None
            row = rows[0]
            active = self.manifests(row["doc_id"])
            if not active or active[0]["active"] != row["version"] or self.evidence_id(row) != ref:
                return None
            return {k: row.get(k) for k in ("doc_id", "page", "version", "region", "text")}

    def delete_document(self, doc_id: str, expected: str | None = None) -> bool:
        with self.lock:
            manifests = self.manifests(doc_id)
            if not manifests:
                return False
            if expected is not None and manifests[0]["active"] != expected:
                raise VersionConflict
            target = self._filter("manifest", doc_id)
            target.must.append(equals("active", manifests[0]["active"]))
            self._remove(target)
            # COMPLETED can mean zero matches. A timed-out publication may have
            # won the race. Keep its chunks and tell the caller to retry.
            if self.manifests(doc_id):
                raise WriteIncomplete
            self._cleanup(doc_id)
            return True

    def replace(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
        region: str | None,
        expected: str | None = None,
    ) -> None:
        doc_id = chunks[0].doc_id
        if any(c.doc_id != doc_id for c in chunks):
            raise ValueError("mixed documents")
        version = uuid.uuid4().hex
        owner = asdict(self.principal)
        manifest_id = point_id(
            f"manifest:{self.principal.tenant_id}:{self.principal.owner_id}:{doc_id}"
        )
        if len(vectors) != len(chunks) or not vectors[0]:
            raise WriteIncomplete
        dim = len(vectors[0])
        if any(len(v) != dim for v in vectors):
            raise WriteIncomplete
        with self.lock:
            if expected is not None:
                current = self.manifests(doc_id)
                if (current[0]["active"] if current else "") != expected:
                    raise VersionConflict
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    self.collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
                )
            try:
                for start in range(0, len(chunks), 32):
                    self._write(
                        [
                            PointStruct(
                                id=point_id(f"{manifest_id}:{version}:{c.chunk_id}"),
                                vector=v,
                                payload={
                                    **owner,
                                    "kind": "chunk",
                                    "version": version,
                                    "chunk_id": c.chunk_id,
                                    "doc_id": doc_id,
                                    "page": c.page,
                                    "text": c.text,
                                    "region": region,
                                },
                            )
                            for c, v in zip(
                                chunks[start : start + 32], vectors[start : start + 32], strict=True
                            )
                        ]
                    )
                staged = self._filter("chunk", doc_id)
                staged.must.append(equals("version", version))
                if self.client.count(self.collection, count_filter=staged, exact=True).count != len(
                    chunks
                ):
                    raise WriteIncomplete
            except Exception:
                # Publication hasn't started yet, so this UUID is safe to discard.
                failed = self._filter("chunk", doc_id)
                failed.must.append(equals("version", version))
                try:
                    self._remove(failed)
                except (ApiException, WriteIncomplete):
                    log.warning("Staged chunk cleanup pending")
                raise
            self._publish(manifest_id, doc_id, version, dim, len(chunks), expected)
            self._cleanup(doc_id, keep=version)

    def _publish(
        self,
        manifest_id: str,
        doc_id: str,
        version: str,
        dim: int,
        count: int,
        expected: str | None = None,
    ) -> None:
        # Reserve new IDs with an invisible marker. A delayed first write may only create
        # a marker, never resurrect a deleted document. Each replacement must match its
        # predecessor, even if the request times out and reaches Qdrant after a retry.
        def marker(kind: str, active: str, chunks: int) -> PointStruct:
            return PointStruct(
                id=manifest_id,
                vector=[0.0] * dim,
                payload={
                    **asdict(self.principal),
                    "kind": kind,
                    "doc_id": doc_id,
                    "active": active,
                    "chunks": chunks,
                },
            )

        previous = self.manifests(doc_id)
        if expected is not None and (previous[0]["active"] if previous else "") != expected:
            raise VersionConflict
        if not previous:
            self._write([marker("pending", uuid.uuid4().hex, 0)], mode=UpdateMode.INSERT_ONLY)
            previous = self._scroll(self._filter("pending", doc_id))
        if len(previous) != 1:
            raise WriteIncomplete
        condition = self._filter(previous[0]["kind"], doc_id)
        condition.must.append(equals("active", previous[0]["active"]))
        # A lost acknowledgement is ambiguous. Never remove staged chunks on this path.
        self._write(
            [marker("manifest", version, count)], mode=UpdateMode.UPDATE_ONLY, condition=condition
        )
        # A completed conditional update can have matched zero points.
        published = self.manifests(doc_id)
        if not published or published[0]["active"] != version:
            raise WriteIncomplete

    def _active(self, doc_id: str | None) -> Filter | None:
        versions = [m["active"] for m in self.manifests(doc_id)]
        if not versions:
            return None
        selector = self._filter("chunk", doc_id)
        selector.must.append(FieldCondition(key="version", match=MatchAny(any=versions)))
        return selector

    def search(
        self,
        vector: list[float],
        k: int = 5,
        doc_id: str | None = None,
        regions: list[str] | None = None,
    ) -> list[dict]:
        with self.lock:
            selector = self._active(doc_id)
            if selector is None:
                return []
            if regions is not None:
                selector.must.append(
                    Filter(
                        should=[
                            FieldCondition(key="region", match=MatchAny(any=regions)),
                            IsEmptyCondition(is_empty=PayloadField(key="region")),
                        ]
                    )
                )
            hits = self.client.query_points(
                self.collection,
                query=vector,
                limit=k,
                query_filter=selector,
            ).points
            return [{"score": h.score, **h.payload} for h in hits]

    def all_chunks(self) -> list[dict]:
        with self.lock:
            selector = self._active(None)
            return self._scroll(selector) if selector else []
