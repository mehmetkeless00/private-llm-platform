"""Qdrant storage for chunks: one point per chunk, payload = source info for citations."""

import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    IsEmptyCondition,
    MatchAny,
    MatchValue,
    PayloadField,
    PointStruct,
    VectorParams,
)

from app.chunking import Chunk


def point_id(chunk_id: str) -> str:
    """Stable UUID from the chunk id: uploading the same document twice overwrites its
    points instead of creating duplicates (Qdrant ids must be ints or UUIDs)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class ChunkStore:
    def __init__(self, client: QdrantClient, collection: str = "chunks") -> None:
        self.client = client
        self.collection = collection

    def ensure_collection(self, dim: int) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def delete_document(self, doc_id: str) -> None:
        """Remove old chunks first: a new version may have fewer chunks than the old one."""
        if not self.client.collection_exists(self.collection):
            return
        self.client.delete(
            self.collection,
            points_selector=FilterSelector(filter=self._doc_filter(doc_id)),
        )

    def upsert(
        self, chunks: list[Chunk], vectors: list[list[float]], region: str | None = None
    ) -> None:
        self.client.upsert(
            self.collection,
            points=[
                PointStruct(
                    id=point_id(c.chunk_id),
                    vector=v,
                    payload={
                        "chunk_id": c.chunk_id,
                        "doc_id": c.doc_id,
                        "page": c.page,
                        "text": c.text,
                        "region": region,  # e.g. "uk", "au-nsw"; None = applies anywhere
                    },
                )
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )

    def search(
        self,
        vector: list[float],
        k: int = 5,
        doc_id: str | None = None,
        regions: list[str] | None = None,
    ) -> list[dict]:
        hits = self.client.query_points(
            self.collection,
            query=vector,
            limit=k,
            query_filter=self._filter(doc_id, regions),
        ).points
        return [{"score": h.score, **h.payload} for h in hits]

    def all_chunks(self) -> list[dict]:
        """Every chunk payload (for the in-memory BM25 index)."""
        if not self.client.collection_exists(self.collection):
            return []
        out: list[dict] = []
        offset = None
        while True:
            points, offset = self.client.scroll(self.collection, limit=256, offset=offset)
            out.extend(p.payload for p in points)
            if offset is None:
                return out

    def list_documents(self) -> dict[str, int]:
        """doc_id -> number of chunks. Scrolls all payloads: fine for hundreds of documents;
        a large corpus would keep a separate documents table instead."""
        if not self.client.collection_exists(self.collection):
            return {}
        counts: dict[str, int] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=256, offset=offset, with_payload=["doc_id"]
            )
            for p in points:
                counts[p.payload["doc_id"]] = counts.get(p.payload["doc_id"], 0) + 1
            if offset is None:
                return dict(sorted(counts.items()))

    def count(self, doc_id: str | None = None) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(
            self.collection,
            count_filter=self._doc_filter(doc_id) if doc_id else None,
        ).count

    @classmethod
    def _filter(cls, doc_id: str | None, regions: list[str] | None) -> Filter | None:
        must = []
        if doc_id:
            must.append(cls._doc_filter(doc_id))
        if regions is not None:
            # chunks of the asked region(s), plus documents without a region (general ones)
            must.append(
                Filter(
                    should=[
                        FieldCondition(key="region", match=MatchAny(any=regions)),
                        IsEmptyCondition(is_empty=PayloadField(key="region")),
                    ]
                )
            )
        return Filter(must=must) if must else None

    @staticmethod
    def _doc_filter(doc_id: str) -> Filter:
        return Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
