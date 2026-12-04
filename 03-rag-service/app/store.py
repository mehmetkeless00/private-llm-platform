"""Qdrant storage for chunks: one point per chunk, payload = source info for citations."""

import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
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

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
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
                    },
                )
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )

    def search(self, vector: list[float], k: int = 5, doc_id: str | None = None) -> list[dict]:
        hits = self.client.query_points(
            self.collection,
            query=vector,
            limit=k,
            query_filter=self._doc_filter(doc_id) if doc_id else None,
        ).points
        return [{"score": h.score, **h.payload} for h in hits]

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

    @staticmethod
    def _doc_filter(doc_id: str) -> Filter:
        return Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
