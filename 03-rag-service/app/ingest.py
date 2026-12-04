"""Upload pipeline: file -> pages -> chunks -> vectors -> Qdrant."""

from dataclasses import dataclass

from app.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE, chunk_pages
from app.documents import read_pages
from app.embeddings import Embedder
from app.store import ChunkStore


@dataclass
class IngestResult:
    doc_id: str
    pages: int
    empty_pages: int  # usually scanned pages without a text layer
    chunks: int


def ingest(
    doc_id: str,
    filename: str,
    data: bytes,
    embedder: Embedder,
    store: ChunkStore,
    size: int = DEFAULT_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    region: str | None = None,
) -> IngestResult:
    pages = read_pages(filename, data)
    chunks = chunk_pages(doc_id, pages, size=size, overlap=overlap)
    vectors = embedder.embed([c.text for c in chunks]) if chunks else []
    store.ensure_collection(embedder.dim)
    store.delete_document(doc_id)  # re-upload replaces the old version
    if chunks:
        store.upsert(chunks, vectors, region=region)
    return IngestResult(
        doc_id=doc_id,
        pages=len(pages),
        empty_pages=sum(1 for p in pages if not p.strip()),
        chunks=len(chunks),
    )
