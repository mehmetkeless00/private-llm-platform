"""Upload pipeline: file -> pages -> chunks -> vectors -> Qdrant."""

from dataclasses import dataclass

from app.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE, chunk_pages
from app.documents import DocumentTooLarge, InvalidDocument, read_pages
from app.embeddings import Embedder
from app.store import ChunkStore

MAX_OWNER_CHUNKS = 4096
MAX_CHUNKS = 512
MAX_CHUNK_CHARS = 8192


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
    expected: str | None = None,
) -> IngestResult:
    pages = read_pages(filename, data)
    chunks = chunk_pages(doc_id, pages, size=size, overlap=overlap)
    if not chunks:
        raise InvalidDocument("no extractable text")
    if len(chunks) > MAX_CHUNKS or any(len(c.text) > MAX_CHUNK_CHARS for c in chunks):
        raise DocumentTooLarge("too many chunks or chunk too long")
    # The API admits one upload at a time. Replacing a document frees its previous quota.
    others = sum(n for name, n in store.list_documents().items() if name != doc_id)
    if others + len(chunks) > MAX_OWNER_CHUNKS:
        raise DocumentTooLarge("owner chunk quota exceeded")
    vectors = embedder.embed([c.text for c in chunks])
    store.replace(chunks, vectors, region, expected)
    return IngestResult(
        doc_id=doc_id,
        pages=len(pages),
        empty_pages=sum(1 for p in pages if not p.strip()),
        chunks=len(chunks),
    )
