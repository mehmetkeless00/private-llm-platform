"""Split documents into overlapping chunks that keep their source (doc, page).

Chunks never cross a page boundary, so every answer can cite an exact page.
Sizes are counted in words, a cheap stand-in for tokens (English: ~1.3 tokens per word).
"""

from dataclasses import dataclass

DEFAULT_SIZE = 200  # words per chunk (~260 tokens): one focused idea, fits any embedding model
DEFAULT_OVERLAP = 40  # words repeated from the previous chunk, so a sentence cut at the
# boundary still appears whole in one of the two chunks


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    page: int  # 1-based, as printed in PDF viewers
    index: int  # position of the chunk inside its page
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}:p{self.page}:c{self.index}"


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Sliding window over words: [0:size], [size-overlap : 2*size-overlap], ..."""
    if size <= 0:
        raise ValueError("size must be > 0")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and < size")
    words = text.split()  # also normalises whitespace and newlines from PDF extraction
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):  # this window already reached the end
            break
    return chunks


def chunk_pages(
    doc_id: str,
    pages: list[str],
    size: int = DEFAULT_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """pages[0] is page 1. Empty pages (scans, blank pages) produce no chunks."""
    return [
        Chunk(doc_id=doc_id, page=page_no, index=i, text=text)
        for page_no, page_text in enumerate(pages, start=1)
        for i, text in enumerate(split_words(page_text, size, overlap))
    ]
