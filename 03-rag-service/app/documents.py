"""Read uploaded files into a list of page texts (pages[0] = page 1)."""

import io

from pypdf import PdfReader


class UnsupportedDocument(ValueError):
    pass


def read_pages(filename: str, data: bytes) -> list[str]:
    name = filename.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        # extract_text() returns "" for scanned pages (images, no text layer): no OCR here
        return [page.extract_text() or "" for page in reader.pages]
    if name.endswith((".txt", ".md")):
        # Plain text has no pages: treat the whole file as page 1.
        return [data.decode("utf-8", errors="replace")]
    raise UnsupportedDocument(f"unsupported file type: {filename} (use .pdf, .txt or .md)")
