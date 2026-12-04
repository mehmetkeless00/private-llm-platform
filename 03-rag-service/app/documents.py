"""Read uploaded files into a list of page texts (pages[0] = page 1).

PDF: one entry per PDF page. HTML has no pages, so each <h2> section becomes a "page"
(section 1 = text before the first <h2>); citations then point to a section.
"""

import io
from html.parser import HTMLParser

from pypdf import PdfReader


class UnsupportedDocument(ValueError):
    pass


class _HtmlSections(HTMLParser):
    """Collect visible text of <main> (or <body> if there is no <main>), split at <h2>."""

    SKIP = {"script", "style", "nav", "header", "footer", "aside", "form", "noscript", "svg"}
    BLOCK = {"p", "li", "h1", "h2", "h3", "h4", "tr", "br", "div", "section", "dd", "dt"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[list[str]] = [[]]
        self.main_sections: list[list[str]] | None = None
        self.skip_depth = 0
        self.main_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.SKIP:
            self.skip_depth += 1
        elif tag == "main":
            self.main_depth += 1
            if self.main_sections is None:
                self.main_sections = [[]]
        elif tag == "h2" and not self.skip_depth:
            self._target().append([])  # new section starts with this heading
        if tag in self.BLOCK:
            self._add("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self.skip_depth:
            self.skip_depth -= 1
        elif tag == "main" and self.main_depth:
            self.main_depth -= 1
        if tag in self.BLOCK:
            self._add("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self._add(data)

    def _target(self) -> list[list[str]]:
        return self.main_sections if self.main_depth else self.sections

    def _add(self, text: str) -> None:
        self._target()[-1].append(text)

    def pages(self) -> list[str]:
        chosen = self.main_sections if self.main_sections is not None else self.sections
        texts = ["\n".join(line.strip() for line in "".join(s).splitlines() if line.strip())
                 for s in chosen]  # fmt: skip
        return [t for t in texts if t] or [""]


def read_pages(filename: str, data: bytes) -> list[str]:
    name = filename.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        # extract_text() returns "" for scanned pages (images, no text layer): no OCR here
        return [page.extract_text() or "" for page in reader.pages]
    if name.endswith((".html", ".htm")):
        parser = _HtmlSections()
        parser.feed(data.decode("utf-8", errors="replace"))
        return parser.pages()
    if name.endswith((".txt", ".md")):
        # Plain text has no pages: treat the whole file as page 1.
        return [data.decode("utf-8", errors="replace")]
    raise UnsupportedDocument(f"unsupported file type: {filename} (use .pdf, .html, .txt or .md)")
