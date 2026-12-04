import io

import pytest
from pypdf import PdfWriter

from app.documents import UnsupportedDocument, read_pages
from app.ingest import ingest


def blank_pdf(pages: int) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_read_text_file_is_one_page():
    assert read_pages("a.txt", "héllo".encode()) == ["héllo"]


def test_read_pdf_pages_scanned_pages_are_empty():
    assert read_pages("scan.PDF", blank_pdf(2)) == ["", ""]


def test_unsupported_type():
    with pytest.raises(UnsupportedDocument):
        read_pages("photo.jpg", b"")


def test_ingest_stores_chunks_with_sources(embedder, store):
    text = " ".join(f"word{i}" for i in range(50)).encode()
    result = ingest("doc1", "doc1.txt", text, embedder, store, size=20, overlap=5)
    assert (result.pages, result.chunks) == (1, 3)
    hits = store.search(embedder.embed_one("word0 word1"), k=1)
    assert hits[0]["chunk_id"] == "doc1:p1:c0" and hits[0]["page"] == 1


def test_reupload_replaces_old_chunks(embedder, store):
    long = " ".join(f"w{i}" for i in range(100)).encode()
    ingest("doc1", "doc1.txt", long, embedder, store, size=20, overlap=0)
    assert store.count("doc1") == 5
    ingest("doc1", "doc1.txt", b"short new version", embedder, store, size=20, overlap=0)
    assert store.count("doc1") == 1  # no leftovers from the old version


def test_search_can_filter_by_document(embedder, store):
    ingest("a", "a.txt", b"deposit rules for tenants", embedder, store)
    ingest("b", "b.txt", b"deposit rules for tenants", embedder, store)
    hits = store.search(embedder.embed_one("deposit"), k=5, doc_id="b")
    assert {h["doc_id"] for h in hits} == {"b"}


def test_empty_pdf_ingests_zero_chunks(embedder, store):
    result = ingest("scan", "scan.pdf", blank_pdf(3), embedder, store)
    assert (result.pages, result.empty_pages, result.chunks) == (3, 3, 0)


HTML = b"""<html><head><title>T</title><script>var x = 1;</script></head><body>
<header>Site menu</header>
<main>
  <h1>Guide</h1><p>Intro text.</p>
  <h2>Deposits</h2><p>Deposits are protected.</p><ul><li>Within 30 days</li></ul>
  <h2>Pets</h2><p>Ask your landlord.</p><nav>Related links</nav>
</main>
<footer>Cookies</footer></body></html>"""


def test_html_main_content_split_at_h2():
    pages = read_pages("guide.html", HTML)
    assert pages == [
        "Guide\nIntro text.",
        "Deposits\nDeposits are protected.\nWithin 30 days",
        "Pets\nAsk your landlord.",
    ]


def test_html_without_main_uses_body():
    pages = read_pages("x.htm", b"<body><p>Hello</p><h2>Two</h2><p>World</p></body>")
    assert pages == ["Hello", "Two\nWorld"]
