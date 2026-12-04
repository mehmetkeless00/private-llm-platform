import pytest

from app.chunking import chunk_pages, split_words


def words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


def test_short_text_is_one_chunk():
    assert split_words(words(5), size=10, overlap=2) == [words(5)]


def test_empty_text_has_no_chunks():
    assert split_words("  \n ", size=10, overlap=2) == []


def test_windows_overlap_and_cover_everything():
    chunks = split_words(words(25), size=10, overlap=3)
    # starts at 0, 7, 14, 21 -> last window reaches word 24
    assert [c.split()[0] for c in chunks] == ["w0", "w7", "w14", "w21"]
    assert chunks[0].split()[-3:] == chunks[1].split()[:3]  # 3 shared words
    assert chunks[-1].split()[-1] == "w24"


def test_no_tiny_duplicate_tail():
    # 10 words, size 10: exactly one chunk, not a second one with only overlap words
    assert len(split_words(words(10), size=10, overlap=3)) == 1


def test_whitespace_is_normalised():
    assert split_words("a\n\nb   c\t d", size=10, overlap=0) == ["a b c d"]


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_settings(size, overlap):
    with pytest.raises(ValueError):
        split_words("a b c", size=size, overlap=overlap)


def test_chunks_keep_page_and_never_cross_pages():
    chunks = chunk_pages("guide", [words(15), "", words(4)], size=10, overlap=2)
    assert [(c.page, c.index) for c in chunks] == [(1, 0), (1, 1), (3, 0)]
    assert chunks[2].chunk_id == "guide:p3:c0"
