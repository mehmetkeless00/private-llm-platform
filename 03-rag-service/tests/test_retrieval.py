import pytest

from app.bm25 import BM25, tokenize
from app.ingest import ingest
from app.regions import detect_regions
from app.retrieval import RetrievalConfig, Retriever, rrf


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("In New South Wales, how much bond?", ["au-nsw"]),  # not also "wales" -> uk
        ("Rent increase notice in Wales?", ["uk"]),
        ("In Queensland, how often can rent go up?", ["au-qld"]),
        ("What is the bond in Australia?", ["au-nsw", "au-qld", "au-vic"]),
        ("In the US, radon testing?", ["us"]),
        ("Can my landlord evict us?", None),  # lowercase "us" is a pronoun
        ("NZ pet bond?", ["nz"]),
        ("In Scotland, rent increase notice?", ["scot"]),
        ("How do I list my flat on Airbnb?", None),
    ],
)
def test_detect_regions(question, expected):
    assert detect_regions(question) == expected


def test_tokenize_drops_stopwords_keeps_numbers():
    assert tokenize("What is the Form 4A notice?") == ["form", "4a", "notice"]


def chunk(cid, doc_id, region, text):
    return {"chunk_id": cid, "doc_id": doc_id, "region": region, "text": text}


def chunks():
    return [
        chunk("a", "nsw", "au-nsw", "rent increase 60 days notice"),
        chunk("b", "vic", "au-vic", "rent increase 90 days notice"),
        chunk("c", "gen", None, "mold and moisture"),
        chunk("d", "vic", "au-vic", "bond lodgement form"),
    ]


def test_bm25_rare_term_wins():
    hits = BM25(chunks()).search("90 days rent increase", k=4)
    assert [h["chunk_id"] for h in hits][:2] == ["b", "a"]
    assert all(h["chunk_id"] in {"a", "b"} for h in hits)  # zero-score chunks are dropped


def test_bm25_region_filter_keeps_general_documents():
    hits = BM25(chunks()).search("rent notice mold", k=4, regions=["au-nsw"])
    assert {h["chunk_id"] for h in hits} == {"a", "c"}


def test_rrf_rewards_agreement():
    x, y, z = ({"chunk_id": c} for c in "xyz")
    fused = rrf([[x, y], [z, y]])
    assert fused[0]["chunk_id"] == "y"  # in both lists beats first place in one


def test_config_validation_and_name():
    assert RetrievalConfig("hybrid", region_filter=True, rerank=True).name == (
        "hybrid+region+rerank"
    )
    with pytest.raises(ValueError):
        RetrievalConfig("sparse")


class ReverseReranker:
    def rerank(self, question, hits):
        return list(reversed(hits))


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_retriever_region_filter_end_to_end(embedder, store, mode):
    ingest("nsw", "n.txt", b"rent increase needs 60 days notice", embedder, store, region="au-nsw")
    ingest("vic", "v.txt", b"rent increase needs 90 days notice", embedder, store, region="au-vic")
    r = Retriever(embedder, store, RetrievalConfig(mode, region_filter=True))
    hits = r.search("In Victoria, rent increase notice?", k=5)
    assert {h["doc_id"] for h in hits} == {"vic"}


def test_retriever_rerank_and_invalidate(embedder, store):
    ingest("a", "a.txt", b"rent increase notice", embedder, store)
    r = Retriever(embedder, store, RetrievalConfig("bm25", rerank=True), ReverseReranker())
    assert [h["doc_id"] for h in r.search("rent", k=3)] == ["a"]
    ingest("b", "b.txt", b"rent rent rent", embedder, store)
    assert len(r.search("rent", k=3)) == 2  # manifest change refreshes the cache
    r.invalidate()
    assert len(r.search("rent", k=3)) == 2


def test_rerank_needs_reranker(embedder, store):
    with pytest.raises(ValueError):
        Retriever(embedder, store, RetrievalConfig(rerank=True))


def test_no_indexable_terms():
    assert BM25([chunk("a", "a", None, "the and it")]).search("lease", k=1) == []
