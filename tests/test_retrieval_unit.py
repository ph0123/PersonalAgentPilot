"""Hybrid fusion logic, with both retrievers replaced by fakes."""

from types import SimpleNamespace

import pytest

from papilot import retrieval
from papilot.retrieval import Hit, tokenize


def _row(cid: str, text: str, domain: str = "protocols") -> dict:
    return {
        "id": cid,
        "text": text,
        "metadata": {"domain": domain, "source": f"{cid}.txt", "page": 3, "url": ""},
    }


@pytest.fixture
def fake_index(monkeypatch):
    """Vector search nominates A, B; BM25 nominates C, B.

    True scores:        A     B     C
      cosine            0.9   0.5   0.7   (C is just outside the vector top-N)
      BM25              0.0   6.0   9.0
    """
    rows = {c: _row(c, f"text {c}") for c in "ABC"}
    cosine = {"A": 0.9, "B": 0.5, "C": 0.7}

    def candidates(collection, query_vector, n):
        return [(c, rows[c]["text"], rows[c]["metadata"], cosine[c]) for c in "AB"]

    fake_bm25 = SimpleNamespace(
        scores=lambda query: {"C": 9.0, "B": 6.0}, row=lambda chunk_id: rows[chunk_id]
    )
    monkeypatch.setattr(retrieval, "target_collections", lambda d, p, *_: ["docs_protocols"])
    monkeypatch.setattr(
        retrieval, "get_embeddings", lambda: SimpleNamespace(embed_query=lambda q: [1.0])
    )
    monkeypatch.setattr(retrieval, "_vector_candidates", candidates)
    monkeypatch.setattr(retrieval, "_vector_scores", lambda c, ids, q: {i: cosine[i] for i in ids})
    monkeypatch.setattr(retrieval, "_bm25", lambda c: fake_bm25)


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("What is the PRACK method in RFC 3262?") == ["prack", "method", "rfc", "3262"]


def test_citation_format():
    assert (
        Hit("x", "t", "protocols", "rfc3261.txt", 12, "").citation
        == "[protocols/rfc3261.txt, p.12]"
    )
    assert Hit("x", "t", "protocols", "mqtt.html", 0, "").citation == "[protocols/mqtt.html]"


def test_vector_only_ranks_by_similarity(fake_index):
    assert [h.chunk_id for h in retrieval.search("q", alpha=1.0, k=3)] == ["A", "B"]


def test_bm25_only_ranks_by_keyword_score(fake_index):
    assert [h.chunk_id for h in retrieval.search("q", alpha=0.0, k=3)] == ["C", "B"]


def test_hybrid_scores_every_candidate_on_both_signals(fake_index):
    hits = retrieval.search("q", alpha=0.5, k=3)
    by_id = {h.chunk_id: h for h in hits}
    # C was nominated only by BM25, but still gets its real cosine (0.7), not 0.
    # score = cosine * (1 + bm25 / best bm25 in the collection)   [alpha 0.5 -> boost 1]
    assert by_id["C"].vector_score == pytest.approx(0.7)
    assert by_id["C"].score == pytest.approx(0.7 * (1 + 9 / 9))
    assert by_id["A"].score == pytest.approx(0.9)  # no keyword match: cosine alone
    assert by_id["B"].score == pytest.approx(0.5 * (1 + 6 / 9), abs=1e-3)
    assert [h.chunk_id for h in hits] == ["C", "A", "B"]


def test_keyword_noise_cannot_outrank_a_strong_semantic_match(monkeypatch):
    """Regression: fan-out over a big corpus and a one-document collection.

    The question is answered by the only chunk of `docs_mydocs` (cosine 0.82;
    BM25 is 0 there - a one-document corpus has no usable IDF). A chunk of the
    big corpus shares filler words with the question (top BM25) but is
    semantically unrelated (cosine 0.13). The semantic match must win.
    """
    rows = {"big": _row("big", "filler", "protocols"), "mine": _row("mine", "answer", "mydocs")}
    cosine = {"big": 0.13, "mine": 0.82}
    keyword = {"docs_protocols": {"big": 12.6}, "docs_mydocs": {}}
    member = {"docs_protocols": "big", "docs_mydocs": "mine"}

    monkeypatch.setattr(retrieval, "target_collections", lambda d, p, *_: list(member))
    monkeypatch.setattr(
        retrieval, "get_embeddings", lambda: SimpleNamespace(embed_query=lambda q: [1.0])
    )
    monkeypatch.setattr(
        retrieval,
        "_vector_candidates",
        lambda c, q, n: [(member[c], "t", rows[member[c]]["metadata"], cosine[member[c]])],
    )
    monkeypatch.setattr(retrieval, "_vector_scores", lambda c, ids, q: {i: cosine[i] for i in ids})
    monkeypatch.setattr(
        retrieval,
        "_bm25",
        lambda c: SimpleNamespace(scores=lambda q: keyword[c], row=lambda i: rows[i]),
    )
    hits = retrieval.search("q", alpha=0.5, k=2)
    assert [h.chunk_id for h in hits] == ["mine", "big"]
    assert hits[0].domain == "mydocs"


def test_k_limits_the_result(fake_index):
    assert len(retrieval.search("q", alpha=0.5, k=1)) == 1


def test_no_collections_means_no_results(monkeypatch):
    monkeypatch.setattr(retrieval, "target_collections", lambda d, p, *_: [])
    assert retrieval.search("anything") == []
