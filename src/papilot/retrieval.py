"""Hybrid retrieval: dense vectors (Chroma) + BM25, fused per query.

Why hybrid: protocol text is dense with acronyms, header names and numbers
("PRACK", "RFC 3550", "401"). Embeddings capture meaning but blur exact tokens;
BM25 is the opposite.

Fusion is multiplicative: ``score = cosine * (1 + w * bm25)``, where ``bm25`` is
scaled to [0, 1] within its own collection and ``w = (1 - alpha) / alpha``.
A keyword match *boosts* a chunk that is semantically plausible; it cannot
rescue one that is not. (An additive mix let chunks sharing only filler words
with the question - "days", "per", "year" - outrank a near-perfect semantic
match from a small collection; see tests/test_retrieval_unit.py.)

    python -m papilot.retrieval "how does SIP negotiate media ports" --domain protocols
"""

from __future__ import annotations

import argparse
import re
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from papilot.config import get_settings
from papilot.embeddings import get_embeddings
from papilot.registry import PERSONAL_PREFIX, visible
from papilot.store import (
    PRIVATE_PREFIX,
    PUBLIC_PREFIX,
    chunks_path,
    collection_name,
    existing_collections,
    get_client,
    get_vectorstore,
    read_chunks,
)

CANDIDATES_PER_RETRIEVER = 20

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by do does for from how in is it of on or that the this to "
    "what when where which who why with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(slots=True)
class Hit:
    chunk_id: str
    text: str
    domain: str
    source: str
    page: int
    url: str
    score: float = 0.0
    vector_score: float = 0.0
    bm25_score: float = 0.0
    private: bool = False

    @property
    def citation(self) -> str:
        page = f", p.{self.page}" if self.page else ""
        return f"[{self.domain}/{self.source}{page}]"

    def to_dict(self) -> dict:
        return {**asdict(self), "citation": self.citation}


class _Bm25Index:
    """In-memory BM25 over one collection's chunks (rebuilt from JSONL in ~1 s)."""

    def __init__(self, collection: str) -> None:
        self.rows = read_chunks(collection)
        self.position = {r["id"]: i for i, r in enumerate(self.rows)}
        self.bm25 = BM25Okapi([tokenize(r["text"]) for r in self.rows]) if self.rows else None

    def scores(self, query: str) -> dict[str, float]:
        """BM25 score of every chunk that matches at least one query term."""
        tokens = tokenize(query)
        if not self.bm25 or not tokens:
            return {}
        scores = self.bm25.get_scores(tokens)
        return {self.rows[i]["id"]: float(scores[i]) for i in np.flatnonzero(scores > 0)}

    def row(self, chunk_id: str) -> dict:
        return self.rows[self.position[chunk_id]]


def _bm25(collection: str) -> _Bm25Index:
    # keyed on the file's mtime and size: a re-index by any process rebuilds it
    path = chunks_path(collection)
    stat = path.stat() if path.exists() else None
    return _bm25_for(collection, (stat.st_mtime_ns, stat.st_size) if stat else None)


@lru_cache(maxsize=16)
def _bm25_for(collection: str, _file_version: tuple | None) -> _Bm25Index:
    return _Bm25Index(collection)


def clear_caches() -> None:
    """Call after (re-)ingest so the next query sees the new index."""
    _bm25_for.cache_clear()


def target_collections(
    domain: str | None, include_private: bool, personal: str | None = None
) -> list[str]:
    """Collections to search. Another user's personal domain is never among them."""
    existing = existing_collections()
    if domain and not visible(domain, personal):
        return []
    if domain:
        wanted = [collection_name(domain)]
        if include_private:
            wanted.append(collection_name(domain, private=True))
        return [c for c in wanted if c in existing]
    prefixes = (PUBLIC_PREFIX, PRIVATE_PREFIX) if include_private else (PUBLIC_PREFIX,)
    hidden = {
        c
        for c in existing
        if c.startswith(collection_name(PERSONAL_PREFIX)) and c != collection_name(personal or "")
    }
    return sorted(c for c in existing if c.startswith(prefixes) and c not in hidden)


def search(
    query: str,
    domain: str | None = None,
    k: int | None = None,
    alpha: float | None = None,
    include_private: bool | None = None,
    personal: str | None = None,
) -> list[Hit]:
    """Top-``k`` chunks for ``query``.

    Each retriever nominates its top-N candidates; then **every candidate gets
    both scores** before fusion. Without that second step, a chunk nominated
    only by BM25 would count as "vector score 0" even when its cosine similarity
    is just outside the vector top-N - which buries exactly the rare-term
    matches (a method name, an RFC number) that hybrid search exists to rescue.

    ``personal`` is the caller's own personal domain (``user_<id>``), if any: it is
    searched together with the shared domains, and nobody else's ever is.

    ``domain=None`` fans out over every ingested domain. Cosine similarity is
    comparable across collections, so it is used as-is. BM25 is not (its IDF
    depends on each corpus), so it is scaled within its collection and only
    ever acts as a boost on top of the cosine score.
    """
    s = get_settings()
    k = k or s.top_k
    alpha = s.hybrid_alpha if alpha is None else alpha
    include_private = s.include_private if include_private is None else include_private
    use_vectors, use_bm25 = alpha > 0, alpha < 1
    n = CANDIDATES_PER_RETRIEVER

    query_vector = get_embeddings().embed_query(query) if use_vectors else None
    hits: dict[str, Hit] = {}
    vector_raw: dict[str, float] = {}
    bm25_raw: dict[str, float] = {}
    bm25_scaled: dict[str, float] = {}

    for collection in target_collections(domain, include_private, personal):
        private = collection.startswith(PRIVATE_PREFIX)
        index = _bm25(collection)
        keyword = index.scores(query) if use_bm25 else {}
        best_keyword = max(keyword.values(), default=0.0)

        if use_vectors:
            for chunk_id, text, meta, similarity in _vector_candidates(collection, query_vector, n):
                hits[chunk_id] = _hit(chunk_id, text, meta, private)
                vector_raw[chunk_id] = similarity
                bm25_raw[chunk_id] = keyword.get(chunk_id, 0.0)
        if use_bm25:
            nominated = sorted(keyword, key=keyword.__getitem__, reverse=True)[:n]
            missing = [c for c in nominated if c not in hits]
            for chunk_id in missing:
                row = index.row(chunk_id)
                hits[chunk_id] = _hit(chunk_id, row["text"], row["metadata"], private)
                bm25_raw[chunk_id] = keyword[chunk_id]
            if use_vectors and missing:
                vector_raw.update(_vector_scores(collection, missing, query_vector))
        if best_keyword > 0:
            for chunk_id in keyword.keys() & hits.keys():
                bm25_scaled[chunk_id] = keyword[chunk_id] / best_keyword

    boost = (1 - alpha) / alpha if use_vectors else 0.0
    for chunk_id, hit in hits.items():
        cosine = max(vector_raw.get(chunk_id, 0.0), 0.0)
        keyword_part = bm25_scaled.get(chunk_id, 0.0)
        hit.vector_score = round(cosine, 4)
        hit.bm25_score = round(bm25_raw.get(chunk_id, 0.0), 4)
        hit.score = round(cosine * (1 + boost * keyword_part) if use_vectors else keyword_part, 4)
    return sorted(hits.values(), key=lambda h: h.score, reverse=True)[:k]


def _vector_candidates(collection: str, query_vector: list[float], n: int) -> list[tuple]:
    """Top-``n`` nearest chunks as ``(id, text, metadata, cosine similarity)``."""
    found = get_vectorstore(collection).similarity_search_by_vector_with_relevance_scores(
        query_vector, k=n
    )
    return [(doc.id, doc.page_content, doc.metadata, 1.0 - float(dist)) for doc, dist in found]


def _vector_scores(collection: str, ids: list[str], query_vector: list[float]) -> dict[str, float]:
    """Cosine similarity of specific chunks to the query (stored vectors, no re-embedding)."""
    got = get_client().get_collection(collection).get(ids=ids, include=["embeddings"])
    matrix = np.asarray(got["embeddings"], dtype=np.float32)
    query = np.asarray(query_vector, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    return dict(zip(got["ids"], (matrix @ query / np.maximum(norms, 1e-12)).tolist(), strict=True))


def _hit(chunk_id: str, text: str, meta: dict, private: bool) -> Hit:
    return Hit(
        chunk_id=chunk_id,
        text=text,
        domain=meta.get("domain", "?"),
        source=meta.get("source", "?"),
        page=int(meta.get("page") or 0),
        url=meta.get("url", ""),
        private=private,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid search over the ingested domains.")
    parser.add_argument("query")
    parser.add_argument("--domain", default=None)
    parser.add_argument("-k", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None, help="1=vectors only, 0=BM25 only")
    args = parser.parse_args()
    results = search(args.query, domain=args.domain, k=args.k, alpha=args.alpha)
    if not results:
        print("No results - has the domain been ingested? (python scripts/ingest.py --domain ...)")
    for rank, hit in enumerate(results, start=1):
        preview = " ".join(hit.text.split())[:220]
        print(
            f"\n{rank}. {hit.citation}  score={hit.score:.3f} "
            f"(vec={hit.vector_score:.3f} bm25={hit.bm25_score:.2f})\n   {preview}..."
        )


if __name__ == "__main__":
    main()
