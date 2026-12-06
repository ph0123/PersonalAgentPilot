"""Retrieval quality on the REAL ingested `protocols` index (plan Phase 1 DoD).

Needs `python scripts/ingest.py --domain protocols` first; skipped otherwise
(and deselected in CI, which has no index):   pytest -m integration
"""

import pytest

from papilot import registry, retrieval

pytestmark = pytest.mark.integration

CASES = [
    ("What is the purpose of the Via header field in SIP?", {"rfc3261.txt"}),
    ("RTCP receiver report reception quality feedback", {"rfc3550.txt"}),
    (
        "MQTT QoS levels at most once at least once exactly once",
        {"mqtt-v5.0-os.html", "mqtt-v3.1.1-os.html"},
    ),
    (
        "How does the SDP offer/answer model negotiate media streams?",
        {"rfc3264.txt", "rfc4566.txt"},
    ),
    ("PRACK reliable provisional responses", {"rfc3262.txt"}),
]


@pytest.fixture(scope="module", autouse=True)
def need_index():
    if "protocols" not in registry.ingested_domain_names():
        pytest.skip("protocols domain is not ingested")


@pytest.mark.parametrize("query,expected", CASES)
def test_hit_at_5(query, expected):
    sources = {h.source for h in retrieval.search(query, domain="protocols", k=5)}
    assert sources & expected, f"none of {expected} in top-5: {sources}"


def test_fan_out_search_labels_each_hit_with_its_domain():
    hits = retrieval.search("predictive maintenance vibration analysis", k=5)
    assert hits and all(h.domain in registry.ingested_domain_names() for h in hits)
    assert all(h.citation.startswith(f"[{h.domain}/") for h in hits)


def test_embeddings_have_the_documented_dimension():
    from papilot.embeddings import EMBEDDING_DIMENSIONS, get_embeddings

    assert len(get_embeddings().embed_query("hello")) == EMBEDDING_DIMENSIONS == 384
