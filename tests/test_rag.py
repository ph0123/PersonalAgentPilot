from langchain_core.language_models.fake_chat_models import FakeListChatModel

from papilot import rag
from papilot.prompts import REFUSAL
from papilot.retrieval import Hit

VIA = "The Via header field indicates the transport used for the transaction and identifies the location where the response is to be sent."
RTCP = "RTCP receiver reports give feedback on reception quality, including packet loss and interarrival jitter."


def hit(n: int, text: str = "", vector: float = 0.8) -> Hit:
    return Hit(
        f"c{n}",
        text or f"passage {n}",
        "protocols",
        f"rfc{n}.txt",
        n,
        "",
        score=1.0,
        vector_score=vector,
    )


HITS = [hit(1, VIA), hit(2, RTCP)]


# --- attribution -----------------------------------------------------------
def test_sentences_are_attributed_to_the_passage_that_supports_them():
    answer = (
        "The Via header field indicates the transport used for the transaction. "
        "Receiver reports give feedback on reception quality such as packet loss."
    )
    text, citations, support = rag.attribute(answer, HITS)
    assert citations == ["[protocols/rfc1.txt, p.1]", "[protocols/rfc2.txt, p.2]"]
    assert text == (
        "The Via header field indicates the transport used for the transaction. "
        "[protocols/rfc1.txt, p.1] "
        "Receiver reports give feedback on reception quality such as packet loss. "
        "[protocols/rfc2.txt, p.2]"
    )
    assert support == 1.0


def test_unsupported_sentence_gets_no_citation_and_lowers_support():
    answer = (
        "The Via header field identifies the location where the response is to be sent. "
        "It was invented by Napoleon during the Egyptian campaign of 1798."
    )
    text, citations, support = rag.attribute(answer, HITS)
    assert citations == ["[protocols/rfc1.txt, p.1]"]
    assert text.endswith("campaign of 1798.")  # the invented sentence carries no citation
    assert support == 0.5


def test_consecutive_sentences_from_one_passage_are_cited_once():
    answer = (
        "The Via header field indicates the transport used for the transaction. "
        "It identifies the location where the response is to be sent."
    )
    text, citations, _ = rag.attribute(answer, HITS)
    assert text.count("[protocols/rfc1.txt, p.1]") == 1 and text.endswith("p.1]")
    assert citations == ["[protocols/rfc1.txt, p.1]"]


def test_model_written_markers_are_expanded_in_place_and_invalid_ones_dropped():
    text, citations, _ = rag.attribute(
        "The mechanism is described in [S2], which covers jitter. Odd claim here [S9].", HITS
    )
    assert citations == ["[protocols/rfc2.txt, p.2]"]
    assert text == (
        "The mechanism is described in [protocols/rfc2.txt, p.2], which covers jitter. "
        "Odd claim here."
    )


def test_rfc_style_references_in_the_text_are_not_mistaken_for_citations():
    text, citations, _ = rag.attribute("See the procedures in [4] for details on it.", HITS)
    assert "[4]" in text and citations == []


# --- refusal ---------------------------------------------------------------
def test_refusal_detection():
    assert rag.is_refusal(REFUSAL)
    assert rag.is_refusal("I don't know based on the indexed documents")
    assert not rag.is_refusal("The Via header records the path.")


def test_gate_blocks_irrelevant_context(sandbox):
    assert rag.passes_gate([hit(1, vector=0.62)], alpha=0.5)
    assert not rag.passes_gate([hit(1, vector=0.12)], alpha=0.5)
    assert not rag.passes_gate([], alpha=0.5)
    assert rag.passes_gate([hit(1, vector=0.0)], alpha=0.0)  # BM25-only: nothing to gate on


# --- end to end with a fake model -------------------------------------------
def test_answer_carries_citations_even_if_the_model_writes_none(sandbox, monkeypatch):
    monkeypatch.setattr(rag, "search", lambda *a, **k: HITS)
    reply = "The Via header field identifies the location where the response is to be sent."
    monkeypatch.setattr(rag, "get_llm", lambda **k: FakeListChatModel(responses=[reply]))
    result = rag.answer("What is Via?")
    assert result.citations == ["[protocols/rfc1.txt, p.1]"]
    assert result.answer == f"{reply} [protocols/rfc1.txt, p.1]"
    assert result.support == 1.0 and not result.refused


def test_only_context_k_passages_reach_the_prompt(sandbox, monkeypatch):
    seen = {}

    class Spy(FakeListChatModel):
        def invoke(self, value, *args, **kwargs):
            seen["prompt"] = value.to_string()
            return super().invoke(value, *args, **kwargs)

    monkeypatch.setenv("CONTEXT_K", "2")
    rag.get_settings.cache_clear()
    monkeypatch.setattr(rag, "search", lambda *a, **k: [hit(i) for i in range(1, 6)])
    monkeypatch.setattr(rag, "get_llm", lambda **k: Spy(responses=["ok"]))
    result = rag.answer("q")
    assert "[S2]" in seen["prompt"] and "[S3]" not in seen["prompt"]
    assert len(result.hits) == 5  # all retrieved sources are still reported


def test_out_of_scope_is_refused_without_calling_the_llm(sandbox, monkeypatch):
    def explode(**kwargs):
        raise AssertionError("the LLM must not be called when the gate refuses")

    monkeypatch.setattr(rag, "search", lambda *a, **k: [hit(1, vector=0.05)])
    monkeypatch.setattr(rag, "get_llm", explode)
    result = rag.answer("What is the capital of Australia?")
    assert result.refused and result.gated and result.answer == REFUSAL


def test_model_refusal_is_normalised(sandbox, monkeypatch):
    monkeypatch.setattr(rag, "search", lambda *a, **k: HITS)
    monkeypatch.setattr(
        rag,
        "get_llm",
        lambda **k: FakeListChatModel(responses=["I don't know based on the indexed documents."]),
    )
    result = rag.answer("Something adjacent")
    assert result.refused and not result.gated and result.citations == []


def test_streaming_yields_tokens_then_result(sandbox, monkeypatch):
    reply = "Receiver reports give feedback on reception quality and packet loss."
    monkeypatch.setattr(rag, "search", lambda *a, **k: HITS)
    monkeypatch.setattr(rag, "get_llm", lambda **k: FakeListChatModel(responses=[reply]))
    *tokens, final = list(rag.stream_answer("q"))
    assert "".join(tokens) == reply
    assert final.citations == ["[protocols/rfc2.txt, p.2]"]
