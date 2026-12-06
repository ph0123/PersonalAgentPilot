"""Grounded question answering: retrieve -> prompt -> small local LLM -> citations.

A 1.5B model cannot be trusted to refuse, or to cite, on its own. So the
guarantees live in code around it:

1. **Relevance gate (deterministic).** If the best retrieved chunk is not
   semantically close to the question, refuse *before* calling the LLM.
2. **Grounded prompt.** The model sees only numbered passages and has an exact
   refusal sentence to fall back on.
3. **Citations by attribution (deterministic).** Each answer sentence is matched
   to the passage that lexically supports it; that passage becomes its
   citation. Markers the model writes itself (``[S2]``) are honoured, but the
   answer does not depend on the model remembering to write them. Sentences
   no passage supports get no citation - and ``support`` (the fraction of
   sentences that could be attributed) is a cheap, judge-free groundedness
   signal.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from langchain_core.output_parsers import StrOutputParser

from papilot.config import get_settings
from papilot.llm import get_llm
from papilot.prompts import RAG_PROMPT, REFUSAL
from papilot.retrieval import Hit, search, tokenize

_MARKER = re.compile(r"\s*\[S(\d+)\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
MIN_OVERLAP = 0.6  # share of a sentence's content words that must appear in the passage
MIN_TOKENS = 4  # shorter fragments ("Yes.", list headers) are not attributed


@dataclass(slots=True)
class RagResult:
    question: str
    answer: str
    citations: list[str] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    refused: bool = False
    gated: bool = False  # refused by the relevance gate, LLM never called
    support: float = 0.0  # fraction of answer sentences attributed to a passage

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": self.citations,
            "refused": self.refused,
            "gated": self.gated,
            "support": self.support,
            "sources": [h.to_dict() for h in self.hits],
        }


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[S{i}] ({h.source}{f', page {h.page}' if h.page else ''})\n{h.text}"
        for i, h in enumerate(hits, start=1)
    )


def passes_gate(hits: list[Hit], alpha: float) -> bool:
    threshold = get_settings().min_vector_score
    if not hits:
        return False
    if threshold <= 0 or alpha <= 0:  # BM25-only search has no vector scores to gate on
        return True
    return max(h.vector_score for h in hits) >= threshold


# "According to the documentation passages, ..." - words that say nothing. The prompt asks
# the model not to write them; this removes them when it does anyway.
_LEAD_IN = re.compile(
    r"^\s*(?:according to|based on|from|as per|per)\s+(?:the\s+)?"
    r"(?:(?:provided|given|above|retrieved|indexed|documentation|document)\s+)*"
    r"(?:passages?|documentation|documents?|docs|context|observations?|information|text|sources?"
    r"|(?:log\s+)?analysis)"
    r"(?:\s+(?:provided|above|given))?\s*[,:]\s*",
    re.IGNORECASE,
)


def tidy(answer: str) -> str:
    """Drop a filler lead-in and start the answer with a capital letter."""
    text = _LEAD_IN.sub("", answer.strip(), count=1)
    return text[:1].upper() + text[1:] if text != answer.strip() else text


def is_refusal(answer: str) -> bool:
    text = answer.lower()
    return REFUSAL.lower().rstrip(".") in text or text.strip().startswith("i don't know")


def attribute(answer: str, hits: list[Hit]) -> tuple[str, list[str], float]:
    """Attach a citation to every sentence a passage supports.

    Returns ``(answer with citations, unique citations in order, support)``.
    """
    passage_tokens = [set(tokenize(h.text)) for h in hits]
    pieces: list[tuple[str, str | None]] = []  # (sentence, citation or None)
    countable = supported = 0

    citations: list[str] = []

    def cite(index: int) -> str:
        if hits[index].citation not in citations:
            citations.append(hits[index].citation)
        return hits[index].citation

    def expand(match: re.Match[str]) -> str:
        index = int(match.group(1)) - 1
        # a valid marker becomes the full citation in place; an invented number is dropped
        return f" {cite(index)}" if 0 <= index < len(hits) else ""

    for sentence in filter(None, (s.strip() for s in _SENTENCE.split(answer))):
        tokens = set(tokenize(_MARKER.sub("", sentence)))
        before = len(citations)
        expanded = _MARKER.sub(expand, sentence).strip()
        self_cited = expanded != _MARKER.sub("", sentence).strip() or len(citations) > before
        index = None
        if not self_cited and len(tokens) >= MIN_TOKENS:
            overlaps = [len(tokens & p) / len(tokens) for p in passage_tokens]
            best = max(range(len(hits)), key=overlaps.__getitem__, default=None)
            if best is not None and overlaps[best] >= MIN_OVERLAP:
                index = best
        if len(tokens) >= MIN_TOKENS:
            countable += 1
            supported += self_cited or index is not None
        pieces.append((expanded, cite(index) if index is not None else None))

    out: list[str] = []
    for i, (sentence, citation) in enumerate(pieces):
        # A run of sentences from the same passage is cited once, at its end.
        last_of_run = i + 1 == len(pieces) or pieces[i + 1][1] != citation
        out.append(f"{sentence} {citation}" if citation and last_of_run else sentence)
    return " ".join(out), citations, round(supported / countable, 2) if countable else 0.0


def finalize(question: str, raw: str, hits: list[Hit], context: list[Hit]) -> RagResult:
    if is_refusal(raw):
        return RagResult(question, REFUSAL, hits=hits, refused=True)
    text, citations, support = attribute(tidy(raw), context)
    return RagResult(question, text, citations=citations, hits=hits, support=support)


def _chain(max_tokens: int = 220):
    # LCEL: prompt | model | parser. Each piece is a Runnable; ``|`` composes them.
    return RAG_PROMPT | get_llm(max_tokens=max_tokens) | StrOutputParser()


def answer(
    question: str,
    domain: str | None = None,
    k: int | None = None,
    alpha: float | None = None,
    gate: bool = True,
) -> RagResult:
    """Retrieve ``k`` chunks, put the best ``CONTEXT_K`` in the prompt, answer with citations."""
    s = get_settings()
    alpha = s.hybrid_alpha if alpha is None else alpha
    hits = search(question, domain=domain, k=k, alpha=alpha)
    if not hits or (gate and not passes_gate(hits, alpha)):
        return RagResult(question, REFUSAL, hits=hits, refused=True, gated=True)
    context = hits[: s.context_k]
    raw = _chain().invoke({"context": format_context(context), "question": question})
    return finalize(question, raw, hits, context)


def stream_answer(question: str, domain: str | None = None) -> Iterator[str | RagResult]:
    """Yield answer tokens as they are generated, then the final ``RagResult``."""
    s = get_settings()
    hits = search(question, domain=domain, alpha=s.hybrid_alpha)
    if not passes_gate(hits, s.hybrid_alpha):
        yield REFUSAL
        yield RagResult(question, REFUSAL, hits=hits, refused=True, gated=True)
        return
    context = hits[: s.context_k]
    parts: list[str] = []
    for token in _chain().stream({"context": format_context(context), "question": question}):
        parts.append(token)
        yield token
    yield finalize(question, "".join(parts), hits, context)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Ask a grounded question.")
    parser.add_argument("question")
    parser.add_argument("--domain", default=None)
    args = parser.parse_args()
    result = answer(args.question, domain=args.domain)
    print(result.answer)
    if result.citations:
        print(f"\nSources: {', '.join(result.citations)}  (support {result.support:.0%})")


if __name__ == "__main__":
    main()
