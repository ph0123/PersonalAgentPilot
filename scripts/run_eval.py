"""Evaluation harness: run the golden set, score it, append a row to results/eval.md.

    python scripts/run_eval.py --label "v2 hybrid+gate"
    python scripts/run_eval.py --label "v1 vector-only" --alpha 1.0 --no-gate
    python scripts/run_eval.py --retrieval-only        # hit@5 only, no LLM, seconds

Metrics (plan section 5):

* hit@k            - an expected source is among the k retrieved chunks   (answerable)
* answered         - the system did not refuse                            (answerable)
* grounded >= 1    - LLM judge, strict 0/1/2 rubric, on answered questions (answerable)
* cited            - the answer carries at least one valid citation        (answerable)
* refusal          - refused, as it should                    (out_of_scope, near_miss)

Honest limitation: the judge is the same small model that wrote the answer, and
small models grade leniently. Treat "grounded" as a trend indicator between
runs, not an absolute number; read results/runs/*.json for the raw answers.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from papilot import rag
from papilot.config import PROJECT_ROOT, get_settings
from papilot.llm import get_llm, require_llm
from papilot.prompts import JUDGE_PROMPT
from papilot.retrieval import search

CITATION = re.compile(r"\s*\[[a-z0-9_]+/[^\]]+\]")
GOLDEN = PROJECT_ROOT / "tests" / "evals" / "golden.jsonl"
RESULTS = PROJECT_ROOT / "results"


class Verdict(BaseModel):
    score: int = Field(ge=0, le=2)
    unsupported_claims: list[str] = Field(default_factory=list)


def load_golden(path: Path = GOLDEN) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def is_hit(sources: list[str], expected: list[str]) -> bool:
    return any(s == e or s.endswith("/" + e) for s in sources for e in expected)


def judge(question: str, answer: str, context: str) -> Verdict:
    grader = JUDGE_PROMPT | get_llm(temperature=0.0, max_tokens=200).with_structured_output(
        Verdict, method="json_schema"
    )
    return grader.invoke({"context": context, "question": question, "answer": answer})


def evaluate(args: argparse.Namespace) -> dict:
    items = load_golden()[: args.limit] if args.limit else load_golden()
    rows = []
    for n, item in enumerate(items, start=1):
        started = time.monotonic()
        row = {"id": item["id"], "type": item["type"], "question": item["question"]}
        if args.retrieval_only:
            hits = search(item["question"], domain=args.domain, k=args.k, alpha=args.alpha)
        else:
            result = rag.answer(
                item["question"],
                domain=args.domain,
                k=args.k,
                alpha=args.alpha,
                gate=not args.no_gate,
            )
            hits = result.hits
            row |= {
                "answer": result.answer,
                "refused": result.refused,
                "gated": result.gated,
                "citations": result.citations,
                "support": result.support,
            }
            if item["type"] == "answerable" and not result.refused and not args.no_judge:
                try:
                    # Same passages, same order as the answer prompt -> KV-cache hit.
                    context = rag.format_context(hits[: get_settings().context_k])
                    plain = CITATION.sub("", result.answer)
                    verdict = judge(item["question"], plain, context)
                    row |= {"grounded": verdict.score, "unsupported": verdict.unsupported_claims}
                except Exception as exc:  # noqa: BLE001 - a judge failure is data, not a crash
                    row |= {"grounded": None, "judge_error": str(exc)}
        row["sources"] = [h.source for h in hits]
        if item["type"] == "answerable":
            row["hit"] = is_hit(row["sources"], item["expected_sources"])
        row["seconds"] = round(time.monotonic() - started, 1)
        rows.append(row)
        flag = "hit" if row.get("hit") else "refused" if row.get("refused") else "-"
        print(
            f"[{n:2d}/{len(items)}] {item['id']} {item['type']:12s} {flag:8s} "
            f"{row['seconds']:6.1f}s",
            flush=True,
        )
    return summarise(rows, args)


def summarise(rows: list[dict], args: argparse.Namespace) -> dict:
    def of(kind: str) -> list[dict]:
        return [r for r in rows if r["type"] == kind]

    answerable, oos, near = of("answerable"), of("out_of_scope"), of("near_miss")
    s = get_settings()
    summary = {
        "label": args.label,
        "model": s.gen_model,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {
            "alpha": s.hybrid_alpha if args.alpha is None else args.alpha,
            "k": args.k or s.top_k,
            "gate": not args.no_gate,
            "min_vector_score": s.min_vector_score,
        },
        "n_answerable": len(answerable),
        "hit": sum(bool(r.get("hit")) for r in answerable),
    }
    if not args.retrieval_only:
        summary |= {
            "answered": sum(not r["refused"] for r in answerable),
            "grounded": sum((r.get("grounded") or 0) >= 1 for r in answerable),
            "cited": sum(bool(r["citations"]) for r in answerable),
            "avg_support": round(
                sum(r["support"] for r in answerable if not r["refused"])
                / max(1, sum(not r["refused"] for r in answerable)),
                2,
            ),
            "n_out_of_scope": len(oos),
            "refused_out_of_scope": sum(r["refused"] for r in oos),
            "n_near_miss": len(near),
            "refused_near_miss": sum(r["refused"] for r in near),
            "avg_seconds": round(sum(r["seconds"] for r in rows) / max(1, len(rows)), 1),
        }
    summary["rows"] = rows
    return summary


def write_table() -> None:
    """Rebuild results/eval.md from every saved run (one row per run)."""
    runs = sorted(
        (json.loads(p.read_text(encoding="utf-8")) for p in (RESULTS / "runs").glob("*.json")),
        key=lambda r: r["generated_at"],
    )
    lines = [
        "# RAG evaluation - golden set",
        "",
        "Golden set: `tests/evals/golden.jsonl` (15 answerable, 5 out-of-scope, 5 near-miss).",
        "Reproduce a row: `python scripts/run_eval.py --label <name> [--alpha A] [--no-gate]`.",
        "",
        "| run | model | hit@k | answered | grounded ≥1 | cited | support | refusal (out-of-scope) "
        "| refusal (near-miss) | avg s/q | config |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        if "answered" not in r:
            continue
        c, n = r["config"], r["n_answerable"]
        lines.append(
            f"| {r['label']} | {r['model']} | {r['hit']}/{n} | {r['answered']}/{n} "
            f"| {r['grounded']}/{n} | {r['cited']}/{n} | {r['avg_support']:.0%} "
            f"| {r['refused_out_of_scope']}/{r['n_out_of_scope']} "
            f"| {r['refused_near_miss']}/{r['n_near_miss']} | {r['avg_seconds']} "
            f"| alpha={c['alpha']}, k={c['k']}, gate={'on' if c['gate'] else 'off'} |"
        )
    lines += [
        "",
        "* **hit@k** - an expected source is among the k retrieved chunks (retrieval only).",
        "* **answered** - answerable questions the system did not refuse.",
        "* **grounded ≥1** - LLM judge, strict 0/1/2 rubric. The judge is the same small local "
        "model, so read it as a trend between runs, not as ground truth.",
        "* **cited** - the answer carries at least one citation. **support** - average share of "
        "answer sentences that a retrieved passage lexically supports (deterministic, no LLM).",
        "* **refusal** - out-of-scope: unrelated questions; near-miss: plausible protocol "
        "questions whose answer is NOT in the corpus (the hard case).",
        "",
        "Raw questions, answers and verdicts for every run: `results/runs/`.",
        "",
    ]
    (RESULTS / "eval.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the golden-set evaluation.")
    parser.add_argument("--label", default="run")
    parser.add_argument("--domain", default="protocols")
    parser.add_argument("--alpha", type=float, default=None, help="1=vectors only, 0=BM25 only")
    parser.add_argument("-k", type=int, default=None)
    parser.add_argument("--no-gate", action="store_true", help="disable the relevance gate")
    parser.add_argument("--no-judge", action="store_true", help="skip groundedness judging")
    parser.add_argument("--retrieval-only", action="store_true", help="hit@k only, no LLM")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    args = parser.parse_args()

    if not args.retrieval_only:
        require_llm()
    summary = evaluate(args)
    n = summary["n_answerable"]
    print(f"\nhit@k {summary['hit']}/{n}", end="")
    if args.retrieval_only:
        print()
        return 0
    print(
        f" | answered {summary['answered']}/{n} | grounded>=1 {summary['grounded']}/{n} "
        f"| cited {summary['cited']}/{n} "
        f"| refusal {summary['refused_out_of_scope']}/{summary['n_out_of_scope']} "
        f"| near-miss refusal {summary['refused_near_miss']}/{summary['n_near_miss']}"
    )
    if args.limit:
        print("(--limit set: not saved)")
        return 0
    runs = RESULTS / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    slug = "".join(ch if ch.isalnum() else "_" for ch in args.label.lower()).strip("_")
    (runs / f"{slug}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_table()
    print(f"saved results/runs/{slug}.json and results/eval.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
