"""Log anomaly analysis: Drain3 template mining + IsolationForest over windows.

Pipeline (the standard log-analysis recipe, all CPU):

    raw lines --Drain3--> template ids --sliding window--> count vectors
              --IsolationForest--> anomaly score per window

``analyze()`` is the runtime tool: it is *unsupervised*, because nobody has
labels for their own production logs. ``scripts/train_loganomaly.py`` runs the
same feature pipeline on the labelled LogHub HDFS benchmark to measure how good
that is, and how much a supervised model gains when labels do exist.
"""

from __future__ import annotations

import os
import re
from collections import Counter

import numpy as np
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig
from sklearn.ensemble import IsolationForest

MAX_LINES = 20_000
_SUSPICIOUS = re.compile(
    r"fail|error|invalid|denied|refused|timeout|timed out|break-in|illegal|unauthori|"
    r"exception|fatal|panic|segfault|too many",
    re.IGNORECASE,
)


def new_miner() -> TemplateMiner:
    """A Drain3 miner that masks the variable parts we never want as templates."""
    config = TemplateMinerConfig()
    config.profiling_enabled = False
    config.masking_instructions = [
        MaskingInstruction(r"blk_-?\d+", "BLK"),
        MaskingInstruction(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", "IP"),
        MaskingInstruction(r"\b0x[0-9a-fA-F]+\b", "HEX"),
        MaskingInstruction(r"(?<![\w.])\d+(?![\w.])", "NUM"),
    ]
    return TemplateMiner(config=config)


def mine(lines: list[str], miner: TemplateMiner | None = None) -> tuple[TemplateMiner, list[int]]:
    """Return the miner and the template (cluster) id of every line."""
    miner = miner or new_miner()
    ids = [miner.add_log_message(line)["cluster_id"] for line in lines]
    return miner, ids


def count_matrix(groups: list[list[int]], vocabulary: list[int]) -> np.ndarray:
    """One row per group (window or session), one column per template id."""
    column = {tid: j for j, tid in enumerate(vocabulary)}
    matrix = np.zeros((len(groups), len(vocabulary)), dtype=np.float32)
    for i, group in enumerate(groups):
        for tid in group:
            j = column.get(tid)
            if j is not None:  # template unseen at training time
                matrix[i, j] += 1
    return matrix


def analyze(text: str, top: int = 3) -> dict:
    """Find the unusual parts of a log. Returns a JSON-serialisable report."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()][:MAX_LINES]
    if len(lines) < 10:
        return {"error": f"need at least 10 log lines to analyse, got {len(lines)}"}

    miner, ids = mine(lines)
    templates = {c.cluster_id: c.get_template() for c in miner.drain.clusters}
    counts = Counter(ids)

    # Sliding windows sized to the log: ~20 lines, but at least 8 windows.
    size = max(5, min(20, len(lines) // 8))
    step = max(1, size // 2)
    starts = list(range(0, max(1, len(lines) - size + 1), step))
    vocabulary = sorted(counts)
    matrix = count_matrix([ids[s : s + size] for s in starts], vocabulary)

    forest = IsolationForest(n_estimators=200, contamination="auto", random_state=0)
    forest.fit(matrix)
    scores = -forest.score_samples(matrix)  # higher = more anomalous

    windows = []
    for i in np.argsort(scores)[::-1]:
        start = starts[i]
        if any(abs(start - w["_start"]) < size for w in windows):
            continue  # overlaps a window we already reported
        window_ids = ids[start : start + size]
        dominant, n = Counter(window_ids).most_common(1)[0]
        suspicious = [ln for ln in lines[start : start + size] if _SUSPICIOUS.search(ln)]
        windows.append(
            {
                "_start": start,
                "lines": f"{start + 1}-{min(start + size, len(lines))}",
                "anomaly_score": round(float(scores[i]), 3),
                "dominant_template": templates[dominant],
                "dominant_count": n,
                "sample_lines": (suspicious or lines[start : start + size])[:3],
            }
        )
        if len(windows) == top:
            break
    for w in windows:
        del w["_start"]

    rare_cutoff = max(1, len(lines) // 100)
    rare = [
        {"template": templates[tid], "count": n}
        for tid, n in sorted(counts.items(), key=lambda kv: kv[1])
        if n <= rare_cutoff
    ][:5]
    flagged = [
        {"template": templates[tid], "count": n}
        for tid, n in counts.most_common()
        if _SUSPICIOUS.search(templates[tid])
    ][:5]

    return {
        "total_lines": len(lines),
        "distinct_templates": len(templates),
        "window_size": size,
        "anomalous_windows": windows,
        "suspicious_templates": flagged,
        "rare_templates": rare,
    }


def render(report: dict) -> str:
    """Compact text version of a report: what the LLM (and the user) reads."""
    if "error" in report:
        return f"Log analysis failed: {report['error']}"
    # Every template of one log shares the same masked prefix ("Dec <NUM> ... sshd[<NUM>]:").
    # It carries no information and costs tokens, so it is cut from the display.
    every = [
        t["template"] for key in ("suspicious_templates", "rare_templates") for t in report[key]
    ] + [w["dominant_template"] for w in report["anomalous_windows"]]
    prefix = os.path.commonprefix(every) if len(every) > 1 else ""
    cut = prefix.rfind(": ") + 2 if ": " in prefix else 0

    out = [
        f"Log analysis: the log has {report['total_lines']} lines and "
        f"{report['distinct_templates']} distinct kinds of message."
    ]
    out.append("Most anomalous regions (IsolationForest over message-template counts):")
    for w in report["anomalous_windows"][:2]:
        out.append(
            f"  - lines {w['lines']}: {w['dominant_count']} lines like "
            f'"{w["dominant_template"][cut:]}". Examples:'
        )
        out += [f"      {ln[:170]}" for ln in w["sample_lines"][:2]]
    if report["suspicious_templates"]:
        out.append("Suspicious kinds of message (how many lines each):")
        out += [
            f"  - {t['count']} lines: {t['template'][cut:]}"
            for t in report["suspicious_templates"][:4]
        ]
    if report["rare_templates"]:
        out.append("Messages that occur only rarely:")
        out += [
            f"  - {t['count']} lines: {t['template'][cut:]}" for t in report["rare_templates"][:3]
        ]
    return "\n".join(out)
