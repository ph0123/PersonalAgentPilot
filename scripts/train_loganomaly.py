"""Benchmark the log-anomaly pipeline on LogHub HDFS (human-labelled).

    python scripts/train_loganomaly.py

Data: the 100k-line HDFS sample from logpai/loglizer plus its block-level
anomaly labels (~39 MB, downloaded once into data/loghub/). Each HDFS block id
is one session; a session is a bag of Drain3 template counts. We compare

* IsolationForest - unsupervised, what ``analyze_log`` uses at runtime
* LogisticRegression / RandomForest - supervised, possible only with labels

on a held-out 30% split, and write the table to results/loganomaly.md.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from datetime import UTC, datetime

import httpx
import joblib
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from papilot.config import PROJECT_ROOT, get_settings
from papilot.loganomaly import count_matrix, mine

BASE = "https://raw.githubusercontent.com/logpai/loglizer/master/data/HDFS/"
FILES = ("HDFS_100k.log_structured.csv", "anomaly_label.csv")
BLOCK = re.compile(r"blk_-?\d+")
SEED = 42


def download() -> None:
    target = get_settings().loghub_dir
    target.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = target / name
        if path.exists():
            continue
        print(f"downloading {name} ...", flush=True)
        with httpx.stream("GET", BASE + name, timeout=120, follow_redirects=True) as response:
            response.raise_for_status()
            with path.open("wb") as fh:
                for block in response.iter_bytes(1 << 20):
                    fh.write(block)


def load_sessions() -> tuple[list[list[int]], list[int], int]:
    """Parse with Drain3 and group template ids by HDFS block id."""
    loghub = get_settings().loghub_dir
    csv.field_size_limit(1 << 30)
    with (loghub / FILES[0]).open(encoding="utf-8", newline="") as fh:
        contents = [row["Content"] for row in csv.DictReader(fh)]
    print(f"{len(contents)} log lines; mining templates with Drain3 ...", flush=True)
    miner, ids = mine(contents)

    sessions: dict[str, list[int]] = {}
    for content, tid in zip(contents, ids, strict=True):
        for block in set(BLOCK.findall(content)):
            sessions.setdefault(block, []).append(tid)

    with (loghub / FILES[1]).open(encoding="utf-8", newline="") as fh:
        labels = {row["BlockId"]: int(row["Label"] == "Anomaly") for row in csv.DictReader(fh)}
    blocks = [b for b in sessions if b in labels]
    return [sessions[b] for b in blocks], [labels[b] for b in blocks], len(miner.drain.clusters)


def main() -> int:
    download()
    groups, y, n_templates = load_sessions()
    vocabulary = sorted({tid for g in groups for tid in g})
    x = count_matrix(groups, vocabulary)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, stratify=y, random_state=SEED
    )
    rate = sum(y_train) / len(y_train)
    print(
        f"{len(y)} sessions, {sum(y)} anomalous ({sum(y) / len(y):.1%}), {n_templates} templates",
        flush=True,
    )

    models = {
        "IsolationForest (unsupervised baseline)": IsolationForest(
            n_estimators=200, contamination=rate, random_state=SEED
        ),
        "LogisticRegression (supervised)": LogisticRegression(
            max_iter=2000, class_weight="balanced"
        ),
        "RandomForest (supervised)": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=SEED
        ),
    }
    rows = []
    for name, model in models.items():
        if isinstance(model, IsolationForest):
            model.fit(x_train)  # labels never seen
            predicted = (model.predict(x_test) == -1).astype(int)
        else:
            model.fit(x_train, y_train)
            predicted = model.predict(x_test)
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, predicted, average="binary", zero_division=0
        )
        rows.append((name, p, r, f1))
        print(f"{name:42s} P={p:.3f} R={r:.3f} F1={f1:.3f}")

    s = get_settings()
    s.loganomaly_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": models["RandomForest (supervised)"], "vocabulary": vocabulary},
        s.loganomaly_dir / "hdfs_random_forest.joblib",
    )
    summary = {
        "dataset": "LogHub HDFS 100k sample (logpai/loglizer), block-level labels",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sessions": len(y),
        "anomalous_sessions": int(sum(y)),
        "templates": n_templates,
        "test_sessions": len(y_test),
        "results": [
            {"model": n, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3)}
            for n, p, r, f in rows
        ],
    }
    (s.loganomaly_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    results = PROJECT_ROOT / "results"
    results.mkdir(exist_ok=True)
    table = [
        "# Log anomaly detection - LogHub HDFS benchmark",
        "",
        f"* dataset: {summary['dataset']}",
        f"* {len(y)} sessions (HDFS blocks), {sum(y)} anomalous ({sum(y) / len(y):.1%}); "
        f"{n_templates} Drain3 templates",
        f"* features: template-count vector per session; stratified 70/30 split, seed {SEED}; "
        f"metrics on the {len(y_test)} held-out sessions",
        "",
        "| model | precision | recall | F1 |",
        "|---|---|---|---|",
        *[f"| {n} | {p:.3f} | {r:.3f} | {f:.3f} |" for n, p, r, f in rows],
        "",
        "Reproduce: `python scripts/train_loganomaly.py`",
        "",
    ]
    (results / "loganomaly.md").write_text("\n".join(table), encoding="utf-8")
    print(f"wrote {results / 'loganomaly.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
