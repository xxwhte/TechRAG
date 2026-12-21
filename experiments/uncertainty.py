"""Paired URL-cluster bootstrap for the change in Recall@5."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def bootstrap(rows, baseline, candidate, samples=10_000, seed=42):
    groups = defaultdict(list)
    differences = []
    for row in rows:

        def hit(mode):
            pos = row["ranks"][mode]
            return int(pos is not None and pos <= 5)

        delta = hit(candidate) - hit(baseline)
        groups[row["target"]].append(delta)
        differences.append(delta)
    if not groups:
        raise ValueError("No queries")
    totals = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(seed)
    selection = rng.integers(0, len(groups), size=(samples, len(groups)))
    estimates = totals[selection].sum(1) / counts[selection].sum(1)
    return {
        "baseline": baseline,
        "candidate": candidate,
        "documents": len(groups),
        "queries": len(rows),
        "wins": differences.count(1),
        "losses": differences.count(-1),
        "delta_pp": round(float(np.mean(differences) * 100), 3),
        "interval95_pp": (np.percentile(estimates, [2.5, 97.5]) * 100).round(3).tolist(),
        "samples": samples,
        "seed": seed,
    }


def compare(rows):
    return [
        bootstrap(rows, a, b)
        for a, b in (
            ("bm25", "bm25_ru"),
            ("hybrid", "hybrid_ru"),
            ("hybrid", "unique_ru"),
            ("dense", "unique_ru"),
            ("unique_ru", "minilm_20"),
            ("minilm_12", "minilm_20"),
        )
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path("docs/reports/retrieval.json"))
    cli.add_argument("--report", type=Path, default=Path("data/uncertainty.json"))
    args = cli.parse_args()
    report = json.loads(args.input.read_text(encoding="utf-8"))
    results = compare(report["cases"])
    args.report.parent.mkdir(exist_ok=True, parents=True)
    args.report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for item in results:
        print(item["baseline"], item["candidate"], item["delta_pp"], item["interval95_pp"])
