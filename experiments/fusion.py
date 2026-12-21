"""Paired retrieval experiment. Reuse the same two top-60 lists for each grid point."""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import product
from pathlib import Path
from statistics import mean

from experiments.evaluate import load_questions
from techrag.search.retrieval import RRF_OFFSET, RRF_WEIGHT, Retriever, fuse, signature
from techrag.storage import DB, build_index

WEIGHTS = (0.5, 1.0, 1.2, 2.0, 4.0)
OFFSETS = (5, 20, 60)


def split_urls(urls):
    # Both formulations of the same article always land in the same split.
    ordered = sorted(set(urls), key=lambda url: hashlib.sha256(url.encode()).digest())
    return set(ordered[::5])


def rank_of(target, order):
    return next((rank for rank, (url, _) in enumerate(order, 1) if url == target), None)


def metrics(ranks):
    return {
        "n": len(ranks),
        "recall@5": mean(int(r is not None and r <= 5) for r in ranks),
        "mrr@5": mean(1 / r if r and r <= 5 else 0 for r in ranks),
    }


def grid_rank(row, params):
    weight, offset = params
    scores = fuse(row["dense"], row["bm25"], weight=weight, offset=offset)
    return rank_of(row["target"], sorted(scores, key=scores.get, reverse=True))


def analyze(rows):
    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] == "test"]
    grid = []
    for weight, offset in product(WEIGHTS, OFFSETS):
        stats = metrics([grid_rank(r, (weight, offset)) for r in dev])
        grid.append({"weight": weight, "offset": offset, **stats})
    chosen = max(grid, key=lambda x: (x["recall@5"], x["mrr@5"]))
    params = chosen["weight"], chosen["offset"]
    details = []
    for row in test:
        original = grid_rank(row, (RRF_WEIGHT, RRF_OFFSET))
        tuned = grid_rank(row, params)
        reason = (
            "hit"
            if tuned and tuned <= 5
            else "rank_6_20"
            if tuned and tuned <= 20
            else "below_20"
            if tuned
            else "absent_from_candidates"
        )
        details.append(
            dict(
                query=row["query"],
                group=row["group"],
                target=row["target"],
                bm25=rank_of(row["target"], row["bm25"]),
                dense=rank_of(row["target"], row["dense"]),
                baseline=original,
                selected=tuned,
                outcome=reason,
            )
        )
    scores = {}
    for group in ["all", *sorted({r["group"] for r in details})]:
        subset = [r for r in details if group == "all" or r["group"] == group]
        scores[group] = {
            k: metrics([r[k] for r in subset]) for k in ("bm25", "dense", "baseline", "selected")
        }
    return dict(
        dev_grid=grid,
        selected_on_dev=chosen,
        baseline={"weight": RRF_WEIGHT, "offset": RRF_OFFSET},
        test=scores,
        outcomes=Counter(r["outcome"] for r in details),
        cases=details,
    )


def run(db):
    build_index(db)
    engine = Retriever(db)
    if not engine.encoder:
        raise RuntimeError("Нужен готовый индекс E5")
    groups = load_questions(db, strict=True)
    test = split_urls(url for _, items in groups for _, url in items)
    rows = []
    for group, items in groups:
        for query, url in items:
            row = dict(query=query, group=group, target=url, split="test" if url in test else "dev")
            for mode in ("dense", "bm25"):
                row[mode] = [(h["url"], h["part"]) for h in engine.find(query, 60, mode)]
            rows.append(row)
            if len(rows) % 50 == 0:
                print(len(rows), "queries", flush=True)
    return dict(index=signature(engine.rows), chunks=len(engine.rows), **analyze(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--report", type=Path, default=Path("data/fusion.json"))
    args = cli.parse_args()
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        result = run(db)
    args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(result["selected_on_dev"], result["test"], result["outcomes"])
