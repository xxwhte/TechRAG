"""Replay a small, dev-only search over reranking configurations."""

import argparse
import json
import sqlite3
from contextlib import closing
from itertools import product
from pathlib import Path

import numpy as np

from experiments.paraphrases import PARA
from experiments.retrieval import cases, metrics
from techrag.search.bge import BGE, standardize
from techrag.search.retrieval import Retriever
from techrag.storage import DB, build_index


def compare(records):
    results = []
    for limit, aggregation, weight in product(
        (8, 16, 24, 32), ("best", "intro", "max", "mean"), (0.0, 0.25, 0.5)
    ):
        ranks = []
        for target, prior, best, intro in records:
            logits = {
                "best": best,
                "intro": intro,
                "max": np.maximum(best, intro),
                "mean": (best + intro) / 2,
            }[aggregation]
            scores = standardize(logits[:limit]) + weight * standardize(prior[:limit])
            order = np.argsort(-scores, kind="stable").tolist()
            ranks.append(order.index(target) + 1 if target in order else None)
        results.append(dict(limit=limit, aggregation=aggregation, weight=weight, **metrics(ranks)))
    return sorted(results, key=lambda x: (-x["recall@5"], x["limit"], -x["mrr@10"]))


def collect(db):
    build_index(db)
    engine = Retriever(db)
    index = engine.articles
    if not index or not index.can_rerank:
        raise ValueError("Build the semantic index and install the BGE reranker")
    # Keep query embeddings on CPU to match the original dev sweep.
    index.encoder = BGE(gpu=False)
    records = []
    for row in cases(db):
        if row["split"] != "dev" or row["group"] != PARA:
            continue
        query = row["query"]
        pool = engine.find(query, 32, "dual", body=True)
        urls = [h["url"] for h in pool]
        target = urls.index(row["target"]) if row["target"] in urls else None
        prior = [h["score"] for h in pool]
        best, intro = index.pair_scores(query, pool)
        records.append((target, prior, best, intro))
        if len(records) % 20 == 0:
            print(len(records), flush=True)
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=Path("data/tune-semantic.json"))
    args = cli.parse_args()
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        results = compare(collect(db))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(results[:3])
