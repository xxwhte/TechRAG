"""Full-corpus evaluation with one target URL and paired question formulations."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from math import log2
from pathlib import Path
from statistics import mean

from experiments.evaluate import load_questions
from experiments.fusion import split_urls
from techrag.catalog import load_catalog
from techrag.search.retrieval import Retriever, diverse, signature
from techrag.storage import DB, build_index

POOLS = (8, 12, 20)


def rank(hits, target):
    return next((i for i, h in enumerate(hits, 1) if h["url"] == target), None)


def metrics(ranks):
    values = [r or float("inf") for r in ranks]
    if not values:
        raise ValueError("Empty evaluation group")
    result = {f"recall@{k}": mean(int(r <= k) for r in values) for k in (1, 5, 10)}
    for k in (5, 10):
        result[f"mrr@{k}"] = mean(1 / r if r <= k else 0 for r in values)
    result["ndcg@5"] = mean(1 / log2(r + 1) if r <= 5 else 0 for r in values)
    return {"n": len(values), **{k: round(v, 6) for k, v in result.items()}}


def cases(db):
    catalog = load_catalog(db)
    groups = load_questions(db, strict=True)
    test = split_urls(url for _, items in groups for _, url in items)
    return [
        dict(
            group=label,
            query=q,
            target=url,
            category=catalog[url]["category"],
            split="test" if url in test else "dev",
        )
        for label, items in groups
        for q, url in items
    ]


def summarize(rows):
    groups = {"all": rows}
    for key in ("group", "split", "category"):
        for value in sorted({r[key] for r in rows}):
            groups[value] = [r for r in rows if r[key] == value]
    return {
        name: {method: metrics([r["ranks"][method] for r in items]) for method in rows[0]["ranks"]}
        for name, items in groups.items()
    }


def evaluate(engine, case):
    query, target = case["query"], case["target"]
    # Preserve the per-fragment definition used for all baselines.
    ranks = {}
    for mode in ("bm25", "bm25_ru", "dense", "hybrid"):
        ranks[mode] = rank(engine.find(query, 10, mode), target)
    hits = engine.find(query, 60, "hybrid_ru", body=True)
    ranks["hybrid_ru"] = rank(hits, target)
    ranks["unique_ru"] = rank(diverse(hits, 10), target)
    pool = diverse(hits, max(POOLS), per_url=2)
    scores = engine.reranker.score(query, pool)
    reranked = []
    for size in POOLS:
        pairs = zip(scores[:size], pool[:size], strict=True)
        reranked = [h for _, h in sorted(pairs, key=lambda x: -x[0])]
        ranks[f"minilm_{size}"] = rank(diverse(reranked, size), target)
    ranks["minilm_20_raw"] = rank(reranked, target)
    pos = ranks["minilm_20"]
    outcome = (
        "hit"
        if pos and pos <= 5
        else "reranker_miss"
        if pos
        else "pool_miss"
        if ranks["hybrid_ru"]
        else "top60_miss"
    )
    return dict(
        **case,
        ranks=ranks,
        outcome=outcome,
        top5=[{"url": h["url"], "part": h["part"]} for h in diverse(reranked, 5)],
    )


def run(db):
    build_index(db)
    engine = Retriever(db)
    if not engine.russian or not engine.reranker:
        raise ValueError("Build Russian FTS, E5 and MiniLM before evaluation")
    rows = []
    for item in cases(db):
        rows.append(evaluate(engine, item))
        if len(rows) % 10 == 0:
            print(len(rows), item["group"], flush=True)
    return dict(
        index=signature(engine.rows),
        chunks=len(engine.rows),
        articles=db.execute("SELECT COUNT(*) FROM articles").fetchone()[0],
        summary=summarize(rows),
        errors=Counter(r["outcome"] for r in rows),
        cases=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--report", type=Path, default=Path("data/retrieval.json"))
    args = cli.parse_args()
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        result = run(db)
    args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(result["summary"]["all"], result["errors"])
