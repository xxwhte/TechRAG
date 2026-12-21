"""Paired comparison of article retrieval and BGE reranking against the saved MiniLM baseline."""

import argparse
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from experiments.retrieval import cases, rank, summarize
from experiments.uncertainty import bootstrap
from techrag.search.bge import CANDIDATES, PRIOR_WEIGHT, WIDTH
from techrag.search.retrieval import Retriever, signature
from techrag.storage import DB, build_index

REPORTS = Path(__file__).resolve().parents[1] / "docs" / "reports"
PARA = "Перефразировки"


def summary(rows):
    groups = summarize(rows)
    for name in ("dev", "test"):
        selection = [r for r in rows if r["split"] == name and r["group"] == PARA]
        groups[f"para_{name}"] = summarize(selection)["all"]
    for scores in groups.values():
        # The MiniLM benchmark saved only the first five results.
        for key in ("recall@10", "mrr@10"):
            scores["minilm"].pop(key)
    return groups


def baseline(rows, key, chunks):
    old = json.loads((REPORTS / "rerank.json").read_text(encoding="utf-8"))
    prev = json.loads((REPORTS / "retrieval.json").read_text(encoding="utf-8"))
    if old["chunks"] != chunks or prev["index"] != key:
        raise ValueError("Compare only on the reference corpus")
    ranks = {
        (g, c["query"], c["target"]): c["rank"]
        for g, group in old["results"]["rerank"].items()
        for c in group["queries"]
    }
    current = {(c["group"], c["query"], c["target"]) for c in rows}
    if set(ranks) != current or len(ranks) != len(rows):
        raise ValueError("The reference queries changed")
    return ranks


def evaluate(engine, row, reference):
    query, target = row["query"], row["target"]
    start = time.perf_counter()
    pool = engine.find(query, CANDIDATES, "dual", body=True)
    split = time.perf_counter()
    hits = engine.articles.rescore(query, pool)
    end = time.perf_counter()
    ranks = {
        "minilm": reference[(row["group"], query, target)],
        "dual": rank(pool, target),
        "bge_rerank": rank(hits, target),
    }
    return dict(
        **row,
        ranks=ranks,
        search_ms=round((split - start) * 1000, 2),
        total_ms=round((end - start) * 1000, 2),
        top5=[{"url": h["url"], "part": h["part"]} for h in hits[:5]],
    )


def restore(checkpoint, config, questions):
    if not checkpoint or not checkpoint.exists():
        return []
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    results = saved["cases"]
    if (
        saved["config"] != config
        or len(results) > len(questions)
        or any(not row.items() <= item.items() for row, item in zip(questions, results))
    ):
        raise ValueError("Incompatible checkpoint. Use a new --checkpoint path.")
    return results


def run(db, checkpoint=None):
    build_index(db)
    engine = Retriever(db)
    if not engine.articles or not engine.articles.can_rerank:
        raise ValueError("Install E5 and BGE models and build both indexes first")
    key = signature(engine.rows)
    questions = cases(db)
    ref = baseline(questions, key, len(engine.rows))
    questions.sort(key=lambda row: row["group"] != PARA)
    config = [key, WIDTH, CANDIDATES, PRIOR_WEIGHT, engine.articles.gpu]
    results = restore(checkpoint, config, questions)
    if len(results) < len(questions):
        engine.find("Как разобрать строку в Python?", 5, "bge_rerank")
    for i, row in enumerate(questions[len(results) :], len(results) + 1):
        results.append(evaluate(engine, row, ref))
        if checkpoint and (i % 5 == 0 or i == len(questions)):
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            stage = checkpoint.with_suffix(".tmp.json")
            stage.write_text(
                json.dumps(dict(config=config, cases=results), ensure_ascii=False), encoding="utf-8"
            )
            stage.replace(checkpoint)
        if i % 25 == 0:
            print(i, "/", len(questions), flush=True)
    timings = {
        field: np.percentile([r[field] for r in results], [50, 95]).round(2).tolist()
        for field in ("search_ms", "total_ms")
    }
    para = [r for r in results if r["group"] == PARA]
    return dict(
        index=key,
        articles=len(engine.articles.starts),
        chunks=len(engine.rows),
        directml=engine.articles.gpu,
        lead_tokens=WIDTH,
        pool=CANDIDATES,
        prior_weight=PRIOR_WEIGHT,
        latency_p50_p95=timings,
        summary=summary(results),
        paired=bootstrap(para, "minilm", "bge_rerank"),
        cases=results,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, help="Resume a partial run with unchanged models and code")
    cli.add_argument("--report", type=Path, default=Path("data/paraphrases.json"))
    args = cli.parse_args()
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        result = run(db, args.checkpoint)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(result["latency_p50_p95"], result["paired"])
    for group in ("all", "Термины", PARA, "para_dev", "para_test"):
        print(group, {m: s["recall@5"] for m, s in result["summary"][group].items()})
