"""Evaluate the first five distinct documentation links for Russian questions."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from techrag.ingest.reference import BASE, REFERENCE
from techrag.search.reference import ReferenceRetriever
from techrag.search.retrieval import Retriever, diverse

ROOT = Path(__file__).resolve().parents[1]


def evaluate(engine, questions, mode):
    rows = []
    for case in questions:
        hits = diverse(engine.find(case["q"], 20, mode), 5)
        urls = [hit["url"] for hit in hits]
        rank = next(
            (
                i
                for i, url in enumerate(urls, 1)
                if url.startswith(BASE[case["source"]]) and url.partition("#")[2] in case["anchors"]
            ),
            None,
        )
        rows.append(dict(rank=rank, first=urls[0] if urls else None))
    return {
        "hits_at_1": sum(row["rank"] == 1 for row in rows),
        "hits_at_5": sum(bool(row["rank"]) for row in rows),
        "questions": len(rows),
        "details": rows,
    }


def run(db, *, rerank=False):
    report = {"coverage": json.loads(db.execute("SELECT report FROM coverage").fetchone()[0])}
    for split in ("reference", "reference_check"):
        report[split] = {}
    for cls in (Retriever, ReferenceRetriever):
        engine = cls(db, REFERENCE.with_suffix(".npz"))
        for split in ("reference", "reference_check"):
            questions = json.loads((ROOT / f"benchmarks/{split}.json").read_text(encoding="utf-8"))
            modes = ["bm25", "hybrid"]
            if rerank and engine.reranker is not None and cls is ReferenceRetriever:
                modes.append("rerank")
            for mode in modes:
                if mode != "bm25" and engine.encoder is None:
                    continue
                name = cls.__name__ + "/" + mode
                result = evaluate(engine, questions, mode)
                report[split][name] = result
                print(
                    split,
                    name,
                    result["hits_at_1"],
                    result["hits_at_5"],
                    "/",
                    result["questions"],
                    flush=True,
                )
        del engine
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerank", action="store_true", help="Дополнительно проверить MiniLM")
    args = parser.parse_args()
    if not REFERENCE.is_file():
        parser.error("Сначала выполните python -m techrag docs --build-only")
    with closing(sqlite3.connect(REFERENCE.as_uri() + "?mode=ro", uri=True)) as db:
        report = run(db, rerank=args.rerank)
    (ROOT / "data/reference/results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
