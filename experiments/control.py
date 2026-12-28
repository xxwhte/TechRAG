"""Evaluate the frozen API development set without sending labels to retrieval."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from techrag.generation import local_model
from techrag.ingest.reference import FULL_REFERENCE
from techrag.manuals import BASE
from techrag.search.manual_vectors import ManualVectors
from techrag.search.query import QueryTools, can_expand, suggestions
from techrag.search.reference import ReferenceRetriever

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "benchmarks/reference_blind.json"
DIGEST = "8b075fb2c42bcea44eb88d21cc5941a474ea259cb8f7a69cd28175d62a2916f5"


def load_questions():
    text = CASES.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != DIGEST:
        raise ValueError("Набор контрольных вопросов изменился")
    return json.loads(text)


def rank(hits, case, k=5):
    urls = list(dict.fromkeys(hit["url"] for hit in hits))[:k]
    return next(
        (
            i
            for i, url in enumerate(urls, 1)
            if url.startswith(BASE[case["source"]]) and url.partition("#")[2] in case["anchors"]
        ),
        None,
    )


def summarize(ranks):
    return {
        "questions": len(ranks),
        "hits_at_1": ranks.count(1),
        "hits_at_5": sum(bool(i) for i in ranks),
        "ranks": ranks,
    }


def evaluate(engine, vectors, predict=None):
    cases = load_questions()
    tools = QueryTools(engine, vectors)
    ranks = {"lexical": []}
    if vectors and vectors.encoder:
        ranks["e5"] = []
    if predict:
        ranks["qwen"] = []
    for i, case in enumerate(cases, 1):
        original = case["q"]
        q = tools.correct(original)
        hits = engine.find(q, 20, "bm25", body=True)
        ranks["lexical"].append(rank(hits, case))
        if "e5" in ranks:
            ranks["e5"].append(rank(tools.expand(q, hits, None, None, 20), case))
        if predict:
            names = predict(original) if can_expand(original, engine) else None
            ranks["qwen"].append(rank(tools.expand(q, hits, names, None, 20), case))
        if i % 50 == 0:
            print(i, "/", len(cases), flush=True)
    return {key: summarize(values) for key, values in ranks.items()}


def run(qwen=False):
    with (
        closing(sqlite3.connect(FULL_REFERENCE.as_uri() + "?mode=ro", uri=True)) as db,
        local_model(qwen) as model,
    ):
        if qwen and model is None:
            raise RuntimeError("Установите локальную Qwen или запустите без --qwen")
        engine = ReferenceRetriever(db, None)
        vectors = ManualVectors(FULL_REFERENCE, engine)

        def predict(q):
            try:
                return suggestions(model, q)
            except ValueError:
                return None

        return evaluate(engine, vectors, predict if qwen else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--qwen", action="store_true")
    metrics = run(cli.parse_args().qwen)
    for name, row in metrics.items():
        print(name, row["hits_at_1"], row["hits_at_5"], "/", row["questions"])
    FULL_REFERENCE.with_name("control-results.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
