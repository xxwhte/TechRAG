"""Replay fixed Qwen proposals and compare document retrieval before and after changes."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from statistics import median
from time import perf_counter

from experiments.control import DIGEST, FULL_REFERENCE, ROOT, load_questions, rank
from experiments.retrieval import metrics
from techrag.search.manual_vectors import ManualVectors
from techrag.search.query import QueryTools, can_expand, relevance
from techrag.search.reference import ReferenceRetriever
from techrag.web.api import tokens

BASELINE = ROOT / "docs/reports/reference-review.json"


def hit(position):
    return position is not None and 1 <= position <= 5


def summary(rows):
    ranks = [r["rank"] for r in rows]
    return {
        **metrics(ranks),
        "hits_at_20": sum(r is not None for r in ranks),
        "empty": sum(not r["top5"] for r in rows),
        "confidence": {
            level: dict(Counter(r["confidence"] for r in group))
            for level, group in (("all", rows), ("misses", [r for r in rows if not hit(r["rank"])]))
        },
    }


def compare(before, after):
    if [r["id"] for r in before] != [r["id"] for r in after]:
        raise ValueError("Mismatched question IDs")
    changes = {"gained": [], "lost": []}
    for old, new in zip(before, after, strict=True):
        if hit(old["rank"]) != hit(new["rank"]):
            changes["gained" if hit(new["rank"]) else "lost"].append(new["id"])
    return changes


def trace(engine, tools, original, names):
    q = tools.correct(original)
    hits = engine.find(q, 20, "bm25", body=True)
    enabled = can_expand(original, engine)
    results = tools.expand(q, hits, names if enabled else None, None, 20)
    docs = [dict(h, collection="docs") for h in results]
    confidence, _ = relevance(q, docs, tokens(q, True))
    top5 = list(dict.fromkeys(h["url"] for h in results))[:5]
    return results, {
        "corrected": q if q != original else None,
        "expanded": enabled,
        "lexical_match": hits[0].get("match") if hits else None,
        "confidence": confidence,
        "top5": top5,
    }


def replay(proposals):
    cases = load_questions()
    if len(cases) != len(proposals):
        raise ValueError("Missing cached model outputs")
    rows, times = [], []
    with closing(sqlite3.connect(FULL_REFERENCE.as_uri() + "?mode=ro", uri=True)) as db:
        engine = ReferenceRetriever(db, None)
        vectors = ManualVectors(FULL_REFERENCE, engine)
        if not vectors.encoder:
            raise RuntimeError("Нужен индекс имён E5. Выполните python -m techrag.search.manual_vectors")
        tools = QueryTools(engine, vectors)
        trace(engine, tools, cases[0]["q"], proposals[0])
        for i, (case, names) in enumerate(zip(cases, proposals, strict=True), 1):
            start = perf_counter()
            results, details = trace(engine, tools, case["q"], names)
            times.append(1000 * (perf_counter() - start))
            position = rank(results, case, k=20)
            rows.append(dict(id=i, rank=position, names=names, **details))
    print(f"Median retrieval with fixed suggestions: {median(times):.1f} ms")
    return {"sha256": DIGEST, "summary": summary(rows), "cases": rows}


def save(path: Path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    before = json.loads(BASELINE.read_text(encoding="utf-8"))
    if before["sha256"] != DIGEST or [r["id"] for r in before["cases"]] != list(
        range(1, len(load_questions()) + 1)
    ):
        raise ValueError("Unexpected baseline")
    report = replay([r["names"] for r in before["cases"]])
    report["changes"] = compare(before["cases"], report["cases"])
    print(report["summary"], report["changes"])
    save(FULL_REFERENCE.with_name("review.json"), report)


if __name__ == "__main__":
    main()
