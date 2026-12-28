"""Evaluate cached retriever and cross-encoder outputs through the application's /ask."""

import argparse
import json
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from experiments.control import FULL_REFERENCE, ROOT, rank
from experiments.diagnose_reference import save
from experiments.independent import REPORT, snapshot
from experiments.manual_embeddings import CACHE
from experiments.translate_questions import identity
from experiments.translated_search import inputs
from experiments.uncertainty import bootstrap
from techrag.web.api import create_app

LANGUAGES = ("ru", "en", "both")


def candidates(record, hits, language):
    """Exclude English-only candidates before ranking the Russian variant and vice versa."""
    if not record["orig"]:
        return None
    if not record["eng"]:
        language = "ru"
    base = {hit["url"]: hit for hit in hits}
    ru, en = record["ru"], record["en"]
    if language == "both":
        return base, ru, en, record["orig"], record["eng"]
    neighbors, values = (ru, record["orig"]) if language == "ru" else (en, record["eng"])
    urls = dict.fromkeys([*base, *neighbors])
    return base, neighbors, [], {u: values[u] for u in urls}, {}


def summarize(cases, rows):
    result = {}
    for mode in ("previous", *LANGUAGES):
        ranks = [r[mode]["result"] for r in rows]
        result[mode] = dict(
            top1=ranks.count(1),
            top5=sum(bool(i) for i in ranks),
            mrr5=round(sum(1 / i for i in ranks if i) / len(cases), 5),
            sources=sum(bool(r[mode]["source"]) for r in rows),
            abstained=sum(r[mode]["confidence"] == "low" for r in rows),
        )

    def paired(field, cutoff):
        pairs = []
        for case, row in zip(cases, rows, strict=True):
            target = case["source"], case["anchors"][0]
            ranks = {m: row[m][field] for m in result}
            # The shared bootstrap treats ranks 1–5 as hits. Mask ranks outside this metric.
            eligible = {m: rank if rank and rank <= cutoff else None for m, rank in ranks.items()}
            pairs.append(dict(target=target, ranks=eligible))
        return [bootstrap(pairs, m, "both") for m in ("previous", "ru", "en")]

    return dict(
        metrics=result,
        paired=paired("result", 5),
        paired_top1=paired("result", 1),
        paired_sources=paired("source", 3),
    )


def report(split):
    cases, _, translations = inputs(split)
    baseline = REPORT if split == "test" else ROOT / "docs/reports/manual-api-tuned.json"
    previous = json.loads(baseline.read_text(encoding="utf-8"))
    pool = json.loads((CACHE / f"pool-{split}.json").read_text(encoding="utf-8"))
    if previous["sha256"] != pool["sha256"] or any(pool[k] != v for k, v in identity(split).items()):
        raise ValueError("Mismatched inputs")
    app = create_app(FULL_REFERENCE, reference=True, passage_vectors=False)
    rows = []
    with TestClient(app) as client:
        docs, tools, bge = app.state.docs, app.state.tools, app.state.manual_bge
        if not bge or bge.digest != pool["corpus"]:
            raise ValueError("Mismatched corpus")
        for i, (case, record, old, tr) in enumerate(
            zip(cases, pool["records"], previous["cases"], translations, strict=True), 1
        ):
            q = case["q"]
            if tools.correct(q) != record["query"] and record["orig"]:
                raise ValueError("Rebuild candidate cache")
            row = dict(id=i, previous={k: old["deep"][k] for k in ("result", "source", "confidence")})
            for mode in LANGUAGES:
                hits = [
                    dict(docs.first[x["url"]], **x, score=1 / (n + 1)) for n, x in enumerate(record["base"])
                ]
                data = candidates(record, hits, mode)
                # The base list already includes the names suggested by Qwen.
                with (
                    patch.object(tools, "correct", return_value=record["query"]),
                    patch.object(docs, "find", return_value=hits),
                    patch.object(tools, "expand", return_value=hits),
                    patch.object(bge, "candidates", return_value=data),
                ):
                    response = client.get(
                        "/ask",
                        params=dict(
                            q=q, scope="docs", deep_docs=True, result_count=5, generate_answer=False
                        ),
                    )
                    response.raise_for_status()
                    answer = response.json()
                row[mode] = dict(
                    result=rank(answer["results"], case),
                    source=rank(answer["sources"], case),
                    confidence=answer["confidence"],
                )
            row["translated"] = bool(record["eng"])
            row["english"] = tr["text"] if row["translated"] else None
            row["translation_ms"] = tr["ms"] if row["translated"] else None
            rows.append(row)
    stats = summarize(cases, rows)
    ms = [r["translation_ms"] for r in rows if r["translated"]]
    timing = dict(count=len(ms), median_ms=round(float(np.median(ms)), 2) if ms else None)
    print(split, stats, timing)
    save(
        CACHE / f"ranking-{split}.json",
        dict(
            **identity(split),
            corpus=pool["corpus"],
            code=snapshot(),
            gpu=pool["gpu"],
            translation=timing,
            **stats,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=("dev", "test"))
    report(cli.parse_args().split)
