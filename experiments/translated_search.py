"""Compare ranking strategies on identical question and candidate snapshots."""

import argparse
import json
from time import perf_counter

from fastapi.testclient import TestClient

from experiments import independent
from experiments.control import FULL_REFERENCE
from experiments.diagnose_reference import BASELINE, save
from experiments.manual_embeddings import CACHE
from experiments.translate_questions import SETS, identity
from techrag.search.definitions import definition_query
from techrag.search.query import can_expand
from techrag.web.api import create_app


def inputs(split):
    cases = SETS[split][0]()
    hints = json.loads((BASELINE if split == "dev" else independent.REPORT).read_text(encoding="utf-8"))
    translations = json.loads((CACHE / f"translations-{split}.json").read_text(encoding="utf-8"))
    if hints["sha256"] != SETS[split][1] or any(translations[k] != v for k, v in identity(split).items()):
        raise ValueError("Mismatched inputs")
    for rows in (hints["cases"], translations["rows"]):
        if [r["id"] for r in rows] != list(range(1, len(cases) + 1)):
            raise ValueError("Missing or reordered rows")
    return cases, hints["cases"], translations["rows"]


def collect(split):
    cases, hints, translations = inputs(split)
    app = create_app(FULL_REFERENCE, reference=True, passage_vectors=False)
    with TestClient(app):
        docs, tools, bge = app.state.docs, app.state.tools, app.state.manual_bge
        if not bge or not tools.vectors or not tools.vectors.encoder:
            raise RuntimeError("Both BGE and E5 indexes are required")
        records = []
        for i, (case, names, tr) in enumerate(zip(cases, hints, translations, strict=True), 1):
            t = perf_counter()
            q = case["q"]
            enabled = can_expand(q, docs) and not definition_query(q)
            query = tools.correct(q)
            hits = docs.find(query, 20, "bm25", body=True)
            hits = tools.expand(query, hits, names["names"] if enabled else None, None, 20)
            data = bge.candidates(q, query, hits, None, tr["text"] if enabled else None)
            if data:
                by_url, ru, en, orig, eng = data
                hits = by_url.values()
            else:
                ru, en, orig, eng = [], [], {}, {}
            base = [{k: h[k] for k in ("url", "title", "match", "similarity") if k in h} for h in hits]
            records.append(
                dict(
                    query=query,
                    base=base,
                    ru=ru,
                    en=en,
                    orig=orig,
                    eng=eng,
                    ms=round(1000 * (perf_counter() - t), 2),
                )
            )
            if i % 20 == 0:
                print(split, i, flush=True)
                save(
                    CACHE / f"pool-{split}.json",
                    dict(**identity(split), corpus=bge.digest, gpu=bge.gpu, records=records),
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=SETS)
    collect(cli.parse_args().split)
