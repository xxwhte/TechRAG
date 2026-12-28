"""Replay frozen query hints through /ask and measure the links actually shown."""

import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from experiments.control import DIGEST, FULL_REFERENCE, load_questions, rank
from experiments.diagnose_reference import BASELINE, save
from experiments.manual_embeddings import CACHE
from techrag.web.api import create_app


def evaluate():
    cases = load_questions()
    hints = json.loads(BASELINE.read_text(encoding="utf-8"))
    if hints["sha256"] != DIGEST or [r["id"] for r in hints["cases"]] != list(range(1, len(cases) + 1)):
        raise ValueError("Mismatched queries")
    app = create_app(FULL_REFERENCE, reference=True, passage_vectors=False)
    rows = []
    with (
        TestClient(app) as client,
        patch("techrag.web.api.suggestions") as suggest,
        patch("techrag.web.api.translate", return_value=None),
    ):
        health = client.get("/health").json()
        if not (health["docs_bge"] and health["api_vectors"]):
            raise RuntimeError("Build the E5 and BGE indexes first")
        app.state.model = object()  # No LLM server or generation. Replay only the frozen hints.
        for i, (case, record) in enumerate(zip(cases, hints["cases"], strict=True), 1):
            suggest.return_value = record["names"]
            params = dict(q=case["q"], scope="docs", expand=True, result_count=5, generate_answer=False)
            row = {}
            for mode in ("fast", "deep"):
                start = perf_counter()
                response = client.get("/ask", params=dict(params, deep_docs=mode == "deep"))
                response.raise_for_status()
                result = response.json()
                row[mode] = dict(
                    ms=round((perf_counter() - start) * 1000, 2),
                    result=rank(result["results"], case),
                    source=rank(result["sources"], case),
                    confidence=result["confidence"],
                    reranked=result["deep_docs"],
                )
            rows.append(row)
            if i % 25 == 0:
                print(i, "/", len(cases), flush=True)
    stats = {}
    for mode in ("fast", "deep"):
        items = [row[mode] for row in rows]
        ms = [item["ms"] for item in items]
        stats[mode] = dict(
            results_at_5=sum(bool(item["result"]) for item in items),
            sources_at_3=sum(bool(item["source"]) for item in items),
            abstained=sum(item["confidence"] == "low" for item in items),
            reranked=sum(item["reranked"] for item in items),
            p50_ms=round(float(np.median(ms)), 2),
            p95_ms=round(float(np.percentile(ms, 95)), 2),
        )
    print(stats)
    CACHE.mkdir(exist_ok=True, parents=True)
    save(CACHE / "api.json", dict(sha256=DIGEST, gpu=health["docs_bge_gpu"], stats=stats, cases=rows))


if __name__ == "__main__":
    evaluate()
