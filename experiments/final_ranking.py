"""Paired /ask comparison. Both rankers receive exactly the same BGE candidates."""

import argparse
import hashlib
import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from experiments.control import FULL_REFERENCE, rank
from experiments.diagnose_reference import save
from experiments.final_questions import META, hints, questions
from experiments.independent import REPORT, snapshot
from experiments.manual_embeddings import CACHE
from experiments.uncertainty import bootstrap
from techrag.search.learned import MODEL
from techrag.web.api import create_app


def summarize(cases, rows):
    if len(cases) != len(rows) or [r["id"] for r in rows] != list(range(1, len(cases) + 1)):
        raise ValueError("Incomplete evaluation")
    modes = ("baseline", "learned")
    metrics = {}
    for mode in modes:
        ranks = [r[mode]["result"] for r in rows]
        metrics[mode] = dict(
            top1=ranks.count(1),
            top5=sum(bool(i) for i in ranks),
            mrr5=round(sum(1 / i for i in ranks if i) / len(cases), 5),
            sources=sum(bool(r[mode]["source"]) for r in rows),
            abstained=sum(r[mode]["confidence"] == "low" for r in rows),
        )
    intervals = {}
    for key, field, k in (("top1", "result", 1), ("top5", "result", 5), ("sources", "source", 3)):
        pairs = []
        for c, r in zip(cases, rows, strict=True):
            hits = {m: r[m][field] for m in modes}
            pairs.append(
                dict(
                    target=(c["source"], c["anchors"][0]),
                    ranks={m: v if v and v <= k else None for m, v in hits.items()},
                )
            )
        intervals[key] = bootstrap(pairs, *modes)
    return dict(metrics=metrics, paired=intervals, applied=sum(r["applied"] for r in rows))


def evaluate(replay=False, cache_scores=False):
    cases = questions()
    generated = hints(REPORT.with_name("final-questions.json")) if replay else hints()
    if len(cases) != len(generated):
        raise ValueError("Run experiments.final_questions first")
    app = create_app(FULL_REFERENCE, reference=True, passage_vectors=False)
    with TestClient(app) as client:
        bge = app.state.manual_bge
        if not bge or not app.state.tools.vectors:
            raise RuntimeError("Need BGE and E5 indexes")
        available = {
            (s, url.partition("#")[2]) for s, urls in app.state.docs.by_source.items() for url in urls
        }
        if any((c["source"], a) not in available for c in cases for a in c["anchors"]):
            raise ValueError("Missing target")
        app.state.model = object()
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / ("final-replay.json" if replay else "final-ranking.json")
        config = dict(
            **META,
            code=snapshot(),
            model=hashlib.sha256(MODEL.read_text(encoding="utf-8").encode()).hexdigest(),
            corpus=bge.digest,
            gpu=bge.gpu,
            inputs=hashlib.sha256(json.dumps(generated, ensure_ascii=False).encode()).hexdigest(),
        )
        rows = []
        scores = []
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if not cache_scores and all(old[k] == v for k, v in config.items()) and "metrics" not in old:
                rows = old["rows"]
        for i, (case, proposal) in enumerate(zip(cases, generated, strict=True), 1):
            if i <= len(rows):
                continue
            row = dict(id=i)
            params = dict(
                q=case["q"],
                scope="docs",
                expand=True,
                deep_docs=True,
                generate_answer=False,
                result_count=5,
            )
            with (
                patch("techrag.web.api.suggestions", return_value=proposal["names"]),
                patch("techrag.web.api.translate", return_value=proposal["english"]),
            ):
                # Compute retrieval once. Replay the raw candidates for the baseline.
                candidates = bge.candidates
                captured = []

                def capture(*args):
                    captured.append(candidates(*args))
                    if cache_scores:
                        result = captured[-1]
                        scores.append(None if result is None else [list(result[0]), *result[1:]])
                    return captured[-1]

                for mode in ("learned", "baseline"):
                    learned = mode == "learned"
                    with patch.object(
                        bge, "candidates", side_effect=capture if learned else iter(captured)
                    ):
                        response = client.get("/ask", params=dict(params, catboost=learned))
                    response.raise_for_status()
                    answer = response.json()
                    if learned:
                        row["applied"] = any(h.get("ranker") == "catboost" for h in answer["results"])
                    row[mode] = dict(
                        result=rank(answer["results"], case),
                        source=rank(answer["sources"], case),
                        confidence=answer["confidence"],
                    )
            rows.append(row)
            if i % 20 == 0:
                print(i, flush=True)
                save(path, dict(**config, rows=rows))
        summary = summarize(cases, rows)
        print(summary)
        save(path, dict(**config, **summary, rows=rows))
        if cache_scores:
            if len(scores) != len(cases):
                raise ValueError("Incomplete BGE scores")
            save(CACHE / "bge-scores.json", dict(**config, scores=scores))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", action="store_true", help="Use the published Qwen hints")
    cli.add_argument(
        "--cache-scores", action="store_true", help="Save BGE scores locally for a separate generation pass"
    )
    args = cli.parse_args()
    evaluate(args.replay, args.cache_scores)
