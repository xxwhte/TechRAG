"""Compare visible /ask results with and without saved local model hints."""

import argparse
import json
from contextlib import ExitStack
from unittest.mock import patch

from fastapi.testclient import TestClient

from experiments.control import FULL_REFERENCE, rank
from experiments.diagnose_reference import save
from experiments.documentation_answers import NEGATIVES, frozen_hints, load_scores, replay_candidates
from experiments.final_questions import META, questions
from experiments.independent import REPORT, snapshot
from experiments.manual_embeddings import CACHE
from techrag.web.api import create_app

OUTPUT = CACHE / "release-modes.json"
MODES = {
    "lexical": ("docs", False, False),
    "docs_fast": ("docs", False, False),
    "all_fast": ("all", False, False),
    "docs_hints": ("docs", True, False),
    "all_hints": ("all", True, False),
    "all_auto": ("all", True, True),
    "docs_auto": ("docs", True, True),
}


def summary(rows):
    if [r["id"] for r in rows] != list(range(1, len(questions()) + 1)):
        raise ValueError("Incomplete evaluation")
    results = {}
    for name in MODES:
        ranks = [r[name] for r in rows]
        if any(r not in (None, 1, 2, 3, 4, 5) for r in ranks):
            raise ValueError("Unexpected rank")
        results[name] = dict(top1=ranks.count(1), top5=sum(bool(i) for i in ranks))
    return results


def search(client, question, scope, expand, auto):
    params = dict(
        q=question,
        scope=scope,
        expand=expand,
        auto_docs=auto,
        mode="dual" if scope == "all" else "bm25",
        generate_answer=False,
        result_count=5,
    )
    return client.get("/ask", params=params).raise_for_status().json()


def evaluate():
    cases = questions()
    proposals = frozen_hints()
    rows = [dict(id=i) for i in range(1, len(cases) + 1)]
    with TestClient(create_app(FULL_REFERENCE, reference=True, lexical=True)) as client:
        for case, row in zip(cases, rows, strict=True):
            result = search(client, case["q"], *MODES["lexical"])
            row["lexical"] = rank(result["results"], case)
    print("Lexical complete", flush=True)
    with TestClient(create_app()) as client:
        state = client.app.state
        health = client.get("/health").raise_for_status().json()
        if (
            not all(health[k] for k in ("dual", "docs_bge_gpu", "api_vectors"))
            or health["library"] != "full"
        ):
            raise RuntimeError("Need full manuals, E5, article index and BGE with DirectML")
        bge = state.manual_bge
        code = snapshot()
        scores = load_scores(proposals, code, bge.digest)
        for case, row, proposal, saved in zip(cases, rows, proposals, scores, strict=True):
            for name, (scope, expand, auto) in MODES.items():
                if name == "lexical":
                    continue
                with ExitStack() as stack:
                    if expand:
                        stack.enter_context(patch.object(state, "model", object()))
                        stack.enter_context(
                            patch("techrag.web.api.suggestions", return_value=proposal["names"])
                        )
                        stack.enter_context(
                            patch("techrag.web.api.translate", return_value=proposal["english"])
                        )
                    if auto:
                        stack.enter_context(
                            patch.object(bge, "candidates", side_effect=replay_candidates(saved))
                        )
                    result = search(client, case["q"], scope, expand, auto)
                row[name] = rank(result["results"], case)
                if auto:
                    row[name + "_deep"] = result["deep_docs"]
            if row["id"] % 25 == 0:
                print(row["id"], flush=True)
        negatives = [
            dict(
                q=q, **{s: search(client, q, s, False, False)["kind"] for s in ("all", "articles", "docs")}
            )
            for q in NEGATIVES
        ]
        data = dict(
            **META,
            code=code,
            corpus=bge.digest,
            articles=health["articles"],
            metrics=summary(rows),
            negatives=negatives,
            rows=rows,
        )
        save(OUTPUT, data)
        print(data["metrics"], negatives, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export", action="store_true")
    if cli.parse_args().export:
        data = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if data["code"] != snapshot() or data["metrics"] != summary(data["rows"]):
            raise ValueError("Stale or inconsistent evaluation")
        save(REPORT.with_name(OUTPUT.name), data)
    else:
        evaluate()
