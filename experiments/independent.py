"""Evaluate the frozen, section-disjoint Russian documentation set through /ask."""

import argparse
import hashlib
import json
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

from experiments.control import FULL_REFERENCE, ROOT, rank
from experiments.diagnose_reference import save
from experiments.manual_embeddings import CACHE
from experiments.uncertainty import bootstrap
from techrag.manuals import BASE
from techrag.search.definitions import definition_query
from techrag.search.query import can_expand, suggestions
from techrag.web.api import create_app

DATASET = ROOT / "benchmarks/reference_independent.json"
DIGEST = "b37edae14ffa8eaaf43c40b377428e748f2fda49c1d0fc1185e84a0d7076983d"
REPORT = ROOT / "docs/reports/independent.json"
MODES = ("fast", "deep")


def load_cases():
    text = DATASET.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != DIGEST:
        raise ValueError("Independent set changed")
    return json.loads(text)


def snapshot():
    paths = sorted((ROOT / "techrag").rglob("*.py"))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(path.read_text(encoding="utf-8").encode() + b"\0")
    return digest.hexdigest()


def summary(cases, rows):
    def group(indices):
        return dict(
            n=len(indices),
            **{
                mode: dict(
                    hits_at_1=sum(rows[i][mode]["result"] == 1 for i in indices),
                    hits_at_5=sum(bool(rows[i][mode]["result"]) for i in indices),
                    sources_at_3=sum(bool(rows[i][mode]["source"]) for i in indices),
                    abstained=sum(rows[i][mode]["confidence"] == "low" for i in indices),
                )
                for mode in MODES
            },
        )

    if len(cases) != len(rows):
        raise ValueError("Incomplete evaluation")
    pairs = [
        {"target": (c["source"], c["anchors"][0]), "ranks": {m: row[m]["result"] for m in MODES}}
        for c, row in zip(cases, rows, strict=True)
    ]
    return {
        "paired": bootstrap(pairs, *MODES),
        "all": group(range(len(cases))),
        "without_code": group([i for i, c in enumerate(cases) if c["kind"] != "code"]),
        **{
            field: {
                v: group([i for i, c in enumerate(cases) if c[field] == v])
                for v in sorted({c[field] for c in cases})
            }
            for field in ("source", "kind")
        },
    }


def evaluate(replay=False, bilingual=False):
    cases = load_cases()
    app = create_app(FULL_REFERENCE, reference=True, passage_vectors=False, enable_llm=not replay)
    code = snapshot()
    CACHE.mkdir(exist_ok=True, parents=True)
    checkpoint = CACHE / ("independent-replay.json" if replay else "independent.json")
    if bilingual:
        checkpoint = CACHE / ("bilingual-replay.json" if replay else "bilingual.json")
    translations = None
    if replay and bilingual:
        translations = json.loads(REPORT.with_name("ranking-test.json").read_text(encoding="utf-8"))
        if translations["sha256"] != DIGEST or [r["id"] for r in translations["rows"]] != list(
            range(1, len(cases) + 1)
        ):
            raise ValueError("Mismatched translations")
    saved = json.loads(REPORT.read_text(encoding="utf-8")) if replay else None
    with TestClient(app) as client:
        state = app.state
        health = client.get("/health").json()
        if not (health["docs_bge"] and health["api_vectors"] and (replay or health["generation"])):
            raise RuntimeError("Need E5, BGE, and local Qwen or --replay")
        if replay:
            if saved["sha256"] != DIGEST or [r["id"] for r in saved["cases"]] != list(
                range(1, len(cases) + 1)
            ):
                raise ValueError("Mismatched saved hints")
            state.model = object()
        available = {(s, url.partition("#")[2]) for s in BASE for url in state.docs.by_source[s]}
        if any((c["source"], a) not in available for c in cases for a in c["anchors"]):
            raise ValueError("Missing target section")
        config = dict(sha256=DIGEST, code=code, corpus=state.manual_bge.digest, gpu=health["docs_bge_gpu"])
        rows = []
        if checkpoint.is_file() and not replay:
            partial = json.loads(checkpoint.read_text(encoding="utf-8"))
            if all(partial.get(k) == v for k, v in config.items()) and "summary" not in partial:
                rows = partial["cases"]
                if len(rows) > len(cases) or [r["id"] for r in rows] != list(range(1, len(rows) + 1)):
                    raise ValueError("Invalid checkpoint")
        print("Starting", len(rows), config, flush=True)
        for i, case in enumerate(cases):
            if i < len(rows):
                continue
            query = case["q"]
            if replay:
                names = saved["cases"][i]["names"]
            elif can_expand(query, state.docs) and not definition_query(query):
                try:
                    names = list(suggestions(state.model, query))
                except ValueError:
                    names = []
            else:
                names = None
            row = dict(id=i + 1, names=names)
            if translations:
                english = translations["rows"][i]["english"]
            elif bilingual and names is not None:
                from techrag.search.translation import translate

                english = translate(state.model, query)
            else:
                english = None
            if bilingual:
                row["english"] = english
            with (
                patch("techrag.web.api.suggestions", return_value=names),
                patch("techrag.web.api.translate", return_value=english),
            ):
                for mode in MODES:
                    params = dict(
                        q=query,
                        scope="docs",
                        expand=True,
                        deep_docs=mode == "deep",
                        generate_answer=False,
                        result_count=5,
                    )
                    start = perf_counter()
                    response = client.get("/ask", params=params)
                    response.raise_for_status()
                    data = response.json()
                    row[mode] = dict(
                        result=rank(data["results"], case),
                        source=rank(data["sources"], case),
                        confidence=data["confidence"],
                        reranked=data["deep_docs"],
                        ms=round(1000 * (perf_counter() - start), 2),
                    )
            rows.append(row)
            if len(rows) % 10 == 0 or len(rows) == len(cases):
                temp = checkpoint.with_suffix(".tmp.json")
                save(temp, dict(**config, cases=rows))
                temp.replace(checkpoint)
                print(len(rows), "/", len(cases), flush=True)
        stats = summary(cases, rows)
        save(checkpoint, dict(**config, summary=stats, cases=rows))
        print(stats["all"], stats["without_code"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", action="store_true", help="Use recorded Qwen hints")
    cli.add_argument("--bilingual", action="store_true", help="Include English query translations")
    args = cli.parse_args()
    evaluate(args.replay, args.bilingual)
