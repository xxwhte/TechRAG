"""Replay the frozen search hints, then generate and check real local Qwen answers."""

import argparse
import hashlib
import json
import re
from collections import Counter
from contextlib import nullcontext
from statistics import median
from unittest.mock import patch

from fastapi.testclient import TestClient

from experiments.control import FULL_REFERENCE, rank
from experiments.diagnose_reference import save
from experiments.final_questions import META, hints, questions
from experiments.independent import REPORT, snapshot
from experiments.manual_embeddings import CACHE
from techrag.web.api import create_app

NEGATIVES = [
    "Какая завтра погода в Москве?",
    "Как приготовить борщ?",
    "Сколько сейчас стоит билет до Казани?",
    "Как вызвать np.nonexistent_zzz()?",
    "Есть ли метод pandas.DataFrame.teleport_rows()?",
]
OUTPUT = CACHE / "documentation-answers.json"


def frozen_hints():
    proposals = hints(REPORT.with_name("final-questions.json"))
    ranking = json.loads(REPORT.with_name("final-ranking.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(proposals, ensure_ascii=False).encode()).hexdigest()
    if digest != ranking["inputs"] or len(proposals) != len(questions()):
        raise ValueError("Missing or modified frozen Qwen hints")
    return proposals


def inspect_answer(i, case, data):
    status = data["generation_status"]
    sources = data["sources"]
    answer = data["answer"]
    ids = sorted({int(x) for x in re.findall(r"\[(\d+)\]", answer)}) if data["kind"] == "qwen" else []
    if data["kind"] == "qwen" and (
        not ids or status != "answered" or not re.search("[а-яё]", answer, re.I)
    ):
        raise ValueError(f"Invalid generated answer for {i}")
    cited = []
    for n in ids:
        if not 1 <= n <= len(sources):
            raise ValueError(f"Invalid source number for {i}")
        hit = sources[n - 1]
        quotes = hit.get("evidence", [])
        if not quotes or any(not q or q not in hit["context"] for q in quotes):
            raise ValueError(f"Evidence not found for {i}")
        cited.append(dict(url=hit["url"], id=n, quotes=len(quotes)))
    return dict(
        id=i,
        kind=data["kind"],
        status=status,
        answer=answer if ids else None,
        citations=cited,
        target_cited=bool(rank(cited, case)) if case["anchors"] else None,
        retrieved=rank(data["results"], case) if case["anchors"] else None,
        search_ms=data["search_ms"],
        answer_ms=data["answer_ms"],
        elapsed_ms=data["elapsed_ms"],
    )


def summarize(rows, n):
    known = rows[:n]
    negatives = rows[n:]
    return dict(
        questions=len(known),
        statuses=dict(Counter(r["status"] for r in known)),
        generated=sum(r["kind"] == "qwen" for r in known),
        quotes_only=sum(r["kind"] == "quotes" for r in known),
        empty=sum(r["kind"] == "empty" for r in known),
        retrieved=sum(bool(r["retrieved"]) for r in known),
        target_cited=sum(bool(r["target_cited"]) for r in known),
        citations=sum(len(r["citations"]) for r in known),
        evidence=sum(c["quotes"] for r in known for c in r["citations"]),
        negatives=len(negatives),
        negative_empty=sum(r["kind"] == "empty" for r in negatives),
        median_ms=median(r["elapsed_ms"] for r in known),
    )


def public_report(data):
    """Keep the per-question citation audit, omit generated prose and raw excerpts."""
    rows = data["rows"]
    cases = questions()
    if any(data.get(k) != v for k, v in META.items()) or data.get("negative_questions") != NEGATIVES:
        raise ValueError("Unexpected evaluation inputs")
    if [r["id"] for r in rows] != list(range(1, len(cases) + len(NEGATIVES) + 1)):
        raise ValueError("Incomplete checkpoint")
    if data.get("summary") != summarize(rows, len(cases)):
        raise ValueError("Missing or inconsistent summary")
    result = {
        k: data[k] for k in (*META, "code", "version", "corpus", "gpu", "negative_questions", "summary")
    }
    keys = ("id", "kind", "status", "target_cited", "retrieved", "search_ms", "answer_ms", "elapsed_ms")
    result["rows"] = [
        dict(
            **{k: row[k] for k in keys},
            citations=[{k: c[k] for k in ("id", "url", "quotes")} for c in row["citations"]],
        )
        for row in rows
    ]
    result["cached_bge"] = data.get("cached_bge", False)
    return result


def load_scores(generated, code, corpus):
    """Reuse only candidate URLs and model scores. Never pass labels or answers to search."""
    data = json.loads((CACHE / "bge-scores.json").read_text(encoding="utf-8"))
    inputs = hashlib.sha256(json.dumps(generated, ensure_ascii=False).encode()).hexdigest()
    expected = dict(**META, code=code, corpus=corpus, inputs=inputs)
    if any(data.get(k) != v for k, v in expected.items()) or len(data["scores"]) != len(generated):
        raise ValueError("Incompatible BGE scores. Run experiments.final_ranking --replay --cache-scores")
    return data["scores"]


def replay_candidates(saved):
    def replay(original, corrected, hits, allowed, english):
        if saved is None:
            return None
        urls, ru, en, orig, eng = saved
        base = {}
        for hit in hits:
            base.setdefault(hit["url"], hit)
        if list(base) != urls or set(orig) != set(urls + ru + en) or (eng and set(eng) != set(orig)):
            raise ValueError("Candidates changed since BGE scoring")
        return base, ru, en, orig, eng

    return replay


def evaluate(cached_bge=False):
    cases = questions()
    generated = frozen_hints()
    app = create_app(FULL_REFERENCE, reference=True, passage_vectors=False, enable_llm=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    path = OUTPUT
    with TestClient(app) as client:
        health = client.get("/health").raise_for_status().json()
        if not all(health[k] for k in ("generation", "docs_bge", "api_vectors")):
            raise RuntimeError("Need local Qwen, BGE and E5")
        config = dict(
            **META,
            code=snapshot(),
            version=health["version"],
            corpus=app.state.manual_bge.digest,
            gpu=health["docs_bge_gpu"],
            negative_questions=NEGATIVES,
            cached_bge=cached_bge,
        )
        bge = app.state.manual_bge
        scores = load_scores(generated, config["code"], bge.digest) if cached_bge else None
        rows = []
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if all(previous.get(k) == v for k, v in config.items()) and "summary" not in previous:
                rows = previous["rows"]
        print("Starting", len(rows), health["sections"], flush=True)
        tasks = cases + [dict(q=q, anchors=[]) for q in NEGATIVES]
        for i, case in enumerate(tasks, 1):
            if i <= len(rows):
                continue
            params = dict(
                q=case["q"], scope="docs", expand=True, deep_docs=True, generate_answer=True, result_count=5
            )
            if i <= len(cases):
                proposal = generated[i - 1]
                with (
                    patch("techrag.web.api.suggestions", return_value=proposal["names"]),
                    patch("techrag.web.api.translate", return_value=proposal["english"]),
                    patch.object(bge, "candidates", side_effect=replay_candidates(scores[i - 1]))
                    if scores is not None
                    else nullcontext(),
                ):
                    response = client.get("/ask", params=params)
            else:
                response = client.get("/ask", params=params)
            row = inspect_answer(i, case, response.raise_for_status().json())
            rows.append(row)
            if i % 5 == 0 or i == len(tasks):
                tmp = path.with_suffix(".tmp")
                save(tmp, dict(**config, rows=rows))
                tmp.replace(path)
                print(i, Counter(r["status"] for r in rows), flush=True)
        summary = summarize(rows, len(cases))
        save(path, dict(**config, rows=rows, summary=summary))
        print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Export the completed audit to docs/reports")
    parser.add_argument("--cached-bge", action="store_true", help="Replay BGE scores to save GPU memory")
    args = parser.parse_args()
    if args.export:
        save(REPORT.with_name(OUTPUT.name), public_report(json.loads(OUTPUT.read_text(encoding="utf-8"))))
    else:
        evaluate(args.cached_bge)
