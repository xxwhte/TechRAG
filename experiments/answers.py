"""Run real local /ask requests with Qwen. No web server or remote API required."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

from fastapi.testclient import TestClient

from techrag.generation import EVIDENCE_SYSTEM, SCHEMA, SYSTEM, VERIFY_SCHEMA, VERIFY_SYSTEM
from techrag.search.retrieval import MODES, signature
from techrag.web.api import create_app

CASES = Path(__file__).resolve().parents[1] / "benchmarks" / "answers.json"


def evaluate_case(case, response):
    answer = response["answer"]
    generated = response["kind"] == "qwen"
    sources = response["sources"]
    refs = {int(i) for i in re.findall(r"\[(\d+)\]", answer)} if generated else set()
    if any(not 1 <= i <= len(sources) for i in refs):
        raise ValueError("Invalid source in API response")
    cited = []
    for i in sorted(refs):
        hit = sources[i - 1]
        quotes = hit.get("evidence", [])
        if any(quote not in hit["context"] for quote in quotes):
            raise ValueError("Evidence missing from source")
        cited.append(dict(id=i, url=hit["url"], part=hit["part"], evidence=quotes))
    text = re.sub(r"\[\d+\]", "", answer)
    match = generated and all(re.search(x, text, re.IGNORECASE) for x in case["checks"])
    target_cited = any(h["url"] == case["target"] for h in cited)
    return dict(
        id=case["id"],
        question=case["question"],
        target=case["target"],
        reference=case["reference"],
        answer=answer,
        kind=response["kind"],
        status=response["generation_status"],
        citations=cited,
        review=response.get("review"),
        target_cited=target_cited if case["target"] else None,
        matches_reference=match if case["target"] else None,
        search_ms=response["search_ms"],
        answer_ms=response["answer_ms"],
        elapsed_ms=response["elapsed_ms"],
    )


def summarize(rows):
    known = [r for r in rows if r["target"]]
    unknown = [r for r in rows if not r["target"]]
    return dict(
        statuses=Counter(r["status"] for r in rows),
        answerable=len(known),
        generated=sum(r["kind"] == "qwen" for r in known),
        target_cited=sum(r["target_cited"] for r in known),
        keyword_match=sum(r["matches_reference"] for r in known),
        keyword_and_target=sum(r["matches_reference"] and r["target_cited"] for r in known),
        negatives=len(unknown),
        explicit_abstentions=sum(r["status"] == "abstained" for r in unknown),
        rejected_negatives=sum(r["status"] == "rejected" for r in unknown),
        negative_answers=sum(r["kind"] != "empty" for r in unknown),
        citations=sum(len(r["citations"]) for r in rows),
        evidence_quotes=sum(len(c["evidence"]) for r in rows for c in r["citations"]),
        median_elapsed_ms=median(r["elapsed_ms"] for r in rows),
        median_answer_ms=median(r["answer_ms"] for r in rows),
    )


def run(mode, evidence, review, dataset=CASES):
    cases = json.loads(dataset.read_text(encoding="utf-8"))
    rows = []
    app = create_app(enable_llm=True, use_evidence=evidence, review=review)
    with TestClient(app) as client:
        health = client.get("/health").raise_for_status().json()
        if (
            not health["generation"]
            or not health["vectors"]
            or (mode.startswith("rerank") and not health["reranker"])
            or (mode.endswith("_ru") and not health["russian"])
        ):
            raise RuntimeError(f"Модели не загружены. Проверь data/models/engine.log и /health. {health}")
        if any(c["target"] and c["target"] not in app.state.catalog for c in cases):
            raise ValueError("Отсутствуют целевые статьи")
        index = signature(app.state.engine.rows)
        print(health, flush=True)
        for case in cases:
            data = (
                client.get("/ask", params={"q": case["question"], "mode": mode}).raise_for_status().json()
            )
            row = evaluate_case(case, data)
            if data["mode"] != mode or row["status"] in {"disabled", "unavailable", "no_context", "error"}:
                raise RuntimeError(f"Не удалось вызвать модель для вопроса {case['id']}: {row['status']}")
            rows.append(row)
            print(case["id"], row["status"], row["elapsed_ms"], flush=True)
    spec = EVIDENCE_SYSTEM + json.dumps(SCHEMA) if evidence else SYSTEM
    if review:
        spec += VERIFY_SYSTEM + json.dumps(VERIFY_SCHEMA)
    return dict(
        health=health,
        model="Qwen3-4B Q4_K_M",
        mode=mode,
        evidence=evidence,
        review=review,
        index=index,
        prompt_hash=hashlib.sha256(spec.encode()).hexdigest(),
        dataset_hash=hashlib.sha256(dataset.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        summary=summarize(rows),
        cases=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--legacy", action="store_true", help="Run the baseline generation prompt")
    group.add_argument("--anchors", action="store_true", help="Use anchored quotes without review")
    cli.add_argument("--mode", choices=MODES, default="hybrid")
    cli.add_argument("--report", type=Path, default=Path("data/qwen-hybrid.json"))
    cli.add_argument("--dataset", type=Path, default=CASES)
    args = cli.parse_args()
    report = run(args.mode, not args.legacy, not (args.legacy or args.anchors), args.dataset)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(report["summary"])
