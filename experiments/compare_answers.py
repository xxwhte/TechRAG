"""Pair saved Qwen answers by dataset and question. Does not start any models."""

import json
from pathlib import Path
from statistics import median

REPORTS = Path(__file__).resolve().parents[1] / "docs" / "reports"
METHODS = {
    "hybrid": ("hybrid", "Hybrid · базовый запуск"),
    "hybrid-repeat": ("hybrid", "Hybrid · повтор"),
    "dual": ("dual", "E5 + BGE-M3"),
    "bge": ("bge_rerank", "С BGE-reranker"),
}
DATASETS = {"qwen": "Разработка", "holdout": "Контроль"}


def passed(row):
    """Match the reference keywords and URL. A negative should produce an empty answer."""
    if row["target"]:
        return row["kind"] == "qwen" and row["matches_reference"] and row["target_cited"]
    return row["kind"] == "empty"


def stats(rows):
    known = [r for r in rows if r["target"]]
    negative = [r for r in rows if not r["target"]]
    return dict(
        n=len(rows),
        known=len(known),
        negative=len(negative),
        generated=sum(r["kind"] == "qwen" for r in known),
        keywords=sum(r["matches_reference"] for r in known),
        target=sum(r["target_cited"] for r in known),
        both=sum(passed(r) for r in known),
        refused=sum(passed(r) for r in negative),
        **{k: median(r[k] for r in rows) for k in ("elapsed_ms", "search_ms", "answer_ms")},
    )


def pair(group, reports):
    base = reports["hybrid"]
    for key, report in reports.items():
        fields = ("model", "index", "dataset_hash", "prompt_hash", "evidence", "review")
        if any(report[f] != base[f] for f in fields) or report["mode"] != METHODS[key][0]:
            raise ValueError(f"Incompatible run {group}/{key}")
        if not report["health"]["generation"] or not report["review"] or not report["evidence"]:
            raise ValueError("Expected reviewed Qwen answers")
    result = []
    for items in zip(*(reports[name]["cases"] for name in METHODS), strict=True):
        if len({(r["id"], r["question"], r["target"], r["reference"]) for r in items}) != 1:
            raise ValueError("Different questions or targets")
        if any(r["status"] not in {"answered", "abstained", "rejected"} for r in items):
            raise ValueError("Generation failed or fell back to quotes")
        result.append((group, dict(zip(METHODS, items, strict=True))))
    return result


def compare(folder=REPORTS):
    pairs = []
    for group in DATASETS:
        reports = {
            k: json.loads((folder / f"{group}-{k}.json").read_text(encoding="utf-8")) for k in METHODS
        }
        pairs.extend(pair(group, reports))
    summary = {}
    for group in ("all", *DATASETS):
        selection = [r for name, r in pairs if group in ("all", name)]
        summary[group] = {k: stats([r[k] for r in selection]) for k in METHODS}
    return pairs, summary


if __name__ == "__main__":
    pairs, summary = compare()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for group, rows in pairs:
        outcomes = [passed(r) for r in rows.values()]
        if len(set(outcomes)) > 1:
            print(group, rows["hybrid"]["id"], outcomes, rows["hybrid"]["question"])
