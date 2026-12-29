"""Measure additional coverage from Qwen rewrites without changing the app's index."""

import hashlib
import json

from fastapi.testclient import TestClient

from experiments.control import FULL_REFERENCE
from experiments.diagnose_reference import save
from experiments.independent import DIGEST, REPORT, load_cases
from experiments.manual_embeddings import CACHE
from experiments.rewrite import PROMPT
from techrag.search.bge import CrossEncoder
from techrag.search.manual_bge import PAIR_WIDTH
from techrag.search.section_index import description
from techrag.web.api import create_app


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs():
    cases = load_cases()
    baseline = read(REPORT.with_name("ranking-test.json"))
    pool = read(CACHE / "pool-test.json")
    variants = read(CACHE / "rewrite-test.json")
    if any(d["sha256"] != DIGEST or d["prompt"] != baseline["prompt"] for d in (baseline, pool, variants)):
        raise ValueError("Question set or translation prompt changed")
    if (
        pool["corpus"] != baseline["corpus"]
        or variants["rewrite"] != hashlib.sha256(PROMPT.encode()).hexdigest()
    ):
        raise ValueError("Corpus or rewrite prompt changed")
    for d in (variants, baseline):
        if [row["id"] for row in d["rows"]] != list(range(1, len(cases) + 1)):
            raise ValueError("Incomplete questions")
    return cases, baseline, pool, variants


def collect():
    cases, baseline, pool, variants = inputs()
    app = create_app(FULL_REFERENCE, reference=True, passage_vectors=False)
    rows = []
    with TestClient(app):
        tools, bge = app.state.tools, app.state.manual_bge
        if not bge or bge.digest != pool["corpus"]:
            raise ValueError("Check documentation index")
        pairs = CrossEncoder(bge.gpu)
        for i, (case, prior, p, alt) in enumerate(
            zip(cases, baseline["rows"], pool["records"], variants["rows"], strict=True), 1
        ):
            row = dict(id=i, dense=[], names=[], orig={}, eng={})
            if prior["translated"] and alt["queries"]:
                _, allowed, _ = bge.docs.resolve(p["query"], None)
                row["dense"] = [bge.neighbors(q, allowed)[:10] for q in alt["queries"]]
                row["names"] = list(
                    dict.fromkeys(url for name in alt["names"] for url in tools.resolve_name(name, allowed))
                )
                urls = list(dict.fromkeys([*row["names"], *row["dense"][0], *row["dense"][1]]))
                new = [url for url in urls if url not in p["orig"]]
                pages = [dict(title="", body=description(bge.docs.first[url])) for url in new]
                for field, query in (("orig", case["q"]), ("eng", prior["english"])):
                    values = pairs.score(query, pages, max_length=PAIR_WIDTH)
                    row[field] = dict(zip(new, map(float, values), strict=True))
            rows.append(row)
            if i % 25 == 0:
                print(i, flush=True)
    save(
        CACHE / "extra-test.json",
        dict(sha256=DIGEST, corpus=pool["corpus"], rewrite=variants["rewrite"], rows=rows),
    )


if __name__ == "__main__":
    collect()
