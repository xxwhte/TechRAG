"""Paired dense retrieval on every documentation section, independent of rules and Qwen."""

import argparse
import json
import sqlite3
import time
from contextlib import closing
from itertools import combinations

import numpy as np
import onnxruntime as rt

from experiments.control import DIGEST, FULL_REFERENCE, load_questions
from experiments.control import ROOT as PROJECT
from experiments.encoders import Embeddings
from experiments.retrieval import metrics
from experiments.uncertainty import bootstrap
from techrag.manuals import BASE
from techrag.search.retrieval import Encoder
from techrag.search.section_index import WIDTH, artifact_key, index, sections, signature

CACHE = FULL_REFERENCE.parent / "dense"
NAMES = ("e5", "paraphrase", "bge")


class Model:
    def __init__(self, name, gpu):
        self.name = name
        self.gpu = gpu
        self.batch = 24 if name != "bge" else 12
        if name == "e5" and not gpu:
            self.encoder = Encoder()
            self.tok = self.encoder.tokenizer
            self.session = self.encoder.model
        else:
            self.encoder = Embeddings(name, gpu)
            self.tok = self.encoder.tok
            self.session = self.encoder.session
        if gpu and self.session.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("DirectML not active")
        self.tok.enable_truncation(max_length=WIDTH)

    def encode(self, texts, query=False):
        if self.name == "e5":
            texts = [("query: " if query else "passage: ") + t for t in texts]
            if not self.gpu:
                return self.encoder.encode(texts)
        return self.encoder.encode(
            texts, WIDTH if self.gpu else None, batch_size=self.batch, progress=False
        )


def build(name, gpu):
    with closing(sqlite3.connect(FULL_REFERENCE.as_uri() + "?mode=ro", uri=True)) as db:
        docs = sections(db)
    corpus = signature(docs)
    key = artifact_key(name, gpu, corpus)
    print(name, len(docs), key[:12], flush=True)
    model = Model(name, gpu)
    matrix, elapsed = index(model, [text for _, text in docs], CACHE / key)
    print(name, matrix.shape, round(elapsed, 2), "s", flush=True)
    return model, docs, matrix, elapsed, corpus, key


def targets(urls, cases):
    """Resolve labels only for evaluation. Never restrict candidates by source."""
    by_anchor = {}
    for pos, url in enumerate(urls):
        by_anchor.setdefault(url.partition("#")[2], []).append(pos)
    result = []
    for case in cases:
        ids = {
            i
            for a in case["anchors"]
            for i in by_anchor.get(a, ())
            if urls[i].startswith(BASE[case["source"]])
        }
        if not ids:
            raise ValueError(f"Missing target in snapshot: {case['anchors']}")
        result.append(ids)
    return result


def ranks(orders, labels):
    return [
        next((r for r, i in enumerate(order, 1) if i in expected), None)
        for order, expected in zip(orders, labels, strict=True)
    ]


def quality(positions):
    return {
        **metrics(positions),
        **{
            f"recall@{k}": sum(r is not None and r <= k for r in positions) / len(positions)
            for k in (20, 50, 100)
        },
    }


def validate_run(row, name, corpus, labels, count):
    if (
        row["name"] != name
        or row["corpus"] != corpus
        or row["questions"] != DIGEST
        or row["width"] != WIDTH
        or row["sections"] != count
    ):
        raise ValueError(f"Different experiment: {name}")
    limit = min(100, count)
    if any(
        len(set(order)) != limit or len(order) != limit or min(order) < 0 or max(order) >= count
        for order in row["orders"]
    ):
        raise ValueError("Invalid candidate list")
    if ranks(row["orders"], labels) != row["ranks"] or quality(row["ranks"]) != row["quality"]:
        raise ValueError("Inconsistent rankings")


def search(model, matrix, q):
    vector = model.encode([q], query=True)[0]
    scores = matrix @ vector
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite similarity")
    return np.argsort(-scores, kind="stable")[:100]


def rss():
    try:
        import psutil
    except ImportError:
        return None
    return round(psutil.Process().memory_info().rss / 1024**2, 1)


def evaluate(name, gpu=False):
    model, docs, matrix, seconds, corpus, key = build(name, gpu)
    cases = load_questions()
    urls = [u for u, _ in docs]
    labels = targets(urls, cases)
    del docs
    for case in cases[:5]:
        search(model, matrix, case["q"])
    latencies = []
    orders = []
    for case in cases:
        start = time.perf_counter()
        order = search(model, matrix, case["q"])
        latencies.append(1000 * (time.perf_counter() - start))
        orders.append(order.tolist())
    positions = ranks(orders, labels)
    result = dict(
        name=name,
        corpus=corpus,
        sections=len(urls),
        questions=DIGEST,
        key=key,
        onnxruntime=rt.__version__,
        provider=model.session.get_providers()[0],
        width=WIDTH,
        dimensions=matrix.shape[1],
        index_mib=round(matrix.nbytes / 1024**2, 1),
        build_seconds=round(seconds, 2),
        rss_mib=rss(),
        p50_ms=round(float(np.median(latencies)), 2),
        p95_ms=round(float(np.percentile(latencies, 95)), 2),
        quality=quality(positions),
        ranks=positions,
        orders=orders,
    )
    print({k: v for k, v in result.items() if k not in ("ranks", "orders")}, flush=True)
    (CACHE / f"{name}.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def fuse_orders(first, second, offset=60):
    """Equal reciprocal rank fusion. Ties depend only on the stable document ID."""
    scores = {}
    for order in (first, second):
        for pos, i in enumerate(order, 1):
            scores[i] = scores.get(i, 0) + 1 / (offset + pos)
    return sorted(scores, key=lambda i: (-scores[i], i))[:100]


def difference(left, right):
    only_left = []
    only_right = []
    for i, (a, b) in enumerate(zip(left, right, strict=True), 1):
        if (a or 101) <= 5 < (b or 101):
            only_left.append(i)
        if (b or 101) <= 5 < (a or 101):
            only_right.append(i)
    return {"left_only": only_left, "right_only": only_right}


def paired_results(runs, cases):
    rows = [
        {
            "target": (case["source"], tuple(case["anchors"])),
            "ranks": {name: runs[name]["ranks"][i] for name in NAMES},
        }
        for i, case in enumerate(cases)
    ]
    return {
        f"{a}/{b}": {
            **difference(runs[a]["ranks"], runs[b]["ranks"]),
            **bootstrap(rows, a, b),
        }
        for a, b in combinations(NAMES, 2)
    }


def report():
    with closing(sqlite3.connect(FULL_REFERENCE.as_uri() + "?mode=ro", uri=True)) as db:
        docs = sections(db)
    cases = load_questions()
    labels = targets([u for u, _ in docs], cases)
    corpus = signature(docs)
    baseline = json.loads((PROJECT / "docs/reports/reference-routing.json").read_text(encoding="utf-8"))
    if baseline["sha256"] != DIGEST or len(baseline["ranks"]) != len(cases):
        raise ValueError("Different question set")
    runs = {}
    orders = {}
    for name in NAMES:
        row = json.loads((CACHE / f"{name}.json").read_text(encoding="utf-8"))
        validate_run(row, name, corpus, labels, len(docs))
        orders[name] = row.pop("orders")
        runs[name] = row
    for a, b in combinations(NAMES, 2):
        fused = [fuse_orders(x, y) for x, y in zip(orders[a], orders[b], strict=True)]
        pos = ranks(fused, labels)
        runs[a + "+" + b] = dict(quality=quality(pos), ranks=pos)
    for result in runs.values():
        idx = list(enumerate(zip(result["ranks"], baseline["ranks"], strict=True), 1))
        result["extra_at_20"] = [i for i, (new, old) in idx if old is None and (new or 101) <= 20]
        result["by_kind"] = {
            kind: quality(
                [r for r, case in zip(result["ranks"], cases, strict=True) if case["kind"] == kind]
            )
            for kind in sorted({c["kind"] for c in cases})
        }
    paired = paired_results(runs, cases)
    output = dict(sha256=DIGEST, corpus=corpus, sections=len(docs), models=runs, paired=paired)
    for name, result in runs.items():
        print(name, result["quality"], "extra", result["extra_at_20"])
    (CACHE / "summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=(*NAMES, "report"))
    cli.add_argument("--gpu", action="store_true")
    args = cli.parse_args()
    if args.name == "report":
        report()
    else:
        evaluate(args.name, args.gpu)
