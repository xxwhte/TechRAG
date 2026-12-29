"""Evaluate complementary first-stage document retrievers and BGE reranking offline."""

import argparse
import json
import sqlite3
import time
from contextlib import closing

from experiments.control import DIGEST, FULL_REFERENCE, ROOT, load_questions
from experiments.diagnose_reference import save
from experiments.manual_embeddings import (
    CACHE,
    NAMES,
    difference,
    fuse_orders,
    quality,
    ranks,
    targets,
    validate_run,
)
from experiments.uncertainty import bootstrap
from techrag.search.bge import CrossEncoder
from techrag.search.manual_bge import LIMIT, PAIR_WIDTH, keep_three
from techrag.search.section_index import sections, signature


def corpus():
    with closing(sqlite3.connect(FULL_REFERENCE.as_uri() + "?mode=ro", uri=True)) as db:
        return sections(db)


def prepare():
    """Replay the pre-tuning candidates. New rules must not change this comparison."""
    cached = json.loads((ROOT / "docs/reports/manual-pool.json").read_text(encoding="utf-8"))
    cases = load_questions()
    docs = corpus()
    if cached["questions"] != DIGEST or cached["corpus"] != signature(docs):
        raise ValueError("Stored candidates require the original questions and documentation")
    orders = cached["orders"]
    if len(orders) != len(cases) or any(
        len(set(row)) != len(row) or len(row) > LIMIT or any(not 0 <= i < len(docs) for i in row)
        for row in orders
    ):
        raise ValueError("Invalid baseline candidates")
    CACHE.mkdir(exist_ok=True, parents=True)
    save(CACHE / "baseline.json", cached)


def pools(baseline, other):
    return [list(dict.fromkeys(base + extra[:LIMIT])) for base, extra in zip(baseline, other, strict=True)]


def rescore(pool, scores):
    """Use baseline order only to break ties."""
    return sorted(pool, key=lambda i: -scores[i])


def evaluate(gpu):
    cases = load_questions()
    docs = corpus()
    digest = signature(docs)
    labels = targets([url for url, _ in docs], cases)
    orders = {}
    for name in ("baseline", *NAMES):
        result = json.loads((CACHE / (name + ".json")).read_text(encoding="utf-8"))
        if (
            result["corpus"] != digest
            or result["questions"] != DIGEST
            or len(result["orders"]) != len(cases)
        ):
            raise ValueError("Mismatched experiment: " + name)
        if name != "baseline":
            validate_run(result, name, digest, labels, len(docs))
        orders[name] = result["orders"]
    base = orders["baseline"]
    before = ranks(base, labels)
    previous = json.loads((ROOT / "docs/reports/reference-routing.json").read_text(encoding="utf-8"))
    if previous["sha256"] != DIGEST or previous["ranks"] != before:
        raise ValueError("Rebuild and verify the baseline before comparing candidate pools")
    print("Baseline", quality(before), flush=True)
    groups = {"baseline": base, **{name: pools(base, orders[name]) for name in NAMES}}
    scorer = CrossEncoder(gpu=gpu)
    if gpu and scorer.session.get_providers()[0] != "DmlExecutionProvider":
        raise RuntimeError("DirectML not active")
    scores = []
    started = time.perf_counter()
    for i, case in enumerate(cases):
        # Score a shared pair once, then evaluate each candidate pool independently.
        indices = list(dict.fromkeys(j for group in groups.values() for j in group[i]))
        hits = [dict(title="", body=docs[j][1]) for j in indices]
        values = scorer.score(case["q"], hits, max_length=PAIR_WIDTH)
        scores.append(dict(zip(indices, values, strict=True)))
        if (i + 1) % 25 == 0:
            print(i + 1, len(cases), round(time.perf_counter() - started, 1), "s", flush=True)
    results = {}
    for name, group in groups.items():
        ranked = [rescore(pool, s) for pool, s in zip(group, scores, strict=True)]
        pos = ranks(ranked, labels)
        row = dict(
            ranks=pos,
            quality=quality(pos),
            pool_hits=sum(p is not None for p in pos),
            changes=difference(before, pos),
        )
        # Keep the original ranking as an independent vote instead of dropping
        # exact name and intent matches when the cross-encoder disagrees.
        blend = [fuse_orders(a, b) for a, b in zip(base, ranked, strict=True)]
        row["blend_ranks"] = ranks(blend, labels)
        row["blend"] = quality(row["blend_ranks"])
        protected = [keep_three(a, b) for a, b in zip(base, ranked, strict=True)]
        row["protected_ranks"] = ranks(protected, labels)
        row["protected"] = quality(row["protected_ranks"])
        pairs = [
            {
                "target": (case["source"], tuple(case["anchors"])),
                "ranks": {"original": a, "protected": b},
            }
            for case, a, b in zip(cases, before, row["protected_ranks"], strict=True)
        ]
        row["paired"] = bootstrap(pairs, "original", "protected")
        if name != "baseline":
            fused = [fuse_orders(a, b[:LIMIT]) for a, b in zip(base, orders[name], strict=True)]
            row["rrf_ranks"] = ranks(fused, labels)
            row["rrf"] = quality(row["rrf_ranks"])
        results[name] = row
        print(name, "pool", row["pool_hits"], "protected", row["protected"], row["paired"])
    save(
        CACHE / "rerank.json",
        dict(
            corpus=digest,
            sha256=DIGEST,
            base_ranks=before,
            limit=LIMIT,
            pair_width=PAIR_WIDTH,
            gpu=gpu,
            models=results,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", action="store_true")
    cli.add_argument("--prepare", action="store_true")
    args = cli.parse_args()
    if args.prepare:
        prepare()
    else:
        evaluate(args.gpu)
