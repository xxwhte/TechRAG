"""Audit misses and export label-free ranking features separately from the training target."""

import statistics

from experiments.control import rank
from experiments.diagnose_reference import save
from experiments.manual_embeddings import CACHE
from experiments.rewrite_pool import inputs, read
from techrag.search.learned import features
from techrag.search.ranking import rerank


def position(urls, case):
    return rank([dict(url=u) for u in urls], case, k=len(urls))


def classify(result, pool_rank, confidence):
    if result:
        return "found"
    if not pool_rank:
        return "retrieval"
    return "abstained" if confidence == "low" else "ranking"


def training_rows(p, extra, case):
    base = {h["url"]: h for h in p["base"]}
    ru, en = p["orig"], p["eng"]
    additional = []
    if extra:
        ru, en = ru | extra["orig"], en | extra["eng"]
        additional = [extra["names"], *(extra["dense"] or [[], []])]
    vectors = features(base, [p["ru"], p["en"]], ru, en, additional)
    for url, vector in zip(ru, vectors, strict=True):
        yield dict(x=vector, y=int(bool(position([url], case))))


def audit():
    cases, baseline, pool, variants = inputs()
    extra = read(CACHE / "extra-test.json")
    if (
        extra["corpus"] != pool["corpus"]
        or extra["rewrite"] != variants["rewrite"]
        or extra["sha256"] != pool["sha256"]
    ):
        raise ValueError("Incompatible candidate snapshot")
    records, groups, times = [], [], []
    for i, (case, row, p, ext, alt) in enumerate(
        zip(cases, baseline["rows"], pool["records"], extra["rows"], variants["rows"], strict=True), 1
    ):
        if ext["id"] != i:
            raise ValueError("Invalid row order")
        current = row["both"]
        base = [h["url"] for h in p["base"]]
        before = list(dict.fromkeys([*base, *p["ru"], *p["en"]]))
        coverage = position(before, case)
        after = position([*before, *ext["orig"]], case)
        category = classify(current["result"], coverage, current["confidence"])
        if current["result"] and not coverage:
            raise ValueError("Missing original hit")
        if row["translated"]:
            times.append(alt["ms"])
        slot = position(base, case)
        expanded = current["result"]
        if p["eng"]:
            order, _ = rerank(base, [p["ru"], p["en"]], [p["orig"], p["eng"]])
            slot = position(order, case)
            if current["confidence"] != "low":
                ru, en = (p[k] | ext[k] for k in ("orig", "eng"))
                orders = [p["ru"], p["en"], *ext["dense"]]
                order, _ = rerank(base, orders, [ru, en])
                if p["base"] and p["base"][0].get("match") == "semantic":
                    order = list(dict.fromkeys(base[:1] + order))
                expanded = position(order[:5], case)
                groups.append(
                    dict(
                        id=i,
                        source=case["source"],
                        items=list(training_rows(p, ext, case)),
                        plain=list(training_rows(p, None, case)),
                    )
                )
        records.append(
            dict(
                id=i,
                category=category,
                prior=current["result"],
                pool=bool(coverage),
                base=position(base, case),
                ru=position(p["ru"], case),
                en=position(p["en"], case),
                before_guard=slot,
                extra_pool=bool(after),
                rewritten=expanded,
                used=bool(ext["dense"]),
            )
        )
    stats = dict(
        coverage=sum(r["pool"] for r in records),
        expanded=sum(r["extra_pool"] for r in records),
        rewrites=sum(r["used"] for r in records),
        median_ms=statistics.median(times),
    )
    save(
        CACHE / "audit.json",
        dict(sha256=baseline["sha256"], corpus=baseline["corpus"], summary=stats, rows=records),
    )
    save(CACHE / "groups.json", groups)
    print(stats)


if __name__ == "__main__":
    audit()
