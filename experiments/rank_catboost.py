"""Cross-validate an optional ranking model with entire libraries held out."""

import json
from collections import Counter
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / "data/reference/dense"


def assign_folds(groups, n=5):
    counts = Counter(g["source"] for g in groups)
    if len(counts) < n:
        raise ValueError("Too few sources")
    loads = [0] * n
    result = {}
    for source, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        fold = loads.index(min(loads))
        result[source] = fold
        loads[fold] += count
    return result


def fit(groups):
    from catboost import CatBoostRanker, Pool

    pairs = [(g["id"], r) for g in groups if any(item["y"] for item in g["items"]) for r in g["items"]]
    data = Pool(
        [r["x"] for _, r in pairs], label=[r["y"] for _, r in pairs], group_id=[i for i, _ in pairs]
    )
    model = CatBoostRanker(
        loss_function="QuerySoftMax",
        iterations=80,
        depth=4,
        learning_rate=0.08,
        random_seed=42,
        thread_count=3,
        allow_writing_files=False,
        verbose=False,
    )
    return model.fit(data)


def export(groups):
    import catboost
    import numpy as np

    from techrag.search.learned import predict

    model = fit(groups)
    path = CACHE / "catboost-training.json"
    model.save_model(str(path), format="json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw["scale_and_bias"] != [1, [0]]:
        raise ValueError("Unexpected scale or bias")
    trees = []
    for tree in raw["oblivious_trees"]:
        splits = tree["splits"] or []
        if any(s["split_type"] != "FloatFeature" for s in splits):
            raise ValueError("Only numeric splits are supported")
        trees.append([[[s["float_feature_index"], s["border"]] for s in splits], tree["leaf_values"]])
    rows = [r["x"] for g in groups for r in g["items"]]
    np.testing.assert_allclose(predict(rows, trees), model.predict(rows), rtol=0, atol=1e-10)
    print("Verified", len(rows), "candidate scores")
    (CACHE / "ranker.json").write_text(
        json.dumps(dict(catboost=catboost.__version__, trees=trees)) + "\n", encoding="utf-8", newline="\n"
    )


def evaluate(groups):
    folds = assign_folds(groups)
    results = {}
    for fold in sorted(set(folds.values())):
        model = fit([g for g in groups if folds[g["source"]] != fold])
        for group in groups:
            if folds[group["source"]] != fold:
                continue
            items = group["items"]
            scores = model.predict([r["x"] for r in items], thread_count=2)
            order = sorted(range(len(items)), key=lambda i: -scores[i])
            results[group["id"]] = next((j for j, i in enumerate(order[:5], 1) if items[i]["y"]), None)
    return folds, results


if __name__ == "__main__":
    groups = json.loads((CACHE / "groups.json").read_text(encoding="utf-8"))
    report = json.loads((CACHE / "audit.json").read_text(encoding="utf-8"))
    report["folds"], results = evaluate(groups)
    original = [dict(g, items=g["plain"]) for g in groups]
    _, plain = evaluate(original)
    export(original)
    for row in report["rows"]:
        row["plain"] = plain.get(row["id"], row["prior"])
        row["catboost"] = results.get(row["id"], row["prior"])
    for mode in ("prior", "rewritten", "catboost", "plain"):
        positions = [r[mode] for r in report["rows"]]
        print(
            mode,
            positions.count(1),
            sum(bool(i) for i in positions),
            sum(1 / i for i in positions if i) / len(positions),
        )
    (CACHE / "rank-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
