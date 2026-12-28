"""Small numeric CatBoost ensemble. No training dependencies in the server."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from techrag.search.ranking import reciprocal

MODEL = Path(__file__).with_name("ranker.json")


def features(base, neighbors, ru, en, extra=()):
    """Use only the candidate features visible at request time, never the source label."""
    orders = [
        base,
        *neighbors,
        sorted(ru, key=ru.get, reverse=True),
        sorted(en, key=en.get, reverse=True),
        *extra,
    ]
    ranks = [reciprocal(order) for order in orders]
    best_ru, best_en = max(ru.values()), max(en.values())
    for url in ru:
        hit = base.get(url, {})
        name = url.partition("#")[2]
        yield [
            *[r.get(url, 0) for r in ranks],
            ru[url],
            en[url],
            ru[url] - best_ru,
            en[url] - best_en,
            hit.get("similarity", 0),
            int(hit.get("match") == "terms"),
            int(hit.get("match") == "suggestion"),
            int(hit.get("match") == "identifier"),
            name.count("."),
            int(name.rsplit(".", 1)[-1][:1].isupper()),
            int("-" in name),
            int("/c-api/" in url),
        ]


@lru_cache(maxsize=1)
def ensemble():
    return json.loads(MODEL.read_text(encoding="utf-8"))["trees"]


def predict(rows, trees):
    """CatBoost symmetric numeric trees use the first split as the least significant bit."""
    data = np.asarray(rows, dtype=np.float32)
    result = np.zeros(len(data), dtype=np.float64)
    for splits, leaves in trees:
        index = np.zeros(len(data), dtype=np.int32)
        for depth, (col, border) in enumerate(splits):
            index |= (data[:, col] > np.float32(border)).astype(np.int32) << depth
        result += np.asarray(leaves)[index]
    return result


def learned_order(base, neighbors, ru, en):
    values = predict(list(features(base, neighbors, ru, en)), ensemble())
    return [url for _, url in sorted(zip(values, ru, strict=True), key=lambda pair: -pair[0])]
