"""Prepare frozen local-model hints from questions alone, before measuring retrieval."""

import hashlib
import json
from time import perf_counter

from experiments.control import ROOT
from experiments.diagnose_reference import save
from experiments.manual_embeddings import CACHE
from techrag.generation import local_model
from techrag.search.query import PROMPT, SECOND_PROMPT, suggestions
from techrag.search.translation import PROMPT as TRANSLATION
from techrag.search.translation import translate

DIGEST = "6e471651e530a19c5e74aed1fca958bffb21becc76e362b86697d59b57d985cb"
INPUT = CACHE / "final-questions.json"
META = dict(
    sha256=DIGEST, prompts=hashlib.sha256((PROMPT + SECOND_PROMPT + TRANSLATION).encode()).hexdigest()
)


def questions():
    text = (ROOT / "benchmarks/reference_final.json").read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != DIGEST:
        raise ValueError("Frozen questions changed")
    return json.loads(text)


def hints(path=INPUT):
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    if any(data.get(k) != v for k, v in META.items()) or [r["id"] for r in rows] != list(
        range(1, len(rows) + 1)
    ):
        raise ValueError("Incompatible checkpoint")
    return rows


def prepare():
    CACHE.mkdir(exist_ok=True, parents=True)
    cases = questions()
    rows = hints()
    if len(rows) == len(cases):
        return
    with local_model(True) as client:
        if client is None:
            raise RuntimeError("Need local Qwen")
        for i, c in enumerate(cases[len(rows) :], len(rows) + 1):
            t = perf_counter()
            try:
                names = suggestions(client, c["q"])
            except ValueError:
                names = []
            en = translate(client, c["q"])
            rows.append(dict(id=i, names=names, english=en, ms=round(1000 * (perf_counter() - t), 2)))
            if i % 10 == 0 or i == len(cases):
                tmp = INPUT.with_suffix(".tmp")
                save(tmp, dict(**META, rows=rows))
                tmp.replace(INPUT)
                print(i, flush=True)


if __name__ == "__main__":
    prepare()
