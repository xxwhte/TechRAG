"""Cache Qwen translations separately from relevance labels and predicted API names."""

import argparse
import hashlib
import json
from time import perf_counter

from experiments import control, independent
from experiments.diagnose_reference import save
from experiments.manual_embeddings import CACHE
from techrag.generation import local_model
from techrag.search.translation import PROMPT, translate

SETS = {
    "dev": (control.load_questions, control.DIGEST),
    "test": (independent.load_cases, independent.DIGEST),
}


def identity(split):
    return dict(sha256=SETS[split][1], prompt=hashlib.sha256(PROMPT.encode()).hexdigest())


def generate(split):
    cases = SETS[split][0]()
    CACHE.mkdir(exist_ok=True, parents=True)
    file = CACHE / f"translations-{split}.json"
    meta = identity(split)
    rows = []
    if file.exists():
        data = json.loads(file.read_text(encoding="utf-8"))
        if all(data.get(k) == v for k, v in meta.items()):
            rows = data["rows"]
    if len(rows) == len(cases):
        return
    with local_model(True) as client:
        if client is None:
            raise RuntimeError("Local Qwen is required")
        for i, c in enumerate(cases[len(rows) :], len(rows) + 1):
            t = perf_counter()
            text = translate(client, c["q"])
            rows.append(dict(id=i, text=text, ms=round(1000 * (perf_counter() - t), 2)))
            if i % 20 == 0 or i == len(cases):
                tmp = file.with_suffix(".tmp.json")
                save(tmp, dict(**meta, rows=rows))
                tmp.replace(file)
                print(split, i, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=SETS)
    generate(cli.parse_args().split)
