"""Paired dense-only comparison on a deterministic, target-enriched 500-document slice."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import onnxruntime as rt
from tokenizers import Tokenizer

from experiments.retrieval import cases, summarize
from techrag.models import ROOT
from techrag.search.chunking import model_title, passages
from techrag.storage import DB

VARIANTS = {"bge": [(440, 48)], "paraphrase": [(440, 48)], "e5": [(440, 48), (440, 0), (256, 48), (256, 0)]}


def sample_urls(urls, targets, n=500):
    chosen = set(targets)
    available = set(urls)
    if not chosen <= available:
        raise ValueError("Missing target document")
    others = sorted(available - chosen, key=lambda u: hashlib.sha256(u.encode()).digest())
    if not len(chosen) <= n <= len(chosen) + len(others):
        raise ValueError("Invalid sample size")
    return sorted(chosen | set(others[: n - len(chosen)]))


class Embeddings:
    def __init__(self, name, gpu):
        self.name = name
        self.tok = Tokenizer.from_file(str(ROOT / ("tokenizer.json" if name == "e5" else name + ".json")))
        self.tok.no_truncation()
        options = rt.SessionOptions()
        options.intra_op_num_threads = 4
        providers = ["CPUExecutionProvider"]
        if gpu:
            if "DmlExecutionProvider" not in rt.get_available_providers():
                raise RuntimeError("DirectML runtime not found")
            options.enable_mem_pattern = False
            options.log_severity_level = 3
            providers.insert(0, "DmlExecutionProvider")
        model = "e5-float" if name == "e5" else name
        self.session = rt.InferenceSession(str(ROOT / (model + ".onnx")), options, providers=providers)
        self.names = {x.name for x in self.session.get_inputs()}

    def encode(self, texts, width, *, batch_size=None, progress=True):
        self.tok.enable_padding(length=width, pad_id=1, pad_token="<pad>")
        batch = batch_size or (8 if self.name == "bge" else 16)
        results = []
        for i in range(0, len(texts), batch):
            group = self.tok.encode_batch(texts[i : i + batch])
            if any(len(t.ids) > 512 for t in group):
                raise ValueError("Passage exceeds the comparison budget")
            ids = np.asarray([t.ids for t in group], dtype=np.int64)
            mask = np.asarray([t.attention_mask for t in group], dtype=np.int64)
            inputs = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.names:
                inputs["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, inputs)[0].astype(np.float32)
            vectors = (
                hidden[:, 0]
                if self.name == "bge"
                else (hidden * mask[:, :, None].astype(np.float32)).sum(1)
            )
            norm = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.all(np.isfinite(norm) & (norm > 0)):
                raise ValueError("Invalid embeddings")
            results.append(vectors / norm)
            if progress and i % 512 == 0:
                print(self.name, i, "/", len(texts), flush=True)
        return np.vstack(results)


def experiment(name, gpu, docs, rows):
    encoder = Embeddings(name, gpu)
    q_prefix, d_prefix = ("query: ", "passage: ") if name == "e5" else ("", "")
    queries = encoder.encode([q_prefix + r["query"] for r in rows], 64)
    counts = {}
    for limit, overlap in VARIANTS[name]:
        key = f"{name}_{limit}_{overlap}"
        urls, texts = [], []
        for url, title, body in docs:
            for part in passages(body, title, limit=limit, overlap=overlap):
                texts.append(f"{d_prefix}{model_title(title)}. {part}")
                urls.append(url)
        vectors = encoder.encode(texts, limit)
        counts[key] = len(texts)
        scores = queries @ vectors.T
        for row, order in zip(rows, np.argsort(-scores, axis=1, kind="stable"), strict=True):
            row["ranks"][key] = next(j for j, i in enumerate(order, 1) if urls[i] == row["target"])
        print(key, counts[key], flush=True)
    return counts


def run(db, gpu, names):
    rows = [dict(**case, ranks={}) for case in cases(db)]
    urls = sample_urls((r[0] for r in db.execute("SELECT url FROM articles")), (r["target"] for r in rows))
    docs = [
        db.execute("SELECT url,title,text FROM articles WHERE url=?", (url,)).fetchone() for url in urls
    ]
    counts = {}
    for name in names:
        counts.update(experiment(name, gpu, docs, rows))
    return dict(
        articles=len(docs), urls=urls, chunks=counts, directml=gpu, summary=summarize(rows), cases=rows
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--gpu", action="store_true")
    cli.add_argument("--models", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    cli.add_argument("--report", type=Path, default=Path("data/encoders.json"))
    args = cli.parse_args()
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        result = run(db, args.gpu, args.models)
    args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(result["summary"]["all"])
