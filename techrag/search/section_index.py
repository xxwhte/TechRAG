"""Shared, resumable vector indexing for documentation sections."""

import hashlib
import json
import time

import numpy as np
import onnxruntime as rt

from techrag.models import ROOT
from techrag.search.manual_vectors import passage

WIDTH = 96
BLOCK = 1536


def description(row):
    return passage(row).removeprefix("passage: ")


def sections(db):
    rows = db.execute("SELECT url,title,body FROM fragments WHERE part=1 ORDER BY url")
    docs = [(url, description(dict(title=title, body=body))) for url, title, body in rows]
    if (
        not docs
        or len(docs) != db.execute("SELECT count(*) FROM articles").fetchone()[0]
        or len({url for url, _ in docs}) != len(docs)
    ):
        raise ValueError("Expected one first passage per section")
    return docs


def signature(docs):
    digest = hashlib.sha256()
    for pair in docs:
        digest.update(json.dumps(pair, ensure_ascii=False).encode() + b"\n")
    return digest.hexdigest()


def artifact_key(name, gpu, corpus):
    graph = "e5-float" if name == "e5" and gpu else name
    tokenizer = "tokenizer" if name == "e5" else name
    key = hashlib.sha256(f"v1:{name}:{gpu}:{WIDTH}:{BLOCK}:{corpus}:{rt.__version__}".encode())
    for path in (ROOT / (graph + ".onnx"), ROOT / (tokenizer + ".json")):
        with path.open("rb") as f:
            key.update(hashlib.file_digest(f, "sha256").digest())
    return key.hexdigest()


def index(model, texts, directory):
    """Checkpoint in length order so interrupted runs can resume on the same corpus."""
    directory.mkdir(parents=True, exist_ok=True)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    total = 0.0
    matrix = None
    for start in range(0, len(order), BLOCK):
        ids = order[start : start + BLOCK]
        path = directory / f"{start}.npz"
        if not path.exists():
            t = time.perf_counter()
            vectors = np.vstack(
                [
                    model.encode([texts[i] for i in ids[j : j + model.batch]])
                    for j in range(0, len(ids), model.batch)
                ]
            )
            elapsed = time.perf_counter() - t
            if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
                raise ValueError("Non-unit section vectors")
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, vectors=vectors, seconds=elapsed)
            tmp.replace(path)
            print(model.name, start + len(ids), "/", len(order), round(elapsed, 2), "s", flush=True)
        with np.load(path, allow_pickle=False) as data:
            vectors = data["vectors"]
            total += float(data["seconds"])
        if matrix is None:
            matrix = np.empty((len(order), vectors.shape[1]), dtype=np.float32)
        if vectors.shape != (len(ids), matrix.shape[1]) or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1, atol=1e-4
        ):
            raise ValueError(f"Bad checkpoint: {path}")
        matrix[ids] = vectors
    return matrix, total
