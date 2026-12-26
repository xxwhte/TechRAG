"""Build optional short E5 passages for public symbols from the installed manuals."""

import hashlib
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from techrag.models import MODEL_HASH, ROOT
from techrag.search.reference import ReferenceRetriever
from techrag.search.retrieval import Encoder

VERSION = "api-1"


def cache_file(path):
    return path.with_suffix(".api.npz")


def signature(engine):
    digest = hashlib.sha256((MODEL_HASH + VERSION).encode())
    for name in sorted(engine.first):
        digest.update((name + "\n" + engine.first[name]["body"][:500]).encode())
    return digest.hexdigest()


def passage(row):
    title = row["title"]
    text = row["body"][:500]
    text = re.sub(r"^(?:(?:class|property|function|method) )?[\w.]+\([^\n]*?\)\s*(?=[A-Z])", "", text)
    text = re.sub(r"\s+", " ", text)
    readable = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", title.replace("_", " ").replace(".", " "))
    return "passage: " + readable + ". " + text[:175]


def build(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        engine = ReferenceRetriever(db, None)
        key = signature(engine)
        dest = cache_file(path)
        if dest.exists():
            try:
                with np.load(dest, allow_pickle=False) as data:
                    if data["key"].item() == key and data["vectors"].shape == (len(data["urls"]), 384):
                        print("Index is up to date")
                        return
            except (BadZipFile, ValueError, KeyError, EOFError):
                print("Rebuilding damaged index")
        urls = sorted({url for urls in engine.names.values() for url in urls})
        if not urls:
            raise ValueError("Нет имён для индексации")
        encoder = Encoder()
        texts = [passage(engine.first[url]) for url in urls]
        rows = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = []
        for start in range(0, len(rows), 24):
            batch = rows[start : start + 24]
            vectors.append(encoder.encode([texts[i] for i in batch]))
            if start % 4800 == 0:
                print(start, len(rows), flush=True)
        matrix = np.vstack(vectors)[np.argsort(rows)]
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4):
            raise ValueError("Invalid manual vectors")
        with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".npz", delete=False) as f:
            tmp = Path(f.name)
        try:
            np.savez(tmp, key=key, urls=urls, vectors=matrix)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        print(dest, len(urls))


class ManualVectors:
    def __init__(self, path, engine):
        self.encoder = None
        dest = cache_file(path)
        if (
            not dest.is_file()
            or not (ROOT / "e5.onnx").is_file()
            or not (ROOT / "tokenizer.json").is_file()
        ):
            return
        try:
            with np.load(dest, allow_pickle=False) as data:
                if data["key"].item() != signature(engine):
                    return
                self.urls = data["urls"].tolist()
                self.matrix = data["vectors"]
        except BadZipFile as exc:
            raise ValueError("Повреждён индекс имён E5") from exc
        if self.matrix.shape != (len(self.urls), 384) or not all(url in engine.first for url in self.urls):
            raise ValueError("Индекс имён не соответствует справочнику")
        self.encoder = Encoder()

    def find(self, query, allowed, limit):
        if not self.encoder or allowed == set():
            return []
        scores = self.matrix @ self.encoder.encode(["query: " + query])[0]
        result = []
        for i in np.argsort(-scores, kind="stable"):
            url = self.urls[i]
            if allowed is not None and url not in allowed:
                continue
            result.append((url, float(scores[i])))
            if len(result) == limit:
                break
        return result


if __name__ == "__main__":
    from techrag.manuals import installed_manuals
    from techrag.storage import DB

    path = installed_manuals(DB.parent)
    if path is None:
        raise SystemExit("Сначала соберите справочник")
    build(path)
