"""Multilingual E5 embeddings and rank fusion over SQLite FTS5 chunks."""

import hashlib
import re
import sqlite3
from contextlib import closing
from typing import Literal, get_args

import numpy as np
import onnxruntime as rt
from tokenizers import Tokenizer

from techrag.models import MODEL_HASH, ROOT
from techrag.search.bge import CANDIDATES, ArticleSearch
from techrag.search.chunking import model_title
from techrag.search.russian import INDEX, attach, search_russian
from techrag.storage import DB, build_index, search

Mode = Literal[
    "bm25",
    "bm25_ru",
    "dense",
    "hybrid",
    "hybrid_ru",
    "unique_ru",
    "rerank",
    "rerank_ru",
    "dual",
    "bge_rerank",
]
MODES = get_args(Mode)

CACHE = ROOT.parent / "vectors.npz"
POOL_SIZE = 20
RRF_WEIGHT = 1.2
RRF_OFFSET = 20
RU_WEIGHT = 4.0
RU_OFFSET = 5


def diverse(hits, limit, per_url=1):
    """Keep the original order while bounding repeated passages from a document."""
    counts = {}
    chosen = []
    for hit in hits:
        url = hit["url"]
        if counts.get(url, 0) < per_url:
            chosen.append(hit)
            counts[url] = counts.get(url, 0) + 1
            if len(chosen) == limit:
                break
    return chosen


def fuse(dense, lexical, *, weight=RRF_WEIGHT, offset=RRF_OFFSET):
    """Weighted reciprocal ranks, preserving dense order for tied scores."""
    scores = {i: weight / (offset + rank) for rank, i in enumerate(dense, 1)}
    for rank, i in enumerate(lexical, 1):
        scores[i] = scores.get(i, 0) + 1 / (offset + rank)
    return scores


class Reranker:
    """Score each question and passage as a pair using multilingual MiniLM."""

    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(ROOT / "minilm.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = rt.SessionOptions()
        options.intra_op_num_threads = 5
        self.model = rt.InferenceSession(
            str(ROOT / "minilm.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def score(self, query, hits):
        scores = []
        offsets = self.tokenizer.encode(query, add_special_tokens=False).offsets
        if len(offsets) > 64:
            query = query[: offsets[63][1]]
        for start in range(0, len(hits), 4):
            batch = self.tokenizer.encode_batch(
                [(query, f"{model_title(hit['title'])}. {hit['body']}") for hit in hits[start : start + 4]]
            )
            (logits,) = self.model.run(
                None,
                {
                    "input_ids": np.asarray([t.ids for t in batch], dtype=np.int64),
                    "attention_mask": np.asarray([t.attention_mask for t in batch], dtype=np.int64),
                },
            )
            scores.extend(logits[:, 0].tolist())
        return scores


class Encoder:
    def __init__(self, *, gpu=False, fp32=False):
        self.tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = rt.SessionOptions()
        options.intra_op_num_threads = 5
        providers = ["CPUExecutionProvider"]
        if gpu:
            if "DmlExecutionProvider" not in rt.get_available_providers():
                raise RuntimeError("Установите onnxruntime-directml в отдельное окружение")
            options.enable_mem_pattern = False
            options.execution_mode = rt.ExecutionMode.ORT_SEQUENTIAL
            options.log_severity_level = 3
            providers.insert(0, "DmlExecutionProvider")
            self.tokenizer.enable_padding(length=440, pad_id=1, pad_token="<pad>")
        path = ROOT / ("e5-float.onnx" if fp32 or gpu else "e5.onnx")
        self.model = rt.InferenceSession(str(path), options, providers=providers)

    def encode(self, texts):
        batch = self.tokenizer.encode_batch(texts)
        if any(len(t.ids) > 512 for t in batch):
            raise ValueError("Слишком длинный вход E5")
        ids = np.array([t.ids for t in batch], dtype=np.int64)
        mask = np.array([t.attention_mask for t in batch], dtype=np.int64)
        (hidden,) = self.model.run(
            None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        )
        pooled = (hidden * mask[:, :, None].astype(np.float32)).sum(1)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)


def documents(db):
    return [
        dict(url=u, part=i, title=t, body=b)
        for u, i, t, b in db.execute("SELECT url, part, title, body FROM fragments ORDER BY url, part")
    ]


def signature(rows):
    digest = hashlib.sha256((MODEL_HASH + ":v1").encode())
    for row in rows:
        digest.update(repr(row).encode())
    return digest.hexdigest()


def index_vectors(db, cache=CACHE, *, gpu=False):
    rows = documents(db)
    if not rows:
        raise ValueError("Нет статей для индексации")
    key = signature(rows)
    if cache.exists():
        with np.load(cache) as data:
            if data["key"].item() == key:
                print("Index is up to date")
                return
    encoder = Encoder(gpu=gpu)
    size = 16 if gpu else 8
    vectors = []
    for i in range(0, len(rows), size):
        batch = [f"passage: {model_title(r['title'])}. {r['body']}" for r in rows[i : i + size]]
        vectors.append(encoder.encode(batch))
        if i % 1600 == 0:
            print(i, "/", len(rows), flush=True)
    tmp = cache.with_suffix(".tmp.npz")
    matrix = np.vstack(vectors)
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4):
        raise ValueError("Повреждённый или нулевой эмбеддинг")
    np.savez(tmp, key=key, vectors=matrix, fp32=gpu)
    tmp.replace(cache)
    print("Indexed", len(rows))


class Retriever:
    def __init__(self, db, cache=CACHE, *, russian_index=None):
        self.db = db
        self.articles = None
        self.encoder = None
        self.reranker = None
        if russian_index is None and cache == CACHE:
            russian_index = INDEX
        self.russian = russian_index is not None and attach(db, russian_index)
        self.rows = documents(db)
        if cache is None or not cache.exists():
            return
        key = signature(self.rows)
        with np.load(cache, allow_pickle=False) as data:
            if data["key"].item() != key:
                return
            self.vectors = data["vectors"]
            fp32 = bool(data.get("fp32", False)) and (ROOT / "e5-float.onnx").is_file()
        if (ROOT / "e5.onnx").is_file() and (ROOT / "tokenizer.json").is_file():
            self.encoder = Encoder(fp32=fp32)
            if cache == CACHE:
                self.articles = ArticleSearch.open(self.rows, key)
            self.positions = {(row["url"], row["part"]): i for i, row in enumerate(self.rows)}
            if (ROOT / "minilm.onnx").is_file() and (ROOT / "minilm.json").is_file():
                self.reranker = Reranker()

    def find(self, query, k=5, mode="hybrid", *, body=False, allowed=None, pool_size=None):
        if k < 1 or (allowed is not None and not allowed) or not re.search(r"[^\W_]", query):
            return []
        if mode.endswith("_ru") and not self.russian:
            raise RuntimeError("Нужен индекс русского BM25")
        if mode == "bm25_ru":
            return search_russian(self.db, query, k, body=body, allowed=allowed)
        if mode == "unique_ru":
            return diverse(self.find(query, 60, "hybrid_ru", body=body, allowed=allowed), k)
        if mode in {"rerank", "rerank_ru"}:
            if not self.reranker:
                raise RuntimeError("MiniLM не загружена")
            if mode == "rerank_ru":
                candidates = self.find(query, 60, "hybrid_ru", body=True, allowed=allowed)
                for position, hit in enumerate(candidates, 1):
                    hit["hybrid_rank"] = position
                pool = diverse(candidates, max(k, pool_size or POOL_SIZE), per_url=2)
            else:
                pool = self.find(
                    query, max(k, pool_size or POOL_SIZE), "hybrid", body=True, allowed=allowed
                )
            scores = self.reranker.score(query, pool)
            for rank, (hit, score) in enumerate(zip(pool, scores, strict=True), 1):
                hit.update(hybrid_rank=hit.get("hybrid_rank", rank), hybrid_score=hit["score"], score=score)
                if not body:
                    hit.pop("body")
            ranked = sorted(pool, key=lambda hit: -hit["score"])
            return diverse(ranked, k) if mode == "rerank_ru" else ranked[:k]
        if mode in {"dual", "bge_rerank"}:
            if self.articles is None:
                raise RuntimeError("Missing BGE article index")
            vector = self.encoder.encode(["query: " + query])[0]
            limit = max(k, pool_size or CANDIDATES) if mode == "bge_rerank" else k
            hits = self.articles.candidates(query, self.vectors @ vector, limit, allowed)
            if mode == "bge_rerank":
                hits = self.articles.rescore(query, hits)[:k]
            if not body:
                for hit in hits:
                    hit.pop("body")
            return hits
        if mode == "bm25" or self.encoder is None:
            return search(self.db, query, k, include_body=body, allowed=allowed)
        vector = self.encoder.encode(["query: " + query])[0]
        cos = self.vectors @ vector
        if allowed is None:
            order = np.argsort(-cos, kind="stable")[: max(k, 60)]
        else:
            indices = np.fromiter(
                (i for i, row in enumerate(self.rows) if row["url"] in allowed), dtype=np.intp
            )
            order = indices[np.argsort(-cos[indices], kind="stable")[: max(k, 60)]]
        if mode == "dense":
            scores = {i: float(cos[i]) for i in order}
            lexical = {}
        else:
            # Weighted reciprocal rank fusion. The raw BM25 and cosine scales differ.
            lexical = {}
            lexical_search = search_russian if mode == "hybrid_ru" else search
            for hit in lexical_search(self.db, query, 60, allowed=allowed):
                i = self.positions[hit["url"], hit["part"]]
                lexical[i] = hit["excerpt"]
            scores = (
                fuse(order, lexical, weight=RU_WEIGHT, offset=RU_OFFSET)
                if mode == "hybrid_ru"
                else fuse(order, lexical)
            )
        hits = []
        for i in sorted(scores, key=scores.get, reverse=True)[:k]:
            row = self.rows[i].copy()
            row.update(
                score=scores[i], cosine=float(cos[i]), excerpt=lexical.get(i, row["body"][:260] + "…")
            )
            if not body:
                row.pop("body")
            hits.append(row)
        return hits


if __name__ == "__main__":
    with closing(sqlite3.connect(DB.as_uri() + "?mode=rw", uri=True)) as db:
        build_index(db, persist=True)
        index_vectors(db)
