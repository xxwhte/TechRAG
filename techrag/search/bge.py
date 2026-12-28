"""Optional BGE-M3 index over article introductions."""

import argparse
import sqlite3
import time
from contextlib import closing

import numpy as np
import onnxruntime as rt
from tokenizers import Tokenizer

from techrag.models import COMPARISON, ROOT
from techrag.search.chunking import model_title
from techrag.storage import DB, build_index

LEAD = DB.with_name("bge-leads.npz")
WIDTH = 192
DIM = 1024
CANDIDATES = 32
PRIOR_WEIGHT = 0.5


def session(name, gpu):
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 5
    providers = ["CPUExecutionProvider"]
    if gpu:
        if "DmlExecutionProvider" not in rt.get_available_providers():
            raise RuntimeError("DirectML runtime not found")
        opts.enable_mem_pattern = False
        opts.log_severity_level = 3
        providers.insert(0, "DmlExecutionProvider")
    return rt.InferenceSession(str(ROOT / (name + ".onnx")), opts, providers=providers)


class CrossEncoder:
    """Compare query/passage pairs, keeping the complete question up to 64 tokens."""

    def __init__(self, gpu=False):
        self.tokenizer = Tokenizer.from_file(str(ROOT / "bge-rerank.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.session = session("bge-rerank", gpu)
        self.batch = 8 if gpu else 2
        self.gpu = gpu

    def score(self, query, hits, *, max_length=512):
        if not hits:
            return np.empty(0, dtype=np.float32)
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        offsets = self.tokenizer.encode(query, add_special_tokens=False).offsets
        if len(offsets) > 64:
            query = query[: offsets[63][1]]
        self.tokenizer.enable_truncation(max_length=max_length, strategy="only_second")
        self.tokenizer.enable_padding(length=max_length if self.gpu else None, pad_id=1, pad_token="<pad>")
        scores = []
        for start in range(0, len(hits), self.batch):
            pairs = [
                (query, f"{model_title(h['title'])}. {h['body']}" if h["title"] else h["body"])
                for h in hits[start : start + self.batch]
            ]
            items = self.tokenizer.encode_batch(pairs)
            inputs = {
                "input_ids": np.asarray([t.ids for t in items], dtype=np.int64),
                "attention_mask": np.asarray([t.attention_mask for t in items], dtype=np.int64),
            }
            logits = self.session.run(None, inputs)[0]
            scores.extend(logits[:, 0])
        result = np.asarray(scores, dtype=np.float32)
        if not np.all(np.isfinite(result)):
            raise ValueError("Invalid BGE reranking logits")
        return result


class BGE:
    def __init__(self, gpu=False):
        self.tokenizer = Tokenizer.from_file(str(ROOT / "bge.json"))
        self.session = session("bge", gpu)

    def encode(self, texts, width=64):
        self.tokenizer.enable_truncation(max_length=width)
        self.tokenizer.enable_padding(length=width, pad_id=1, pad_token="<pad>")
        batch = self.tokenizer.encode_batch(texts)
        ids = np.asarray([t.ids for t in batch], dtype=np.int64)
        mask = np.asarray([t.attention_mask for t in batch], dtype=np.int64)
        hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        cls = hidden[:, 0].astype(np.float32)
        norms = np.linalg.norm(cls, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("Invalid BGE embeddings")
        return cls / norms


def index_id(key, width):
    return f"bge-v1:{COMPARISON['bge'][2]}:{width}:{key}"


def load_index(path, key, count, width):
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        if data["key"].item() != index_id(key, width):
            return None
        vectors = data["vectors"]
    if vectors.shape != (count, DIM) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError(f"Invalid vectors in {path}")
    return vectors


def build(rows, key, *, gpu):
    path, width = LEAD, WIDTH
    rows = [r for r in rows if r["part"] == 1]
    if not rows:
        raise ValueError("No passages")
    if load_index(path, key, len(rows), width) is not None:
        print(path.name, "up to date")
        return
    model = BGE(gpu)
    size = 24 if gpu else 4
    tmp = path.with_suffix(".tmp.npz")
    done = 0
    vectors = np.empty((len(rows), DIM), dtype=np.float32)
    token = index_id(key, width)
    if tmp.exists():
        with np.load(tmp, allow_pickle=False) as prev:
            if prev["key"].item() == token:
                done = len(prev["vectors"])
                vectors[:done] = prev["vectors"]
    start = time.monotonic()
    stage = path.with_suffix(".stage.npz")
    for pos in range(done, len(rows), size):
        batch = rows[pos : pos + size]
        texts = [f"{model_title(r['title'])}. {r['body']}" for r in batch]
        vectors[pos : pos + size] = model.encode(texts, width)
        stop = pos + len(batch)
        if (stop - done) % (size * 100) == 0 or stop == len(rows):
            np.savez(stage, key=token, vectors=vectors[:stop])
            stage.replace(tmp)
            print(path.name, stop, "/", len(rows), round(time.monotonic() - start, 1), "s", flush=True)
    if load_index(tmp, key, len(rows), width) is None:
        raise ValueError("Incomplete BGE index")
    tmp.replace(path)


def standardize(values):
    """Put similarity scores on the same scale, including one-document filters."""
    values = np.asarray(values, dtype=np.float32)
    if not len(values):
        return values
    return (values - values.mean()) / max(float(values.std()), 1e-6)


class ArticleSearch:
    """Combine the best E5 passage with the BGE score of the article opening."""

    def __init__(self, rows, starts, leads, *, gpu=False):
        self.rows = rows
        self.starts = starts
        self.ends = np.r_[starts[1:], len(rows)]
        self.first = {rows[i]["url"]: rows[i] for i in starts}
        self.leads = leads
        self.gpu = gpu
        self.encoder = None
        self.cross = None
        self.can_rerank = all((ROOT / f"bge-rerank.{ext}").is_file() for ext in ("json", "onnx"))

    @classmethod
    def open(cls, rows, key):
        if not LEAD.is_file() or not all((ROOT / f"bge.{ext}").is_file() for ext in ("json", "onnx")):
            return None
        starts = np.asarray([i for i, r in enumerate(rows) if r["part"] == 1], dtype=np.intp)
        leads = load_index(LEAD, key, len(starts), WIDTH)
        if leads is None:
            return None
        return cls(rows, starts, leads, gpu="DmlExecutionProvider" in rt.get_available_providers())

    def candidates(self, query, cosine, limit, allowed=None):
        if self.encoder is None:
            self.encoder = BGE(self.gpu)
        lead = self.leads @ self.encoder.encode([query])[0]
        best = np.maximum.reduceat(cosine, self.starts)
        scores = standardize(best) + standardize(lead)
        order = np.argsort(-scores, kind="stable")
        hits = []
        for j in order:
            left, right = self.starts[j], self.ends[j]
            if allowed is not None and self.rows[left]["url"] not in allowed:
                continue
            index = left + np.argmax(cosine[left:right])
            row = self.rows[index]
            hits.append(
                dict(
                    **row,
                    score=float(scores[j]),
                    cosine=float(best[j]),
                    lead_score=float(lead[j]),
                    excerpt=row["body"][:260] + "…",
                )
            )
            if len(hits) >= limit:
                break
        return hits

    def pair_scores(self, query, hits):
        if not self.can_rerank:
            raise RuntimeError("Missing BGE reranker")
        if self.cross is None:
            self.cross = CrossEncoder(self.gpu)
        # Reuse the logit when the best passage is the opening itself.
        best = self.cross.score(query, hits)
        opening = best.copy()
        changed = [i for i, h in enumerate(hits) if h["part"] != 1]
        if changed:
            opening[changed] = self.cross.score(query, [self.first[hits[i]["url"]] for i in changed])
        return best, opening

    def rescore(self, query, hits):
        if not hits:
            return []
        best, opening = self.pair_scores(query, hits)
        scores = standardize((best + opening) * 0.5) + PRIOR_WEIGHT * standardize(
            [h["score"] for h in hits]
        )
        ranked = []
        for i, hit in enumerate(hits):
            source = self.first[hit["url"]] if opening[i] > best[i] else hit
            ranked.append(
                dict(
                    source,
                    excerpt=source["body"][:260] + "…",
                    hybrid_rank=i + 1,
                    hybrid_score=hit["score"],
                    score=float(scores[i]),
                )
            )
        return sorted(ranked, key=lambda h: -h["score"])


if __name__ == "__main__":
    from techrag.search.retrieval import documents, signature

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", action="store_true")
    args = cli.parse_args()
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        build_index(db)
        rows = documents(db)
    key = signature(rows)
    build(rows, key, gpu=args.gpu)
