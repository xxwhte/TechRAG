"""Optional deep retrieval over one short description per documentation section."""

import argparse
import logging
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import onnxruntime as rt

from techrag.manuals import installed_manuals
from techrag.models import ROOT
from techrag.search.bge import BGE, CrossEncoder, index_id, load_index
from techrag.search.learned import learned_order
from techrag.search.query import can_expand
from techrag.search.ranking import rerank
from techrag.search.section_index import WIDTH, artifact_key, description, index, sections, signature
from techrag.storage import DB

LIMIT = 20
PAIR_WIDTH = 160


def cache_file(path):
    return path.with_suffix(".bge.npz")


class SectionEncoder:
    name = "bge"

    def __init__(self, gpu):
        self.batch = 12 if gpu else 4
        self.model = None
        self.gpu = gpu

    def encode(self, texts):
        if self.model is None:
            self.model = BGE(self.gpu)
        return self.model.encode(texts, width=WIDTH)


def build(path, gpu):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        docs = sections(db)
    digest = signature(docs)
    dest = cache_file(path)
    key = artifact_key("bge", gpu, digest)
    vectors, _ = index(SectionEncoder(gpu), [text for _, text in docs], path.parent / "dense" / key)
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".npz", delete=False) as file:
        tmp = Path(file.name)
    try:
        np.savez(tmp, key=index_id(digest, WIDTH), vectors=vectors)
        if load_index(tmp, digest, len(docs), WIDTH) is None:
            raise ValueError("Incomplete documentation index")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    print(dest.name, len(docs), "sections")


def keep_three(original, ranked):
    """Keep the first three original links, then fill open slots without duplicates."""
    return list(dict.fromkeys(original[:3] + ranked))


def answer_context(hits):
    """Keep the original lead and let the best two alternatives into the answer."""
    if hits[0].get("fused"):
        return hits[:3]
    first = hits[0]
    alternatives = sorted(hits[1:5], key=lambda hit: -hit["rerank_score"])
    if first.get("match") == "terms":
        alternatives = [
            hit
            for hit in alternatives
            if hit.get("match") == "terms" or hit["rerank_score"] > first["rerank_score"]
        ]
    return [first, *alternatives[:2]]


class ManualBGE:
    encoder = None
    cross = None
    matrix = None

    def __init__(self, path, docs, articles=None):
        self.path = path
        self.docs = docs
        self.urls = sorted(docs.first)
        self.digest = signature((url, description(docs.first[url])) for url in self.urls)
        self.gpu = "DmlExecutionProvider" in rt.get_available_providers()
        # The API serializes retrieval. Both collections can reuse the same ONNX sessions.
        self.models = articles if articles is not None else self

    @classmethod
    def open(cls, manual, docs, articles=None):
        path = cache_file(manual)
        if not path.is_file() or not all(
            (ROOT / f"{name}.{ext}").is_file() for name in ("bge", "bge-rerank") for ext in ("json", "onnx")
        ):
            return None
        engine = cls(path, docs, articles)
        with np.load(path, allow_pickle=False) as data:
            if "vectors" not in data.files or data["key"].item() != index_id(engine.digest, WIDTH):
                raise ValueError("Stale BGE index")
        return engine

    def neighbors(self, query, allowed):
        if self.matrix is None:
            self.matrix = load_index(self.path, self.digest, len(self.urls), WIDTH)
            if self.matrix is None:
                raise ValueError("BGE index changed")
        if self.models.encoder is None:
            self.models.encoder = BGE(self.gpu)
        scores = self.matrix @ self.models.encoder.encode([query], width=WIDTH)[0]
        urls = []
        for i in np.argsort(-scores, kind="stable"):
            url = self.urls[i]
            if allowed is None or url in allowed:
                urls.append(url)
                if len(urls) == LIMIT:
                    break
        return urls

    def candidates(self, original, corrected, hits, allowed, english=None):
        if not can_expand(original, self.docs) or (hits and hits[0].get("match") == "definition"):
            return None
        _, allowed, method = self.docs.resolve(corrected, allowed)
        if allowed == set() or (method and not hits):
            return None
        by_url = {}
        for hit in hits:
            by_url.setdefault(hit["url"], hit)
        ru = self.neighbors(original, allowed)
        en = self.neighbors(english, allowed) if english else []
        urls = list(dict.fromkeys([*by_url, *ru, *en]))
        if not urls:
            return None
        pairs = [dict(title="", body=description(self.docs.first[url])) for url in urls]
        if self.models.cross is None:
            self.models.cross = CrossEncoder(self.gpu)

        def score(query):
            values = self.models.cross.score(query, pairs, max_length=PAIR_WIDTH)
            return dict(zip(urls, map(float, values), strict=True))

        return by_url, ru, en, score(original), score(english) if english else {}

    def refine(self, original, corrected, hits, allowed, english=None, *, catboost=False):
        collected = self.candidates(original, corrected, hits, allowed, english)
        if collected is None:
            return hits
        by_url, ru, en, orig, eng = collected
        base = list(by_url)
        order, scores = rerank(base, [ru, en] if eng else [ru], [orig, eng] if eng else [orig])
        first = hits[0] if hits else {}
        supported = first.get("match") in {"terms", "identifier", "module", "suggestion"}
        learned = catboost and bool(eng) and first.get("match") in {"terms", "suggestion"}
        if learned:
            try:
                order = learned_order(by_url, [ru, en], orig, eng)
            except (OSError, ValueError, TypeError, KeyError, IndexError):
                logging.getLogger(__name__).warning("CatBoost unavailable, using rank fusion")
                learned = False
        # A translation alone must never turn an unsupported question into an answer.
        if base and (not supported or "(" in original and first.get("match") == "identifier"):
            order = list(dict.fromkeys(base[:1] + order))
        result = []
        for rank, url in enumerate(order[:LIMIT], 1):
            if url in by_url:
                row = dict(by_url[url])
            else:
                row = self.docs.primary(url, corrected)
                row.setdefault("excerpt", row["body"][:300])
                row["match"] = "bge"
            if (
                rank == 1
                and supported
                and url != base[0]
                and row.get("match") not in {"terms", "identifier", "module", "suggestion"}
            ):
                row["match"] = "consensus"
            row.update(score=1 / rank, rerank_score=float(scores[url]), fused=True)
            if learned:
                row["ranker"] = "catboost"
            result.append(row)
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", action="store_true", help="Использовать DirectML")
    args = cli.parse_args()
    path = installed_manuals(DB.parent)
    if path is None:
        raise SystemExit("Сначала соберите справочник")
    build(path, args.gpu)
