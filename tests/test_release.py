import math
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from fastapi.testclient import TestClient

from experiments.encoders import sample_urls
from experiments.retrieval import metrics
from techrag.demo import CARDS, prepare_demo
from techrag.search.retrieval import diverse
from techrag.search.russian import analyze, attach, build_russian, search_russian
from techrag.storage import build_index, insert_unique, prepare
from techrag.web.api import create_app


class SearchTests(unittest.TestCase):
    def test_stemming(self):
        self.assertEqual(analyze("Генератор"), analyze("генераторами"))
        self.assertEqual(analyze("МОДЕЛИ E5 Python3"), analyze("модель e5 python3"))
        self.assertEqual(analyze("Ёлки"), analyze("елка"))

    def test_sidecar_filter_and_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp, closing(sqlite3.connect(":memory:", uri=True)) as db:
            path = Path(tmp, "stems.sqlite")
            prepare(db)
            insert_unique(
                db,
                [
                    dict(url="a", title="Генератор", text="Генераторы и генераторы.", date=""),
                    dict(url="b", title="Пример", text="Как пользоваться генераторами в Python?", date=""),
                ],
            )
            build_index(db, persist=True)
            build_russian(db, path)
            self.assertTrue(attach(db, path))
            (hit,) = search_russian(db, "генератор", 1, allowed={"b"}, body=True)
            self.assertEqual(hit["url"], "b")
            self.assertIn("генераторами", hit["body"])
            self.assertEqual(search_russian(db, "генератор", 1, allowed=set()), [])
            db.execute("DETACH DATABASE russian")
            db.execute("UPDATE articles SET text='другой текст' WHERE url='a'")
            build_index(db, persist=True)
            self.assertFalse(attach(db, path))

    def test_deduplication(self):
        hits = [{"url": x} for x in "aaabca"]
        self.assertEqual(diverse(hits, 2), [hits[0], hits[3]])
        self.assertEqual(diverse(hits, 4, per_url=2), [hits[i] for i in [0, 1, 3, 4]])

    def test_metric_boundaries(self):
        result = metrics([1, 5, 10, 11, None])
        self.assertEqual([result[f"recall@{k}"] for k in (1, 5, 10)], [0.2, 0.4, 0.6])
        self.assertEqual(result["mrr@10"], 0.26)
        self.assertAlmostEqual(result["ndcg@5"], (1 + 1 / math.log2(6)) / 5, places=6)

    def test_fixed_sample_and_no_missing_target(self):
        a = sample_urls(["a", "b", "c"], ["b"], 2)
        b = sample_urls(["c", "a", "b"], ["b"], 2)
        self.assertEqual(a, b)
        self.assertIn("b", a)
        with self.assertRaises(ValueError):
            sample_urls(["a", "b"], ["not-in-db"], 1)


class DemoTests(unittest.TestCase):
    def test_isolated_app(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            TestClient(create_app(prepare_demo(Path(tmp)), demo=True)) as client,
        ):
            info = client.get("/health").json()
            self.assertEqual(info["articles"], len(CARDS))
            self.assertTrue(info["russian"] and info["demo"])
            self.assertFalse(info["vectors"] or info["generation"])
            for resource in ["/", "/static/theme.css", "/static/app.js"]:
                self.assertEqual(client.get(resource).status_code, 200)
            result = client.get("/ask", params={"q": "генераторами", "mode": "bm25_ru"}).json()
            self.assertEqual(result["kind"], "quotes")
            self.assertIn("Генераторы", result["answer"])
            for mode in ("hybrid_ru", "rerank_ru", "unique_ru", "dual", "bge_rerank"):
                self.assertEqual(
                    client.get("/search", params={"q": "fetch", "mode": mode}).status_code, 503
                )
