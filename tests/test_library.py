import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np

from techrag.catalog import allowed_urls, load_catalog, options
from techrag.generation import generate
from techrag.ingest.library import build
from techrag.search.chunking import passages
from techrag.search.retrieval import Retriever
from techrag.storage import build_index, insert_unique, prepare, search


class CharTokenizer:
    """A deterministic budget test without downloading model weights in CI."""

    def encode(self, text, add_special_tokens=True):
        self.ids = list(text) + ([0, 0] if add_special_tokens else [])
        self.offsets = [(i, i + 1) for i in range(len(text))]
        return self


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        prepare(self.db)
        self.rows = [
            dict(url="a", title="Модель", date="2022-01-01", text="Модель для классификации"),
            dict(url="b", title="Поиск", date="", text="Модель ищет ответ"),
        ]
        insert_unique(self.db, self.rows)

    def test_build_preserves_existing_and_deduplicates(self):
        extra = dict(
            url="c",
            title="CSS",
            text="Новый текст",
            date=None,
            source="doka",
            tags=["css"],
            category="Интерфейсы",
        )
        repeated = dict(extra, url="copy", text=self.rows[0]["text"].upper())
        with patch("techrag.ingest.library.markdown", return_value=[repeated, extra]):
            build(self.db, [], target=3)
            build(self.db, [], target=3)
        catalog = load_catalog(self.db)
        self.assertEqual(set(catalog), {"a", "b", "c"})
        self.assertIsNone(catalog["c"]["date"])
        self.assertEqual(catalog["c"]["word_count"], 2)
        self.assertEqual(catalog["c"]["tags"], ["css"])
        insert_unique(
            self.db,
            [
                dict(
                    url="https://habr.com/ru/companies/avito/articles/42/",
                    title="Поиск",
                    text="Ещё одна статья",
                    date="2023-01-01",
                )
            ],
        )
        self.assertEqual(options(load_catalog(self.db))["company"], {"Авито": 1})

    def test_api_filters_and_disabled_generation(self):
        from fastapi.testclient import TestClient

        from techrag.web.api import create_app

        with patch("techrag.ingest.library.markdown", return_value=[]):
            build(self.db, [], target=2)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "articles.sqlite")
            copy = sqlite3.connect(path)
            try:
                self.db.backup(copy)
            finally:
                copy.close()
            with TestClient(create_app(path)) as client:
                self.assertFalse(client.get("/health").json()["generation"])
                self.assertEqual(client.get("/filters").json()["year"], {"2022": 1})
                result = client.get("/search", params=dict(q="модель", year=2022)).json()
                self.assertEqual([row["url"] for row in result], ["a"])
                empty = client.get("/ask", params=dict(q="модель", source="doka")).json()
                self.assertEqual(empty["kind"], "empty")
                self.assertEqual(empty["sources"], [])

    def test_expanded_questions(self):
        path = Path(__file__).resolve().parents[1] / "benchmarks" / "questions.json"
        pairs = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len({p["url"] for p in pairs}), 125)
        self.assertEqual(len({p[k] for p in pairs for k in ("terms", "paraphrase")}), 250)

    def test_index_refresh(self):
        build_index(self.db, persist=True)
        build_index(self.db)
        self.assertEqual(len(search(self.db, "модель")), 2)
        self.db.execute("UPDATE articles SET text='другой фрагмент' WHERE url='b'")
        build_index(self.db)
        self.assertEqual(search(self.db, "другой")[0]["url"], "b")

    def test_bounds_and_coverage(self):
        text = "длинное" * 220 + " предложение. " + "очень много данных. " * 111
        with patch("techrag.search.chunking.model_title", return_value="Тест"):
            parts = list(passages(text, "Тест", model=CharTokenizer()))
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len("passage: Тест. " + p) + 2 <= 440 for p in parts))
        self.assertTrue(parts[-1].endswith("данных."))
        self.assertEqual(list(passages("", "", model=CharTokenizer())), [])

    def test_scope_before_topk(self):
        build_index(self.db)
        r = Retriever(self.db, cache=None)
        from unittest.mock import Mock

        r.encoder = Mock()
        r.encoder.encode.return_value = np.array([[1.0, 0.0]])
        r.vectors = np.eye(2)
        r.positions = {("a", 1): 0, ("b", 1): 1}
        r.reranker = Mock()
        r.reranker.score.return_value = [1.0]
        for mode in ["bm25", "dense", "hybrid", "rerank"]:
            self.assertEqual(r.find("модель", 1, mode, allowed={"b"})[0]["url"], "b")
            self.assertEqual(r.find("модель", 1, mode, allowed=set()), [])

    def test_filters_missing_dates(self):
        entry = dict(source="habr", category="ML", date="2022-04-04", company="Авито", tags=["Python"])
        items = {"a": entry, "b": dict(entry, date=None, source="doka", company=None)}
        self.assertEqual(options(items)["year"], {"2022": 1})
        self.assertEqual(allowed_urls(items, year=2022, tag="python", company="Авито"), {"a"})
        self.assertEqual(allowed_urls(items, source="doka", category="ML"), {"b"})
        self.assertEqual(allowed_urls(items, source="doka", year=2022), set())

    def test_full_context(self):
        def respond(request):
            payload = json.loads(request.content)
            msg = json.loads(payload["messages"][-1]["content"])
            self.assertTrue(msg["sources"][0]["text"].endswith("END"))
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "Ответ [1]"}, "finish_reason": "stop"}]}
            )

        with httpx.Client(base_url="http://test", transport=httpx.MockTransport(respond)) as c:
            generate(c, "Вопрос", [dict(title="Тема", body="а" * 2000 + "END")])
