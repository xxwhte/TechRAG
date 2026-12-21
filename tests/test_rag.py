import sqlite3
import unittest
from unittest.mock import Mock

import httpx
import numpy as np

from techrag.generation import generate
from techrag.search.retrieval import Retriever, signature
from techrag.storage import build_index, prepare
from techrag.web.api import context_for


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        prepare(db)
        db.executemany(
            "INSERT INTO articles VALUES (?, ?, '2023-01-01', ?)",
            [("a", "Регрессия", "Модель регрессии"), ("b", "Классификация", "Обучение классификатора")],
        )
        build_index(db)
        self.r = Retriever(db, cache=None)
        self.r.encoder = Mock()
        self.r.encoder.encode.return_value = np.array([[0.0, 1.0]])
        self.r.vectors = np.eye(2)
        self.r.positions = {("a", 1): 0, ("b", 1): 1}

    def test_modes(self):
        self.assertEqual(self.r.find("регрессия", mode="bm25")[0]["url"], "a")
        self.assertEqual(self.r.find("регрессия", mode="dense")[0]["url"], "b")
        self.assertEqual(self.r.find("регрессия", mode="hybrid")[0]["url"], "a")
        self.assertEqual(self.r.find("?!"), [])

    def test_cache_identity(self):
        old = signature(self.r.rows)
        self.r.rows[0]["body"] += " изменено"
        self.assertNotEqual(old, signature(self.r.rows))

    def test_rerank_rescores_before_cutoff(self):
        self.r.reranker = Mock()
        self.r.reranker.score.return_value = [-0.5, 1.5]
        (top,) = self.r.find("регрессия", k=1, mode="rerank")
        self.assertEqual((top["url"], top["score"], top["hybrid_rank"]), ("b", 1.5, 2))
        self.assertNotIn("body", top)
        self.assertIn("body", self.r.find("регрессия", 1, "rerank", body=True)[0])
        self.assertNotIn("score", self.r.rows[0])

    def test_tied_rerank_scores_keep_hybrid_order(self):
        self.r.reranker = Mock()
        self.r.reranker.score.return_value = [1.0, 1.0]
        hits = self.r.find("регрессия", mode="rerank")
        self.assertEqual([h["hybrid_rank"] for h in hits], [1, 2])

    def test_diversity(self):
        rows = self.r.rows
        self.assertEqual(context_for([rows[0], rows[0], rows[1]]), rows)


class CitationsTest(unittest.TestCase):
    def reply(self, answer):
        def respond(request):
            choice = {"message": {"content": answer}, "finish_reason": "stop"}
            return httpx.Response(200, json={"choices": [choice]})

        with httpx.Client(base_url="http://test", transport=httpx.MockTransport(respond)) as c:
            return generate(c, "Вопрос", [{"title": "Источник", "body": "Текст"}])

    def test_valid(self):
        self.assertEqual(self.reply("Текст [1]."), "Текст [1].")

    def test_bad_reference(self):
        self.assertIsNone(self.reply("Текст [2]."))
        self.assertIsNone(self.reply("Без источника."))

    def test_no_answer(self):
        self.assertEqual(self.reply("НЕТ_ДАННЫХ"), "")
