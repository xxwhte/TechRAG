import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from techrag.storage import insert_unique, prepare_catalog
from techrag.web.api import create_app


class DefinitionTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(folder, "articles.sqlite")
        with closing(sqlite3.connect(path)) as db:
            prepare_catalog(db)
            rows = [
                ("python", "Кортеж — список, который невозможно изменить."),
                ("python", "Пример print(a) Списки (lists) – это упорядоченные коллекции объектов."),
                ("html", "Список состоит из пунктов, обозначенных тегами li."),
                ("html", "Когда порядок не важен, добавьте маркированный список."),
                ("python", "Словарь — это набор слов и транскрипций для распознавания речи."),
                ("python", "Словарь — это коллекция пар ключей и значений."),
            ]
            insert_unique(
                db,
                [
                    dict(
                        title="Материал",
                        url=f"https://habr.com/{i}",
                        tags=[tag],
                        text=text,
                        date="2025-01-01",
                    )
                    for i, (tag, text) in enumerate(rows)
                ],
            )
        self.app = create_app(path, review=False)
        self.client = self.enterContext(TestClient(self.app))

    def ask(self, q, **params):
        response = self.client.get("/ask", params={"q": q, **params})
        response.raise_for_status()
        return response.json()

    def test_definitions_have_original_sources_and_scoped_followups(self):
        for q in ["Что такое список?", "Что такое списки?", "Что такое LIST?"]:
            data = self.ask(q, generate_answer=False, result_count=5)
            self.assertEqual(data["generation_status"], "disabled")
            choices = data["clarifications"]
            self.assertEqual([x["label"] for x in choices], ["Python", "HTML"])
            self.assertNotIn("Кортеж", data["answer"])
            self.assertNotIn("маркированный", data["answer"])
            for hit, choice in zip(data["sources"], choices, strict=True):
                self.assertIn(hit["quote"], hit["context"])
                self.assertIn(hit["quote"], data["answer"])
                scoped = self.ask(choice["query"])
                self.assertNotIn("clarifications", scoped)
                self.assertEqual([s["url"] for s in scoped["sources"]], [hit["url"]])

    def test_respect_filters_and_subject(self):
        self.assertEqual(self.ask("Что такое список в Python?", tag="html")["sources"], [])
        html = self.ask("Что такое список?", tag="html")
        self.assertNotIn("clarifications", html)
        self.assertEqual(html["sources"][0]["topic"], "HTML")
        self.assertIn("ключей", self.ask("Что такое словарь в Python?")["answer"])
        with patch.object(self.app.state.engine, "find", return_value=[]) as normal:
            self.ask("Как отсортировать список?")
            normal.assert_called_once()
            self.ask("Что такое генератор в Python?")
            self.assertEqual(normal.call_count, 2)

    def test_generation_waits_for_disambiguation(self):
        self.app.state.model = object()
        with patch("techrag.web.api.generate_with_evidence", return_value="Ответ [1]") as generate:
            result = self.ask("Что такое список?", stream=True)["final"]
            self.assertEqual(result["generation_status"], "needs_context")
            generate.assert_not_called()
            response = self.client.get("/ask", params={"q": "Что такое список в Питоне?", "stream": True})
            preview, final = map(json.loads, response.text.splitlines())
            self.assertIn("упорядоченные", preview["preview"]["answer"])
            self.assertEqual(final["final"]["kind"], "qwen")
            generate.assert_called_once()
            (source,) = generate.call_args.args[2]
            self.assertEqual(source["topic"], "Python")
            self.assertNotIn("print", source["context"])
