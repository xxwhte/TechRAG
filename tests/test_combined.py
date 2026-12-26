import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from techrag.ingest.reference import PYTHON, rebuild
from techrag.launch import ready
from techrag.manuals import installed_manuals
from techrag.web.api import create_app
from tests.test_reference import articles


class CombinedTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / "articles.sqlite"
        self.manual = root / "reference" / "full.sqlite"
        rebuild(
            self.path,
            [
                dict(
                    url="https://habr.com/1",
                    title="Таблицы pandas",
                    date="2025-01-01",
                    text="Для удаления дубликатов в pandas используйте df.drop_duplicates().",
                    tags=["python"],
                ),
                dict(
                    url="https://learn.javascript.ru/fetch-abort",
                    title="Отмена запроса fetch",
                    date="",
                    text="Чтобы отменить запрос fetch, примените AbortController.",
                    source="javascript",
                ),
            ],
        )
        entries = list(articles())
        entries.append(
            dict(
                entries[0],
                title="imaplib.IMAP4.fetch",
                text="Fetch the message.",
                url=PYTHON + "library/imaplib.html#imaplib.IMAP4.fetch",
            )
        )
        rebuild(self.manual, entries)
        self.model = self.enterContext(patch("techrag.web.api.local_model", return_value=nullcontext(None)))
        self.app = create_app(self.path, manual_path=self.manual, review=False)
        self.client = self.enterContext(TestClient(self.app))

    def get(self, route, **params):
        response = self.client.get(route, params=params)
        response.raise_for_status()
        return response.json()

    def test_scopes_and_filters(self):
        health = self.get("/health")
        self.assertEqual((health["articles"], health["sections"]), (2, 5))
        self.assertEqual(health["scopes"], ["articles", "docs"])
        self.assertEqual(self.get("/filters", scope="docs")["source"], {"python": 4, "pandas": 1})
        self.assertEqual(self.get("/filters", scope="articles")["source"], {"habr": 1, "javascript": 1})
        self.assertEqual(len(self.get("/filters")["source"]), 4)
        self.assertEqual(self.client.get("/search", params={"q": "fetch", "scope": "bad"}).status_code, 422)
        for scope, source in [("articles", "pandas"), ("docs", "habr")]:
            self.assertEqual(self.get("/search", q="df.drop_duplicates()", scope=scope, source=source), [])
        for scope in ("articles", "docs"):
            rows = self.get("/search", q="df.drop_duplicates()", scope=scope)
            self.assertEqual({h["collection"] for h in rows}, {scope})
            self.assertTrue(all("body" not in h for h in rows))
        rows = self.get("/search", q="df.drop_duplicates()", full=True)
        self.assertEqual([r["collection"] for r in rows], ["docs", "articles"])
        self.assertEqual(len(self.get("/search", q="df.drop_duplicates()", k=1)), 1)
        self.assertTrue(all("body" in h for h in rows))
        self.assertEqual(self.get("/search", q="np.unknown_function()"), [])
        self.model.assert_called_once()

    def test_ambiguous_api_does_not_override_article(self):
        q = "Как отменить запрос fetch?"
        answer = self.get("/ask", q=q, result_count=5)
        self.assertEqual(answer["collection"], "articles")
        self.assertIn("AbortController", answer["answer"])
        self.assertTrue(all(h["collection"] == "articles" for h in answer["results"]))
        self.assertEqual(self.get("/ask", q=q, scope="docs")["collection"], "docs")

    def test_stream_uses_one_shared_model_and_preserves_citations(self):
        self.app.state.model = object()
        with patch("techrag.web.api.generate_with_evidence", return_value="Ответ [1] [2]") as generate:
            r = self.client.get(
                "/ask", params={"q": "df.drop_duplicates()", "stream": True, "result_count": 5}
            )
            preview, final = map(json.loads, r.iter_lines())
            self.assertEqual(preview["preview"]["collection"], "docs")
            self.assertEqual(final["final"]["kind"], "qwen")
            self.assertEqual([s["collection"] for s in final["final"]["sources"]], ["docs", "articles"])
            self.assertEqual(preview["preview"]["results"], final["final"]["results"])
            generate.assert_called_once()
            self.assertIs(generate.call_args.args[0], self.app.state.model)
        self.model.assert_called_once()

    def test_library_discovery_and_restart(self):
        folder = self.path.parent
        self.assertEqual(installed_manuals(folder), self.manual)
        other = folder / "other"
        self.assertIsNone(installed_manuals(other))
        (other / "reference").mkdir(parents=True)
        for name in ("manuals", "ml", "full"):
            path = other / "reference" / (name + ".sqlite")
            path.touch()
            self.assertEqual(installed_manuals(other), path)
        with patch("techrag.launch.httpx.get") as get:
            get.return_value.json.return_value = self.get("/health")
            self.assertTrue(ready("url", library="full", reference=False))
            self.assertFalse(ready("url", library="ml"))

    def test_local_docs_only_uses_api_index_and_separate_counts(self):
        with (
            patch("techrag.web.api.ManualVectors") as vectors,
            TestClient(create_app(self.manual, reference=True, passage_vectors=False)) as client,
        ):
            health = client.get("/health").json()
            self.assertEqual(health["scopes"], ["docs"])
            self.assertEqual((health["articles"], health["chunks"]), (0, 0))
            self.assertEqual(health["sections"], 5)
            self.assertGreaterEqual(health["doc_chunks"], 5)
            self.assertTrue(health["api_vectors"])
            self.assertFalse(health["vectors"])
            vectors.assert_called_once_with(self.manual, client.app.state.docs)
        with (
            patch("techrag.web.api.ManualVectors") as vectors,
            TestClient(create_app(self.manual, reference=True, lexical=True)) as client,
        ):
            self.assertFalse(client.get("/health").json()["api_vectors"])
            vectors.assert_not_called()

    def test_empty_api_index_keeps_text_search(self):
        with (
            patch("techrag.web.api.ManualVectors", side_effect=EOFError()),
            self.assertLogs("uvicorn.error", level="WARNING"),
            TestClient(create_app(self.path, manual_path=self.manual)) as client,
        ):
            self.assertFalse(client.get("/health").json()["api_vectors"])
            result = client.get("/ask", params={"q": "df.drop_duplicates()"}).json()
            self.assertIn("drop_duplicates", result["answer"])

    def test_broken_optional_library_keeps_article_search(self):
        bad = self.manual.with_name("broken.sqlite")
        bad.write_bytes(b"corrupt")
        with (
            self.assertLogs("uvicorn.error", level="ERROR"),
            TestClient(create_app(self.path, manual_path=bad)) as c,
        ):
            health = c.get("/health").json()
            self.assertEqual(health["scopes"], ["articles"])
            self.assertTrue(health["warning"])
            self.assertEqual(c.get("/ask", params={"q": "fetch"}).json()["kind"], "quotes")
            self.assertEqual(c.get("/filters", params={"scope": "docs"}).status_code, 422)
