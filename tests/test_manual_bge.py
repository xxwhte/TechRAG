import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient

from techrag.ingest.reference import rebuild
from techrag.search.bge import DIM, index_id
from techrag.search.manual_bge import WIDTH, ManualBGE, answer_context, cache_file
from techrag.web.api import create_app
from tests.test_reference import articles


class DeepDocsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.manual = self.root / "manuals.sqlite"
        rebuild(self.manual, list(articles()))
        self.client = self.enterContext(
            TestClient(create_app(self.manual, reference=True, passage_vectors=False))
        )
        self.state = self.client.app.state
        self.engine = ManualBGE(cache_file(self.manual), self.state.docs)

    def install(self):
        engine = self.engine
        rows = np.eye(len(engine.urls), DIM, dtype=np.float32)
        np.savez(engine.path, key=index_id(engine.digest, WIDTH), vectors=rows)
        engine.encoder = Mock()
        engine.encoder.encode.return_value = rows[:1]
        engine.cross = Mock()
        engine.cross.score.side_effect = lambda query, hits, **kw: np.arange(len(hits))
        self.state.manual_bge = engine

    def test_optional_and_lazy(self):
        self.assertFalse(self.client.get("/health").json()["docs_bge"])
        params = dict(q="Как найти длину?", scope="docs", deep_docs=True)
        self.assertEqual(self.client.get("/search", params=params).status_code, 503)
        self.install()
        self.assertTrue(self.client.get("/health").json()["docs_bge"])
        self.assertTrue(self.client.get("/search", params=dict(params, deep_docs=False)).is_success)
        self.assertIsNone(self.engine.matrix)
        self.assertTrue(self.client.get("/search", params=dict(params, q="list.sort()")).is_success)
        self.engine.encoder.encode.assert_not_called()
        self.assertTrue(self.client.get("/search", params=params).is_success)
        self.engine.encoder.encode.assert_called_once()

    def test_filter_applied_before_ranking(self):
        self.install()
        params = dict(q="Как найти подходящие элементы?", scope="docs", deep_docs=True, source="pandas")
        results = self.client.get("/search", params=params).json()
        self.assertEqual([r["source"] for r in results], ["pandas"])
        self.assertEqual(results[0]["mode"], "docs_bge")
        self.assertNotIn("body", results[0])
        self.assertEqual(len(self.engine.cross.score.call_args.args[1]), 1)
        self.assertEqual(
            self.client.get("/search", params=dict(params, q="Как удалить строки в Python?")).json(), []
        )

    def test_translation_is_only_used_for_deep_queries_and_preserves_filters(self):
        self.install()
        self.state.model = object()
        params = dict(q="Как найти подходящие элементы?", scope="docs", source="pandas", expand=True)
        english = "Select values in a Python list"
        with (
            patch("techrag.web.api.suggestions", return_value=[]),
            patch("techrag.web.api.translate", return_value=english) as translate,
        ):
            self.client.get("/search", params=params).raise_for_status()
            translate.assert_not_called()
            response = self.client.get("/search", params=dict(params, deep_docs=True))
            response.raise_for_status()
            translate.assert_called_once()
            self.assertEqual(translate.call_args.args, (self.state.model, params["q"]))
            self.assertTrue(0 < translate.call_args.kwargs["timeout"] <= 20)
            self.assertEqual([row["source"] for row in response.json()], ["pandas"])
            self.assertEqual(response.json()[0]["translated_query"], english)
            self.assertEqual(self.engine.encoder.encode.call_count, 2)
            self.assertEqual(self.engine.cross.score.call_count, 2)
            self.assertEqual(self.engine.cross.score.call_args.args[0], english)
            translate.reset_mock()
            self.client.get(
                "/search", params=dict(params, q="list.sort()", deep_docs=True)
            ).raise_for_status()
            translate.assert_not_called()

    def test_catboost_is_opt_in_for_each_request(self):
        self.install()
        self.state.model = object()
        params = dict(
            q="Как найти подходящие элементы?",
            scope="docs",
            source="pandas",
            expand=True,
            deep_docs=True,
            generate_answer=False,
            result_count=5,
        )
        with (
            patch("techrag.web.api.suggestions", return_value=["pandas.DataFrame.drop_duplicates"]),
            patch("techrag.web.api.translate", return_value="Find rows"),
        ):
            for path in ("/search", "/ask"):
                for extra in ({}, {"catboost": True}, {}, {"catboost": True, "expand": False}):
                    response = self.client.get(path, params=params | extra)
                    response.raise_for_status()
                    data = response.json()
                    hits = data if path == "/search" else data["results"]
                    if extra.get("expand") is False:
                        self.assertFalse(any("ranker" in h for h in hits))
                    else:
                        self.assertEqual(hits[0].get("ranker"), "catboost" if extra else None)

    def test_bad_translation_falls_back_to_original_query(self):
        self.install()
        self.state.model = object()
        params = dict(q="Как найти длину?", scope="docs", deep_docs=True, expand=True)
        with (
            patch("techrag.web.api.suggestions", return_value=[]),
            patch("techrag.web.api.translate", side_effect=ValueError("Invalid output")),
            self.assertLogs("uvicorn.error", level="WARNING"),
        ):
            response = self.client.get("/search", params=params)
        response.raise_for_status()
        self.assertTrue(response.json())
        self.assertNotIn("translated_query", response.json()[0])
        self.engine.encoder.encode.assert_called_once()
        self.assertEqual(self.engine.encoder.encode.call_args.args[0], [params["q"]])

    def test_stale_index_is_ignored(self):
        for model in ("bge", "bge-rerank"):
            for ext in ("json", "onnx"):
                (self.root / (model + "." + ext)).touch()
        np.savez(self.engine.path, key="stale", vectors=[])
        with (
            patch("techrag.search.manual_bge.ROOT", self.root),
            self.assertLogs("uvicorn.error", level="ERROR"),
            TestClient(create_app(self.manual, reference=True, passage_vectors=False)) as client,
        ):
            health = client.get("/health").json()
            self.assertFalse(health["docs_bge"])
            self.assertTrue(health["warning"])
            self.assertTrue(client.get("/search", params={"q": "list.sort()"}).json())

    def test_error_does_not_break_normal_search(self):
        self.install()
        self.engine.cross.score.side_effect = RuntimeError("model unavailable")
        with self.assertLogs("uvicorn.error", level="ERROR"):
            response = self.client.get("/ask", params=dict(q="Как найти длину?", deep_docs=True))
        self.assertEqual(response.status_code, 503)
        self.assertTrue(self.client.get("/ask", params=dict(q="list.sort()")).is_success)

    def test_context_retains_lead_and_scores_only_first_five(self):
        hits = [dict(url=i, rerank_score=score) for i, score in enumerate([2, 0, 1, 3, 4, 5])]
        self.assertEqual([h["url"] for h in answer_context(hits)], [0, 4, 3])
        hits[0]["match"] = "terms"
        self.assertEqual([h["url"] for h in answer_context(hits[:3])], [0])
        self.assertEqual([h["url"] for h in answer_context(hits)], [0, 4, 3])

    def test_deep_search_does_not_bypass_low_confidence(self):
        self.install()
        result = self.client.get(
            "/ask", params=dict(q="Какая погода в Москве завтра?", deep_docs=True, result_count=5)
        ).json()
        self.assertEqual(result["confidence"], "low")
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["results"], [])
