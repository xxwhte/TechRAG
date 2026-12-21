import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from scripts.preflight import inspect, private
from techrag.demo import prepare_demo
from techrag.web.api import create_app


class PreflightTests(unittest.TestCase):
    def test_scan(self):
        self.assertFalse(private("name <private" + "@example.org>"))
        self.assertTrue(private("name <000+user" + "@users.noreply.github.com>"))
        self.assertIn("email", inspect(Path("note.md"), b"user" + b"@example.org"))
        self.assertIn("token", inspect(Path("note.py"), b"ghp_" + b"z" * 32))


class ResultsTests(unittest.TestCase):
    def test_results_are_opt_in(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            TestClient(create_app(prepare_demo(Path(tmp)), demo=True)) as c,
        ):
            params = {"q": "fetch", "mode": "bm25_ru", "generate_answer": False}
            self.assertNotIn("results", c.get("/ask", params=params).json())
            result = c.get("/ask", params={**params, "result_count": 1}).json()
            self.assertEqual(len(result["results"]), 1)
            self.assertIn("body", result["results"][0])
            self.assertNotIn("body", result["sources"][0])
            self.assertEqual(result["generation_status"], "disabled")
            self.assertEqual(c.get("/ask", params={**params, "result_count": 21}).status_code, 422)
            self.assertEqual(c.get("/search", params={**params, "candidates": 10}).status_code, 422)
            self.assertEqual(c.get("/examples").json(), [])

    def test_candidate_limits_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(prepare_demo(Path(tmp)), demo=True)
            with TestClient(app) as c:
                engine = app.state.engine
                engine.encoder = engine.reranker = object()
                with patch.object(engine, "find", return_value=[]) as find:
                    params = {"q": "fetch", "mode": "rerank_ru", "candidates": 10}
                    self.assertEqual(c.get("/search", params={**params, "k": 11}).status_code, 422)
                    self.assertEqual(c.get("/ask", params={**params, "result_count": 11}).status_code, 422)
                    find.assert_not_called()
                    result = c.get("/ask", params={**params, "result_count": 3}).json()
                    self.assertEqual(result["results"], [])
                    self.assertEqual(find.call_args.kwargs["pool_size"], 10)
                    self.assertEqual(find.call_args.args[1], 10)
