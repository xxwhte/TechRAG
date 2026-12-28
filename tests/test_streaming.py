import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient

from techrag.demo import prepare_demo
from techrag.web.api import create_app

PARAMS = {"mode": "bm25_ru", "q": "fetch", "result_count": 5, "stream": True}


class StreamingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.app = create_app(prepare_demo(Path(folder.name)), demo=True, review=False)
        self.client = self.enterContext(TestClient(self.app))

    def test_without_model_or_hits_only_final(self):
        response = self.client.get("/ask", params=PARAMS)
        self.assertIn("application/x-ndjson", response.headers["content-type"])
        self.assertEqual(response.json()["final"]["kind"], "quotes")
        self.app.state.model = object()
        response = self.client.get("/ask", params={**PARAMS, "q": "?"})
        self.assertEqual(response.json()["final"]["generation_status"], "no_context")

    def test_slow_generation_keeps_preview_sources_on_timeout(self):
        model = self.app.state.model = Mock()
        model.post.side_effect = httpx.ReadTimeout("slow model")
        with self.assertLogs("uvicorn.error", level="WARNING"):
            response = self.client.get("/ask", params=PARAMS)
        preview, done = [json.loads(line) for line in response.iter_lines()]
        self.assertEqual(model.post.call_args.kwargs["timeout"], 120)
        self.assertEqual(done["final"]["generation_status"], "error")
        self.assertTrue(preview["preview"]["sources"])
        self.assertEqual(done["final"]["sources"], preview["preview"]["sources"])

    def test_malformed_model_response_returns_quotes_and_releases_lock(self):
        model = self.app.state.model = Mock()
        for reply in [None, {"choices": [None]}, {"choices": [{"message": None}]}]:
            model.post.return_value.raise_for_status.return_value.json.return_value = reply
            with self.assertLogs("uvicorn.error", level="WARNING"):
                response = self.client.get("/ask", params=PARAMS)
            preview, done = [json.loads(line) for line in response.iter_lines()]
            self.assertEqual(done["final"]["generation_status"], "error")
            self.assertEqual(done["final"]["answer"], preview["preview"]["answer"])
            self.assertTrue(done["final"]["sources"])

    def test_single_lookup_preview_and_final(self):
        self.app.state.model = object()
        engine = self.app.state.engine
        with (
            patch.object(engine, "find", wraps=engine.find) as lookup,
            patch("techrag.web.api.generate_with_evidence", return_value="Ответ [1]"),
        ):
            response = self.client.get("/ask", params=PARAMS)
        preview, done = [json.loads(line) for line in response.iter_lines()]
        self.assertEqual(lookup.call_count, 1)
        self.assertEqual(preview["preview"]["kind"], "quotes")
        self.assertEqual(done["final"]["kind"], "qwen")
        self.assertEqual(preview["preview"]["results"], done["final"]["results"])
        self.assertIn("context", done["final"]["sources"][0])

    def test_while_generation_busy_next_request_returns_quotes(self):
        self.app.state.model = object()
        started, release = threading.Event(), threading.Event()

        def waiting(*args):
            started.set()
            release.wait(5)
            return "Ответ [1]"

        with (
            patch("techrag.web.api.generate_with_evidence", side_effect=waiting),
            ThreadPoolExecutor(1) as pool,
        ):
            active = pool.submit(self.client.get, "/ask", params=PARAMS)
            try:
                self.assertTrue(started.wait(3))
                second = self.client.get("/ask", params={**PARAMS, "stream": False}).json()
                self.assertEqual((second["kind"], second["generation_status"]), ("quotes", "busy"))
            finally:
                release.set()
            self.assertIn('"final"', active.result().text)
        with patch("techrag.web.api.generate_with_evidence", return_value="Ответ [1]"):
            self.assertEqual(self.client.get("/ask", params={"q": "fetch"}).json()["kind"], "qwen")

    @unittest.skipUnless(os.name == "nt", "Windows job object")
    def test_job_closes_only_its_child(self):
        from techrag.windows_job import bind_child

        with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"]) as child:
            try:
                close = bind_child(child)
                self.assertIsNone(child.poll())
                close()
                child.wait(timeout=3)
            finally:
                if child.poll() is None:
                    child.kill()
