import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from scripts.release import ROOT, VERSION, files
from techrag import __version__
from techrag.demo import prepare_demo
from techrag.web.api import create_app


class DistributionTests(unittest.TestCase):
    def test_release_versions(self):
        self.assertEqual(__version__, VERSION)
        lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
        self.assertEqual([p["version"] for p in lock["package"] if p["name"] == "techrag"], [VERSION])
        self.assertIn(f"РУКОВОДСТВО / {VERSION}<", (ROOT / "docs/guide.html").read_text(encoding="utf-8"))
        cli = subprocess.check_output([sys.executable, "-m", "techrag", "--version"], cwd=ROOT, text=True)
        self.assertEqual(cli.strip().split()[-1].removeprefix("v"), VERSION)

    def test_release_contents(self):
        paths = {p.as_posix() for p in files()}
        self.assertTrue({"Start.cmd", "techrag/search/ranker.json", "docs/quality.html"} <= paths)
        self.assertFalse(any(p.startswith(("notebooks/", "data/", ".venv/", ".tools/")) for p in paths))

    def test_quick_start(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            TestClient(create_app(prepare_demo(Path(tmp)), demo=True)) as app,
        ):
            info = app.get("/health").raise_for_status().json()
            self.assertEqual(info["version"], VERSION)
            self.assertTrue(info["demo"])
            self.assertFalse(info["generation"])
            self.assertEqual(app.get("/quality").status_code, 200)
            params = {"q": "Как отменить запрос fetch?", "mode": "bm25_ru"}
            first = app.get("/search", params=params).raise_for_status().json()[0]
            answer = app.get("/ask", params=params).raise_for_status().json()
            self.assertTrue(first["url"].endswith("/fetch-abort"))
            self.assertEqual(first["url"], answer["sources"][0]["url"])
            self.assertIn("AbortController", answer["answer"])
