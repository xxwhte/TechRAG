import json
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import httpx

from techrag.ingest.full import SITES, crawl, inventory, inventory_url, pack
from techrag.ingest.reference import read_archives
from techrag.launch import ready
from techrag.manuals import MANUALS


def directory(*paths):
    head = b"# Sphinx inventory version 2\n# Project: library\n# Version: 2.0\n# zlib\n"
    lines = [f"item std:doc -1 {path} Title" for path in paths]
    lines.append("a.b py:function 1 extra.html#$ -")
    return head + zlib.compress("\n".join(lines).encode())


class FullManualsTests(unittest.TestCase):
    def test_release_coverage_and_ranks(self):
        root = Path(__file__).resolve().parents[1]
        report = json.loads((root / "docs/reports/reference-full.json").read_text(encoding="utf-8"))
        coverage = report["coverage"]
        self.assertEqual(set(coverage), set(MANUALS))
        self.assertEqual(report["sections"], sum(v["sections"] for v in coverage.values()))
        self.assertGreaterEqual(report["fragments"], report["sections"])
        for source, row in coverage.items():
            with self.subTest(source=source):
                if source in SITES:
                    self.assertEqual(row["missing"], [])
                    self.assertEqual(row["listed"], row["html"])
                self.assertEqual(
                    row["html"],
                    row["pages"] + row.get("service", 0) + row.get("redirects", 0) + row["navigation"],
                )
                self.assertTrue(0 < row["indexed"] <= row["pages"])
        for name, methods in report.items():
            if not name.startswith("reference"):
                continue
            cases = json.loads((root / "benchmarks" / f"{name}.json").read_text(encoding="utf-8"))
            for result in methods.values():
                ranks = result["ranks"]
                self.assertEqual(len(ranks), len(cases))
                self.assertTrue(all(r is None or 1 <= r <= 5 for r in ranks))
                self.assertEqual(result["hits_at_1"], ranks.count(1))
                self.assertEqual(result["hits_at_5"], sum(bool(r) for r in ranks))

    def test_inventory_handles_redirects_and_subprojects(self):
        paths, version = inventory(
            directory("python/api.html", "python/api.html", "cpp/index.html"), "pyarrow"
        )
        self.assertEqual(paths, ["api.html"])
        self.assertEqual(version, "2.0")
        self.assertEqual(inventory_url("pyarrow"), "https://arrow.apache.org/docs/objects.inv")
        paths, _ = inventory(
            directory(
                "generated/generated/plotly.graph_objs.Figure.show.html",
                "generated/plotly.graph_objs.Figure.html",
            ),
            "plotly",
        )
        self.assertEqual(paths, ["generated/plotly.graph_objects.Figure.html"])
        self.assertEqual(
            inventory(directory("release_notes/release_0.26.0.html"), "skimage")[0],
            ["release_notes/release_0.26.html"],
        )

    def test_invalid_inventory(self):
        for path in (
            "../a.html",
            "/root.html",
            "https://example.org/a.html",
            "%2e%2e/b.html",
            "a%2fb.html",
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                inventory(directory(path), "torch")
        for blob in (b"<html>", directory("page.html")[:-3]):
            with self.assertRaises(ValueError):
                inventory(blob, "torch")

    def test_page_cache_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            calls = []

            def serve(request):
                calls.append(request.url.path)
                if request.url.path.endswith("objects.inv"):
                    return httpx.Response(200, content=directory("one.html"))
                if request.url.path.endswith("robots.txt"):
                    return httpx.Response(404)
                return httpx.Response(
                    200, text='<html><section id="one"><h1>Title</h1><p>Body</p></section></html>'
                )

            client = httpx.Client(transport=httpx.MockTransport(serve))
            with patch("techrag.ingest.full.httpx.Client", return_value=client):
                archive = pack("joblib", folder)
            self.assertEqual(len(calls), 3)
            report = {}
            [row] = list(read_archives({"joblib": archive}, report))
            self.assertEqual(row["title"], "Title")
            self.assertEqual(report["joblib"]["listed"], 1)
            self.assertEqual(report["joblib"]["missing"], [])
            before = archive.read_bytes()
            with patch("techrag.ingest.full.httpx.Client", side_effect=AssertionError):
                self.assertEqual(pack("joblib", folder), archive)
            with (
                patch("techrag.ingest.full.read_url", return_value=directory("two.html")),
                patch("techrag.ingest.full.crawl", return_value=[]),
            ):
                with self.assertRaises(ValueError):
                    pack("joblib", folder, refresh=True)
            self.assertEqual(archive.read_bytes(), before)
            self.assertFalse(list(folder.glob("*.partial")))

    def test_missing_page_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp, "partial.zip")
            with ZipFile(archive, "w") as z:
                z.writestr("objects.inv", directory("missing.html"))
            with self.assertRaisesRegex(ValueError, "--refresh"):
                list(read_archives({"torch": archive}, {}))

    def test_interrupted_cache_retry_fetches_only_damaged_page(self):
        requests = []

        def serve(request):
            if request.url.path.endswith("robots.txt"):
                return httpx.Response(404)
            requests.append(request.url.path)
            return httpx.Response(200, text=f"<html>{request.url.path}</html>")

        with (
            tempfile.TemporaryDirectory() as tmp,
            httpx.Client(transport=httpx.MockTransport(serve)) as client,
        ):
            pages = ["one.html", "two.html"]
            original = list(crawl("joblib", client, pages, Path(tmp)))
            self.assertEqual(len(requests), 2)
            next(Path(tmp).glob("*.gz")).write_bytes(b"partial")
            with self.assertLogs("techrag.ingest.full", level="WARNING"):
                self.assertEqual(list(crawl("joblib", client, pages, Path(tmp))), original)
            self.assertEqual(len(requests), 3)

    def test_mirror_failure_only_downloads_remaining_pages(self):
        def incomplete(*args):
            yield "one.html", b"<html>one</html>"
            raise OSError("incomplete")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("techrag.ingest.full.read_url", return_value=directory("one.html", "two.html")),
            patch("techrag.ingest.full.shutil.which", return_value="git"),
            patch("techrag.ingest.full.mirror_pages", side_effect=incomplete),
            patch("techrag.ingest.full.crawl", return_value=[("two.html", b"<html>two</html>")]) as fetch,
            self.assertLogs("techrag.ingest.full", level="WARNING"),
        ):
            archive = pack("torch", Path(tmp))
            self.assertEqual(fetch.call_args.args[2], ["two.html"])
            with ZipFile(archive) as z:
                self.assertEqual(set(z.namelist()), {"objects.inv", "one.html", "two.html"})

    def test_full_server_is_distinct_from_sample(self):
        with patch("techrag.launch.httpx.get") as get:
            get.return_value.json.return_value = {
                "service": "TechRAG",
                "manuals": {"torch": {"listed": 1}, "sklearn": {}},
            }
            self.assertTrue(ready("url", ml=True, full=True))
            self.assertFalse(ready("url", ml=True, full=False))

    def test_reuse_respects_explicit_flags_and_health_shape(self):
        with patch("techrag.launch.httpx.get") as get:
            info = {"service": "TechRAG", "generation": True, "vectors": True}
            get.return_value.json.return_value = info
            self.assertTrue(ready("url"))
            self.assertFalse(ready("url", no_llm=True))
            self.assertFalse(ready("url", lexical=True))
            for value in (None, {"torch": None}, []):
                info["manuals"] = value
                self.assertFalse(ready("url", ml=True))
