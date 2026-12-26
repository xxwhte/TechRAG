import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient

from techrag.ingest.reference import PANDAS, PYTHON, parse_page, prepare_reference, read_archives, rebuild
from techrag.launch import ready
from techrag.search.reference import reference_quotes
from techrag.web.api import create_app

PY_PAGE = """<nav>Navigation</nav>
<dl class="py class"><dt id="list">list<a class="headerlink">¶</a></dt>
<dd><p>Mutable sequence.</p><script>noise</script>
<dl class="py method"><dt id="list.sort">list.sort()</dt>
<dd><p>Sort the list in place.</p></dd></dl></dd></dl>
<dl class="py function"><dt id="len">len(s)</dt><dd><p>Return the length.</p></dd></dl>"""
PD_PAGE = """<dl class="py method">
<dt id="pandas.DataFrame.drop_duplicates">DataFrame.drop_duplicates()
<a class="viewcode-link">source</a></dt>
<dd><p>Return DataFrame with duplicate rows removed.</p>
<dl class="field-list"><dt>keep</dt><dd>Which rows to keep.</dd></dl></dd></dl>"""
METHOD = "DataFrame.drop_duplicates"
URL = PANDAS + "pandas." + METHOD + ".html"


def articles():
    yield from parse_page(PY_PAGE, "python", "stdtypes", PYTHON + "stdtypes.html")
    yield from parse_page(PD_PAGE, "pandas", METHOD, URL)


class ReferenceTests(unittest.TestCase):
    def test_type_definition_precedes_constructor_and_respects_source(self):
        entries = list(articles())
        url = PYTHON + "library/stdtypes.html#lists"
        entries.append(dict(entries[0], title="Lists", url=url, text="Lists are mutable sequences."))
        rebuild(self.path, entries)
        with TestClient(create_app(self.path, reference=True, lexical=True)) as c:
            q = "Что такое список?"
            response = c.get("/ask", params={"q": q}).json()
            self.assertIn("mutable sequences", response["answer"])
            self.assertEqual(response["sources"][0]["url"], url)
            self.assertEqual(c.get("/search", params={"q": q, "source": "pandas"}).json(), [])
            self.assertEqual(
                c.get("/ask", params={"q": "Что такое список в HTML?"}).json()["kind"], "empty"
            )
            self.assertEqual(c.get("/search", params={"q": "list()"}).json()[0]["title"], "list")

    def test_running_server_must_match_requested_mode(self):
        with patch("techrag.launch.httpx.get") as get:
            get.return_value.json.return_value = {"service": "TechRAG", "demo": True, "reference": False}
            self.assertTrue(ready("url", demo=True, reference=False))
            self.assertFalse(ready("url", demo=False, reference=False))
            self.assertFalse(ready("url", demo=False, reference=True))

    def test_interrupted_download_leaves_no_temporary_archives(self):
        cached = self.path.parent / "python-full.zip"
        cached.write_bytes(b"previous")
        self.path.write_bytes(b"database")

        def interrupted(client, source, dest):
            dest.write_bytes(b"partial")
            if source == "pandas":
                raise OSError("offline")

        with patch("techrag.ingest.reference.fetch", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "offline"):
                prepare_reference(self.path, refresh=True)
        self.assertEqual(self.path.read_bytes(), b"database")
        self.assertEqual(cached.read_bytes(), b"previous")
        self.assertEqual(set(self.path.parent.iterdir()), {cached, self.path})

    def test_archive_coverage_and_section_boundaries(self):
        archive = self.path.with_suffix(".zip")
        with ZipFile(archive, "w") as z:
            z.writestr(
                "python-3.11.18-docs-html/tutorial/classes.html",
                """
                <title>Classes — Python 3.11.18 documentation</title>
                <div role="main"><section id="classes"><h1>Classes</h1>
                <p>Class introduction.</p>
                <section id="inheritance"><h2>Inheritance</h2><p>Derived types.</p>
                <pre>class Derived(Base): pass</pre></section></section></div>""",
            )
            z.writestr("search.html", "Search")
            z.writestr("old.html", '<meta http-equiv="refresh" content="0;URL=other">')
            z.writestr("toc.html", '<section id="toc"><h1>Contents</h1></section>')
        report = {}
        parent, child = read_archives({"python": archive}, report)
        self.assertEqual(parent["text"], "Class introduction.")
        self.assertIn("Derived(Base)", child["text"])
        self.assertEqual(child["url"], "https://docs.python.org/3.11/tutorial/classes.html#inheritance")
        self.assertIn("guide", child["tags"])
        self.assertEqual(report["python"]["version"], "3.11.18")
        self.assertEqual(report["python"]["pages"], 1)
        self.assertEqual(report["python"]["html"], 4)
        self.assertEqual(report["python"]["redirects"], 1)
        self.assertEqual(len(report["python"]["navigation"]), 1)

    def test_archive_incomplete_or_unsafe(self):
        archive = self.path.with_suffix(".zip")
        with ZipFile(archive, "w") as z:
            z.writestr("../escaped.html", PY_PAGE)
        with self.assertRaises(ValueError):
            list(read_archives({"python": archive}, {}))
        with self.assertRaises(ValueError):
            rebuild(self.path, articles(), report={"python": {"pages": 1}})
        self.assertFalse(self.path.exists())

    def test_parameter_and_identifier_priority(self):
        entries = list(articles())
        entries.append(
            dict(
                entries[-1],
                title="pandas.read_csv",
                text="pandas.read_csv(filepath, sep=',')\nRead a file. sep str, default comma. Separator.",
                url=PANDAS + "pandas.read_csv.html#pandas.read_csv",
            )
        )
        entries.append(
            dict(
                entries[0],
                title="csv",
                text="History of the csv module.",
                url="https://docs.python.org/3.11/whatsnew/3.8.html#csv",
            )
        )
        rebuild(self.path, entries)
        with TestClient(create_app(self.path, reference=True, lexical=True)) as c:
            for q in ["Указать разделитель в pd.read_csv", "Как загрузить файл CSV в пандасе?"]:
                result = c.get("/ask", params={"q": q}).json()
                self.assertEqual(result["sources"][0]["title"], "pandas.read_csv")
                if "разделитель" in q:
                    self.assertIn("sep str", result["answer"])
            self.assertEqual(
                c.get("/search", params={"q": "df.drop_duplicates", "source": "python"}).json(), []
            )

    def test_saved_russian_benchmark(self):
        root = Path(__file__).resolve().parents[1]
        report = json.loads((root / "docs/reports/reference.json").read_text(encoding="utf-8"))
        questions = set()
        for split in ("reference", "reference_check"):
            cases = json.loads((root / f"benchmarks/{split}.json").read_text(encoding="utf-8"))
            unique = {case["q"] for case in cases}
            self.assertEqual(len(cases), len(unique))
            self.assertFalse(questions & unique)
            questions.update(unique)
            for result in report[split].values():
                ranks = [row["rank"] for row in result["details"]]
                self.assertEqual(len(ranks), len(cases))
                self.assertTrue(all(r is None or 1 <= r <= 5 for r in ranks))
                self.assertEqual(ranks.count(1), result["hits_at_1"])
                self.assertEqual(sum(bool(r) for r in ranks), result["hits_at_5"])
        for src in report["coverage"].values():
            self.assertEqual(src["indexed"], src["pages"])
            self.assertEqual(
                src["html"],
                src["service"] + src.get("redirects", 0) + src["pages"] + len(src["navigation"]),
            )

    def test_property_without_line_breaks(self):
        body = "property DataFrame.loc Select row(s) by label. See also another method."
        result = reference_quotes([dict(part=1, title="pandas.DataFrame.loc", body=body)])
        self.assertEqual(result["sources"][0]["quote"], "Select row(s) by label.")

    def test_sphinx_sections(self):
        parent, method, _, frame = articles()
        self.assertEqual(parent["text"], "list\nMutable sequence.")
        self.assertTrue(method["url"].endswith("#list.sort"))
        self.assertEqual(frame["url"], URL + "#pandas." + METHOD)
        self.assertEqual(frame["origin"], URL)
        self.assertIn("keep Which rows to keep.", frame["text"])
        self.assertNotIn("source", frame["text"])
        with self.assertRaises(ValueError):
            parse_page("<h1>Not found</h1>", "python", "json", "url")
        with self.assertRaises(ValueError):
            parse_page(PD_PAGE, "pandas", "read_csv", URL)

    def test_failed_refresh_preserves_offline_copy(self):
        def partial():
            yield from articles()
            raise ValueError("missing page")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "api.sqlite")
            rebuild(path, articles())
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "missing page"):
                rebuild(path, partial())
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(path.parent.iterdir()), [path])
            with (
                patch("techrag.ingest.reference.download") as fetch,
                patch("techrag.ingest.reference.TOKENIZER", Path(tmp, "absent")),
            ):
                self.assertEqual(prepare_reference(path), path)
                fetch.assert_not_called()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "api.sqlite")

    def test_offline_search_filters_and_quotes(self):
        missing = self.path.with_suffix(".missing")
        with (
            patch("techrag.search.chunking.TOKENIZER", missing),
            patch("techrag.storage.TOKENIZER", missing),
        ):
            rebuild(self.path, articles())
            with TestClient(create_app(self.path, reference=True)) as c:
                status = c.get("/health").json()
                self.assertTrue(status["reference"])
                self.assertFalse(status["vectors"] or status["demo"])
                self.assertEqual(c.get("/filters").json()["source"], {"pandas": 1, "python": 3})
                for query in ["df.drop_duplicates()", "Как убрать дубликаты в pandas?"]:
                    result = c.get("/ask", params={"q": query}).json()
                    self.assertIn("pandas.DataFrame.drop_duplicates", result["answer"])
                    (hit,) = result["sources"]
                    self.assertEqual(hit["language"], "en")
                    self.assertEqual(hit["quote"], "Return DataFrame with duplicate rows removed.")
                    self.assertIn(hit["quote"], hit["context"])
                    self.assertNotIn("body", hit)
                    self.assertEqual(c.get("/search", params={"q": query, "source": "python"}).json(), [])
                (item,) = c.get("/search", params={"q": "Как узнать длину списка?", "tag": "len"}).json()
                self.assertEqual(item["title"], "len")
                self.assertNotIn("body", item)
                self.assertEqual(c.get("/ask", params={"q": "unknown_fn"}).json()["kind"], "empty")

    def test_stream_preview_keeps_generation_context(self):
        rebuild(self.path, articles())
        with TestClient(create_app(self.path, reference=True, review=False)) as c:
            c.app.state.model = object()
            with patch("techrag.web.api.generate_with_evidence", return_value="Длина [1]") as generate:
                response = c.get("/ask", params={"q": "len", "stream": True})
                preview, final = map(json.loads, response.text.splitlines())
                self.assertIn("Return the length.", preview["preview"]["answer"])
                self.assertEqual(final["final"]["kind"], "qwen")
                generate.assert_called_once()
                self.assertIn("Return the length.", final["final"]["sources"][0]["context"])
