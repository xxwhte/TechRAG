import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import httpx
from fastapi.testclient import TestClient

from techrag.ingest.manuals import cache_name, fetch_pages
from techrag.ingest.reference import download, parse_page, rebuild
from techrag.manuals import BASE, CORE, MANUALS
from techrag.web.api import create_app


def examples():
    for source, name in (
        ("numpy", "numpy.mean"),
        ("numpy", "numpy.dtype"),
        ("sklearn", "sklearn.example.x"),
        ("pandas", "pandas.DataFrame.mean"),
        ("torch", "torch.utils.data.DataLoader"),
        ("sklearn", "sklearn.model_selection.train_test_split"),
        ("matplotlib", "matplotlib.pyplot.plot"),
        ("seaborn", "seaborn.heatmap"),
    ):
        page = f'<dl class="py function"><dt id="{name}">{name}()</dt><dd>Example for {name}.</dd></dl>'
        yield from parse_page(page, source, name, BASE[source] + name + ".html")


class LibraryTests(unittest.TestCase):
    def test_identifiers_questions_and_intersecting_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "ml.sqlite")
            rebuild(path, examples())
            with TestClient(create_app(path, reference=True, lexical=True)) as client:
                for query, source in (
                    ("np.mean()", "numpy"),
                    ("df.mean()", "pandas"),
                    ("sns.heatmap", "seaborn"),
                    ("plt.plot", "matplotlib"),
                    ("Как загружать данные батчами в PyTorch?", "torch"),
                    ("Как разделить выборку на обучение и тест?", "sklearn"),
                ):
                    with self.subTest(q=query):
                        hit = client.get("/ask", params={"q": query}).json()["sources"][0]
                        self.assertTrue(hit["url"].startswith(BASE[source]))
                        self.assertIn("Example for", hit["quote"])
                for query, expected in [
                    ("np.mean([1, 2], dtype=float)", "numpy.mean"),
                    ("train_test_split(X, y, test_size=0.2)", "sklearn.model_selection.train_test_split"),
                    ("train_test_split(df, test_size=0.2)", "sklearn.model_selection.train_test_split"),
                    ("Как вызвать np.mean(np.dtype(x))?", "numpy.mean"),
                    ("Какая функция нужна (np.mean)?", "numpy.mean"),
                ]:
                    hits = client.get("/search", params={"q": query}).json()
                    self.assertEqual([hit["title"] for hit in hits], [expected])
                for query in ("np.madeup()", "torch.nn.DoesNotExist()", "df.nonexistent"):
                    self.assertEqual(client.get("/ask", params={"q": query}).json()["kind"], "empty")
                for params in ({"source": "pandas"}, {"category": "Руководства"}, {"tag": "plot"}):
                    self.assertEqual(client.get("/search", params={"q": "np.mean()", **params}).json(), [])

    def test_selected_page_archive_and_origin(self):
        with tempfile.TemporaryDirectory() as tmp, patch("techrag.ingest.manuals.time.sleep"):
            archive = Path(tmp, "pages.zip")
            with httpx.Client(
                transport=httpx.MockTransport(lambda r: httpx.Response(200, text="ok"))
            ) as client:
                fetch_pages(client, "joblib", archive)
            with ZipFile(archive) as data:
                self.assertEqual(data.namelist(), [p + ".html" for p in MANUALS["joblib"].pages.split()])

            def redirect(request):
                if request.url.host == "example.org":
                    return httpx.Response(200, text="untrusted")
                return httpx.Response(302, headers={"location": "https://example.org/page"})

            with httpx.Client(transport=httpx.MockTransport(redirect), follow_redirects=True) as client:
                with self.assertRaises(ValueError):
                    fetch_pages(client, "joblib", Path(tmp, "bad.zip"))

    def test_cache_and_default_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for source, manual in MANUALS.items():
                self.assertTrue(manual.base.startswith("https://"))
                (folder / cache_name(source)).touch()
            self.assertEqual(len(list(folder.iterdir())), len(MANUALS))
            self.assertEqual(tuple(download(folder, False, folder)), CORE)
            self.assertEqual(set(download(folder, False, folder, ml=True)), set(MANUALS))

    def test_saved_questions_and_scores(self):
        root = Path(__file__).resolve().parents[1]
        report = json.loads((root / "docs/reports/reference-ml.json").read_text(encoding="utf-8"))
        self.assertEqual(set(report["coverage"]), set(MANUALS))
        questions = set()
        for split in ("reference", "reference_check", "reference_ml", "reference_holdout"):
            cases = json.loads((root / f"benchmarks/{split}.json").read_text(encoding="utf-8"))
            if split in ("reference_ml", "reference_holdout"):
                self.assertEqual({q["source"] for q in cases}, set(MANUALS) - set(CORE))
            for q in cases:
                self.assertNotIn(q["q"], questions)
                questions.add(q["q"])
            for scores in report[split].values():
                ranks = [row["rank"] for row in scores["details"]]
                self.assertEqual(len(ranks), len(cases))
                self.assertEqual(scores["hits_at_1"], ranks.count(1))
                self.assertEqual(scores["hits_at_5"], sum(bool(r) for r in ranks))
