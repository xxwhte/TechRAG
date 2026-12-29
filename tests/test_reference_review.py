import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from experiments.control import DIGEST, load_questions, rank
from experiments.diagnose_reference import BASELINE, compare, hit, summary
from experiments.retrieval import metrics
from techrag.ingest.reference import rebuild
from techrag.manuals import BASE
from techrag.search.query import QueryTools, can_expand
from techrag.web.api import create_app
from tests.test_reference import articles


class ReviewTests(unittest.TestCase):
    def test_baseline_matches_published_positions_and_unique_links(self):
        report = json.loads(BASELINE.read_text(encoding="utf-8"))
        self.assertEqual(report["sha256"], DIGEST)
        published = json.loads(BASELINE.with_name("reference-control.json").read_text(encoding="utf-8"))
        rows = report["cases"]
        self.assertEqual(summary(rows), report["summary"])
        for i, (row, case, pos) in enumerate(
            zip(rows, load_questions(), published["qwen"]["ranks"], strict=True), 1
        ):
            self.assertEqual(row["id"], i)
            self.assertEqual(row["rank"] if hit(row["rank"]) else None, pos)
            self.assertEqual(rank([{"url": url} for url in row["top5"]], case), pos)
            self.assertEqual(len(row["top5"]), len(set(row["top5"])))
        self.assertEqual(sum(not hit(r["rank"]) for r in rows), 48)
        self.assertEqual(report["summary"]["hits_at_20"], 160)

    def test_review_covers_all_misses_and_matches_paired_ranks(self):
        before = json.loads(BASELINE.read_text(encoding="utf-8"))["cases"]
        report = json.loads(BASELINE.with_name("reference-routing.json").read_text(encoding="utf-8"))
        self.assertEqual(report["sha256"], DIGEST)
        ranks = report["ranks"]
        for key, value in metrics(ranks).items():
            self.assertEqual(value, report["summary"][key])
        self.assertEqual(sum(r is not None for r in ranks), report["summary"]["hits_at_20"])
        after = [dict(id=i, rank=r) for i, r in enumerate(ranks, 1)]
        self.assertEqual(compare(before, after), report["changes"])
        review = (BASELINE.parents[1] / "reference-errors.md").read_text(encoding="utf-8")
        documented = [int(i) for i in re.findall(r"^\| (\d+) \|", review, re.M)]
        self.assertCountEqual(documented, [r["id"] for r in before if not hit(r["rank"])])

    def test_cutoffs_and_regressions(self):
        case = {"source": "python", "anchors": ["len"]}
        other = [{"url": BASE["python"] + "#" + str(i)} for i in range(5)]
        hits = other + other + [{"url": BASE["python"] + "#len"}]
        self.assertIsNone(rank(hits, case))
        self.assertEqual(rank(hits, case, k=20), 6)
        old = [dict(id=1, rank=6), dict(id=2, rank=5)]
        new = [dict(id=1, rank=4), dict(id=2, rank=None)]
        self.assertEqual(compare(old, new), {"gained": [1], "lost": [2]})
        with self.assertRaises(ValueError):
            compare(old, list(reversed(new)))

    def test_spelling_preserves_meaning(self):
        tools = QueryTools()
        for query in [
            "Нули слева",
            "Свернуть последовательность",
            "Перенести файл",
            "Разделить на равные части",
            "В начале строки",
            "Выбирать записи",
        ]:
            self.assertEqual(tools.correct(query), query)
        self.assertEqual(tools.correct("дублиакты в pandass"), "дубликаты в pandas")
        self.assertFalse(can_expand("Как получить HTML через fetch?"))
        self.assertTrue(can_expand("Как прочитать HTML в pandas?"))


class RoutingTests(unittest.TestCase):
    def setUp(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "docs.sqlite"
        entries = list(articles())
        for source, name in [
            ("numpy", "numpy.asarray"),
            ("pandas", "pandas.DataFrame.to_numpy"),
            ("numpy", "numpy.precision"),
            ("sklearn", "sklearn.metrics.precision_score"),
            ("skimage", "skimage.transform.resize"),
            ("scipy", "scipy.Matrix.T"),
            ("scipy", "scipy.stats.test_pair"),
            ("torch", "torch.tensor"),
            ("torch", "torch.from_numpy"),
        ]:
            entries.append(
                dict(
                    entries[0],
                    source=source,
                    title=name,
                    url=BASE[source] + "test.html#" + name,
                    text=name + "()\nExample for " + name + ".",
                )
            )
        rebuild(path, entries)
        self.app = create_app(path, reference=True, lexical=True)
        self.client = self.enterContext(TestClient(self.app))
        self.app.state.model = object()

    def search(self, q, name, **params):
        with patch("techrag.web.api.suggestions", return_value=(name,)):
            r = self.client.get("/search", params=dict(q=q, expand=True, **params))
            r.raise_for_status()
            return [h["title"] for h in r.json()]

    def test_cross_library_conversions_and_explicit_filters(self):
        q = "Как из pandas получить массив NumPy?"
        name = "pandas.DataFrame.to_numpy"
        self.assertEqual(self.search(q, name)[0], name)
        self.assertNotIn(name, self.search(q, name, source="numpy"))
        self.assertEqual(self.search(q, name, source="python"), [])
        self.assertEqual(self.search("np.absent()", name), [])

    def test_unrelated_symbols_do_not_block_suggestions(self):
        for q, name in [
            ("Как измерить precision в scikit-learn?", "sklearn.metrics.precision_score"),
            ("Изменить размер через scikit-image", "skimage.transform.resize"),
            ("Парный t-тест в scipy", "scipy.stats.test_pair"),
        ]:
            with self.subTest(q=q):
                self.assertEqual(self.search(q, name)[0], name)

    def test_semantic_alternative_survives_generic_rule(self):
        vectors = Mock()
        url = BASE["torch"] + "test.html#torch.from_numpy"
        vectors.find.return_value = [(url, 0.9)]
        self.app.state.tools.vectors = vectors
        result = self.client.get(
            "/search", params={"q": "Как создать тензор без копирования в torch?"}
        ).json()
        self.assertEqual(result[0]["match"], "terms")
        self.assertIn(url, [r["url"] for r in result])
