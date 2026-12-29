import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from experiments.control import ROOT, load_questions
from experiments.independent import DIGEST, MODES, REPORT, load_cases, summary
from techrag.ingest.reference import rebuild
from techrag.manuals import BASE
from techrag.search.intents import patterns
from techrag.search.query import can_expand
from techrag.web.api import create_app
from tests.test_reference import articles


def normalized(query):
    return " ".join(re.findall(r"\w+", query.casefold().replace("ё", "е")))


class IndependentTests(unittest.TestCase):
    def test_questions_and_sections_disjoint(self):
        cases = load_cases()
        self.assertEqual(len(cases), 200)
        self.assertEqual({c["source"] for c in cases}, set(BASE))
        self.assertEqual(
            Counter(c["kind"] for c in cases), dict(natural=128, constraints=33, typo=20, code=19)
        )
        queries = {normalized(c["q"]) for c in cases}
        self.assertTrue(all(0 < len(c["q"]) <= 300 and len(c["anchors"]) == 1 for c in cases))
        anchors = {c["anchors"][0].casefold() for c in cases}
        self.assertEqual((len(queries), len(anchors)), (200, 200))
        for name in (
            "reference",
            "reference_check",
            "reference_holdout",
            "reference_ml",
            "reference_blind",
        ):
            rows = json.loads((ROOT / "benchmarks" / (name + ".json")).read_text(encoding="utf-8"))
            self.assertTrue(queries.isdisjoint(normalized(r["q"]) for r in rows))
            self.assertTrue(anchors.isdisjoint(a.casefold() for r in rows for a in r["anchors"]))
        self.assertTrue(anchors.isdisjoint(a.casefold() for names, _ in patterns() for a in names))

    def test_published_positions_match_counts(self):
        cases = load_cases()
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["sha256"], DIGEST)
        rows = report["cases"]
        self.assertEqual([r["id"] for r in rows], list(range(1, 201)))
        self.assertEqual(report["summary"], summary(cases, rows))
        self.assertRegex(report["code"], r"^[\da-f]{64}$")
        for r in rows:
            self.assertFalse(r["fast"]["reranked"])
            for mode in MODES:
                hit = r[mode]
                self.assertIn(hit["confidence"], {"low", "medium", "high"})
                for key, k in [("result", 5), ("source", 3)]:
                    pos = hit[key]
                    self.assertTrue(pos is None or 1 <= pos <= k)
                    if hit["confidence"] == "low":
                        self.assertIsNone(pos)

    def test_before_and_after_share_questions_corpus_and_hints(self):
        old = json.loads(REPORT.with_name("independent-before.json").read_text(encoding="utf-8"))
        new = json.loads(REPORT.read_text(encoding="utf-8"))
        for key in ("sha256", "corpus", "gpu"):
            self.assertEqual(old[key], new[key])
        self.assertNotEqual(old["code"], new["code"])
        self.assertEqual(old["summary"], summary(load_cases(), old["cases"]))
        for previous, current in zip(old["cases"], new["cases"], strict=True):
            self.assertEqual(previous["id"], current["id"])
            self.assertEqual(previous["names"], current["names"])

    def test_development_review_covers_all_misses(self):
        before, after = [
            json.loads((REPORT.parent / name).read_text(encoding="utf-8"))
            for name in ("manual-api.json", "manual-api-tuned.json")
        ]
        self.assertEqual(before["sha256"], after["sha256"])
        changes = [i for i, row in enumerate(before["cases"], 1) if not row["deep"]["result"]]
        text = (ROOT / "docs/manual-errors.md").read_text(encoding="utf-8")
        self.assertEqual([int(i) for i in re.findall(r"^\| (\d+) \|", text, re.M)], changes)
        self.assertEqual(len(after["cases"]), len(load_questions()))
        for mode in MODES:
            for field, key in [("result", "results_at_5"), ("source", "sources_at_3")]:
                self.assertEqual(
                    after["stats"][mode][key], sum(bool(r[mode][field]) for r in after["cases"])
                )


class NamespaceTests(unittest.TestCase):
    def setUp(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "docs.sqlite"
        entries = list(articles())
        for name in (
            "scipy.stats.test_pair",
            "scipy.optimize.test_pair",
            "scipy.stats.TestMeasure",
            "scipy.other.stats",
        ):
            entries.append(
                dict(
                    entries[0],
                    source="scipy",
                    title=name,
                    url=BASE["scipy"] + "test.html#" + name,
                    text=name + "()\nTest measure.",
                )
            )
        rebuild(path, entries)
        self.client = self.enterContext(TestClient(create_app(path, reference=True, lexical=True)))
        self.state = self.client.app.state
        self.state.model = object()

    def test_namespace_restricts_hints_and_respects_user_filter(self):
        q = "Как провести тест в scipy.stats?"
        self.assertTrue(can_expand(q, self.state.docs))
        self.assertFalse(can_expand("Что возвращает scipy.stats.test_pair()?", self.state.docs))
        self.assertFalse(can_expand("Как работает scipy.unknown_method?", self.state.docs))
        params = dict(q=q, expand=True)
        with patch(
            "techrag.web.api.suggestions",
            return_value=["scipy.optimize.test_pair", "scipy.stats.TestMeasure"],
        ):
            rows = self.client.get("/search", params=params).json()
            self.assertTrue(rows)
            self.assertTrue(all(r["title"].startswith("scipy.stats.") for r in rows))
            self.assertEqual(self.client.get("/search", params=dict(params, source="python")).json(), [])

    def test_compact_names_only_for_unambiguous_scoped_suggestions(self):
        resolve = self.state.tools.resolve_name
        self.assertTrue(resolve("scipy.test_measure", None)[0].endswith("#scipy.stats.TestMeasure"))
        self.assertEqual(resolve("scipy.testpair", None), [])
        self.assertEqual(resolve("test_measure", None), [])
        self.assertEqual(resolve("scipy.test_measure", self.state.docs.by_source["python"]), [])
        # A single underscore is also a valid one-edit spelling correction.
        self.assertEqual(self.client.get("/search", params={"q": "scipy.test__measure()"}).json(), [])
