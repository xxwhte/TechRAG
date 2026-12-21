import json
import unittest
from collections import Counter
from pathlib import Path

from experiments.retrieval import summarize
from experiments.uncertainty import compare

REPORTS = Path(__file__).resolve().parents[1] / "docs" / "reports"


def read(name):
    return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))


class ReportTests(unittest.TestCase):
    def test_summary_reproduces_from_saved_ranks(self):
        for name in ("retrieval", "encoders"):
            with self.subTest(name=name):
                data = read(name)
                self.assertEqual(summarize(data["cases"]), data["summary"])

    def test_sample_preserves_all_target_pairs_and_splits(self):
        full, sample = read("retrieval"), read("encoders")
        self.assertEqual(len(set(sample["urls"])), 500)
        targets = {row["target"] for row in full["cases"]}
        self.assertEqual(len(targets), 125)
        self.assertTrue(targets.issubset(sample["urls"]))

        def pairs(data):
            return [(r["query"], r["target"], r["split"]) for r in data["cases"]]

        self.assertEqual(pairs(full), pairs(sample))
        for url in targets:
            cases = [row for row in full["cases"] if row["target"] == url]
            self.assertEqual(len(cases), 2)
            self.assertEqual(len({r["split"] for r in cases}), 1)

    def test_saved_top_five_and_failure_counts(self):
        full = read("retrieval")
        self.assertEqual(Counter(row["outcome"] for row in full["cases"]), full["errors"])
        for row in full["cases"]:
            urls = [hit["url"] for hit in row["top5"]]
            self.assertEqual(len(urls), len(set(urls)))
            self.assertEqual(row["target"] in urls, row["outcome"] == "hit")
            if row["target"] in urls:
                self.assertEqual(urls.index(row["target"]) + 1, row["ranks"]["minilm_20"])

    def test_paired_bootstrap(self):
        self.assertEqual(compare(read("retrieval")["cases"]), read("uncertainty"))
