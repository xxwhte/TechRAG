import hashlib
import json
import unittest

from experiments.answers import CASES, summarize
from experiments.compare_answers import DATASETS, METHODS, REPORTS, compare, pair, passed


def snapshots(group):
    return {
        key: json.loads((REPORTS / f"{group}-{key}.json").read_text(encoding="utf-8")) for key in METHODS
    }


class QwenComparisonTests(unittest.TestCase):
    def test_reference_data_and_metadata(self):
        for group, file in zip(DATASETS, (CASES, CASES.with_name("holdout.json")), strict=True):
            raw = file.read_bytes().replace(b"\r\n", b"\n")
            expected = json.loads(raw)
            for name, report in snapshots(group).items():
                with self.subTest(dataset=group, method=name):
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), report["dataset_hash"])
                    self.assertEqual(summarize(report["cases"]), report["summary"])
                    for case, row in zip(expected, report["cases"], strict=True):
                        for key in ("id", "question", "target", "reference"):
                            self.assertEqual(row[key], case[key])
                        if row["kind"] == "qwen":
                            self.assertTrue(row["citations"])
                            self.assertTrue(all(c["evidence"] for c in row["citations"]))
                        if row["target"]:
                            self.assertEqual(
                                row["target_cited"],
                                any(c["url"] == row["target"] for c in row["citations"]),
                            )

    def test_summary_separates_answerable_and_negative(self):
        pairs, summary = compare()
        self.assertEqual(len(pairs), 36)
        for key in METHODS:
            self.assertEqual((summary["all"][key]["known"], summary["all"][key]["negative"]), (26, 10))
            for field in ("generated", "target", "keywords", "both", "refused"):
                self.assertEqual(summary["all"][key][field], sum(summary[g][key][field] for g in DATASETS))
            self.assertEqual(
                sum(passed(rows[key]) for _, rows in pairs),
                summary["all"][key]["both"] + summary["all"][key]["refused"],
            )

    def test_refuse_mismatched_prompts_and_queries(self):
        for change in ("prompt_hash", "index", "dataset_hash", "question", "error"):
            reports = snapshots("holdout")
            report = reports["bge"]
            if change == "question":
                report["cases"].reverse()
            elif change == "error":
                report["cases"][0]["status"] = "error"
            else:
                report[change] = "different"
            with self.assertRaises(ValueError):
                pair("holdout", reports)
