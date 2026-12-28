import json
import unittest
from unittest.mock import Mock, patch

from experiments.compare_translation import candidates, summarize
from experiments.independent import REPORT
from experiments.translate_questions import SETS, identity
from techrag.search.ranking import rerank
from techrag.search.translation import translate


class TranslationTests(unittest.TestCase):
    def test_only_one_complete_english_query(self):
        for text, reason in [
            ("NONE", "stop"),
            ("Как сделать?", "stop"),
            ("line one\nline two", "stop"),
            ("See https://example.com", "stop"),
            ("a" * 361, "stop"),
            ("Array", "length"),
        ]:
            with (
                self.subTest(text=text),
                patch(
                    "techrag.search.translation.model_choice",
                    return_value={"finish_reason": reason, "message": {"content": text}},
                ),
            ):
                self.assertIsNone(translate(None, "Вопрос"))
        client = Mock()
        content = "How to count occurrences of a substring in Python?"
        client.post.return_value.raise_for_status.return_value.json.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": content}}]
        }
        self.assertEqual(translate(client, "Подсчитать вхождения подстроки"), content)

    def test_move_to_first_place_and_keep_prior_links(self):
        scores = {"a": 0, "b": 1, "c": 2, "d": 9, "e": 8, "f": 7, "g": 6}
        order, _ = rerank(["a", "b", "c"], [["d", "e"], ["d", "f"]], [scores, scores])
        self.assertEqual(order[0], "d")
        self.assertEqual(set(order[:5]), set("abcde"))
        self.assertEqual(len(order), len(set(order)))
        self.assertEqual(rerank([], [["x"]], [{"x": 2}]), (["x"], {"x": 2}))

    def test_language_pools_are_isolated(self):
        record = dict(ru=["r"], en=["e"], orig={"a": 1, "r": 3, "e": 9}, eng={"a": 2, "r": 10, "e": 3})
        hits = [dict(url="a")]
        self.assertEqual(candidates(record, hits, "ru")[3], {"a": 1, "r": 3})
        self.assertEqual(candidates(record, hits, "en")[3], {"a": 2, "e": 3})
        self.assertEqual(candidates(record, hits, "both")[4], record["eng"])
        record["eng"] = {}
        self.assertEqual(candidates(record, hits, "both")[3], {"a": 1, "r": 3})

    def test_rank_reports(self):
        for split in SETS:
            cases = SETS[split][0]()
            data = json.loads(REPORT.with_name(f"ranking-{split}.json").read_text(encoding="utf-8"))
            rows = data["rows"]
            self.assertEqual([r["id"] for r in rows], list(range(1, len(cases) + 1)))
            for key, expected in identity(split).items():
                self.assertEqual(data[key], expected)
            self.assertEqual(data["translation"]["count"], sum(r["translated"] for r in rows))
            for key, expected in summarize(cases, rows).items():
                self.assertEqual(data[key], expected)
            for row in rows:
                for mode in data["metrics"]:
                    if row[mode]["confidence"] == "low":
                        self.assertIsNone(row[mode]["result"])
                        self.assertIsNone(row[mode]["source"])
