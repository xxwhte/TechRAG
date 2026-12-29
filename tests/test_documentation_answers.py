import json
import unittest

from experiments.control import rank
from experiments.documentation_answers import (
    NEGATIVES,
    OUTPUT,
    REPORT,
    frozen_hints,
    inspect_answer,
    public_report,
    replay_candidates,
    summarize,
)
from experiments.final_questions import questions
from experiments.release_modes import MODES, summary


class DocumentationAnswerTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(
            generation_status="answered",
            kind="qwen",
            answer="Ответ [1] и ещё раз [1].",
            sources=[dict(url="https://docs.python.org/", context="A sentence.", evidence=["sentence"])],
            results=[],
            search_ms=1,
            answer_ms=2,
            elapsed_ms=3,
        )
        self.case = dict(anchors=[])

    def test_duplicate_reference_counts_once(self):
        row = inspect_answer(1, self.case, self.data)
        self.assertEqual(len(row["citations"]), 1)
        self.assertIsNone(row["target_cited"])

    def test_invalid_claims_are_not_counted(self):
        for text in ("Ответ", "Answer [1]", "Ответ [0]", "Ответ [2]"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                inspect_answer(1, self.case, dict(self.data, answer=text))
        for evidence in ([], [""], ["different"]):
            self.data["sources"][0]["evidence"] = evidence
            with self.subTest(evidence=evidence), self.assertRaises(ValueError):
                inspect_answer(1, self.case, self.data)

    def test_fallback_is_not_counted_as_generation(self):
        data = dict(self.data, kind="quotes", generation_status="invalid", answer="Цитата [1]")
        row = inspect_answer(1, self.case, data)
        self.assertEqual(row["citations"], [])
        self.assertIsNone(row["answer"])
        self.assertEqual(summarize([row], 1)["generated"], 0)

    def test_replay_preserves_live_hits_and_rejects_mismatched_candidates(self):
        score = [["a"], ["b"], [], {"a": 0.1, "b": 0.2}, {}]
        replay = replay_candidates(score)
        hit = dict(url="a", body="Live text")
        base, *_ = replay("q", "q", [hit, hit], None, None)
        self.assertEqual(base, {"a": hit})
        with self.assertRaises(ValueError):
            replay("q", "q", [dict(url="c")], None, None)

    def test_release_modes_are_reproducible_from_saved_positions(self):
        data = json.loads(REPORT.with_name("release-modes.json").read_text(encoding="utf-8"))
        ranking = json.loads(REPORT.with_name("final-ranking.json").read_text(encoding="utf-8"))
        for field in ("sha256", "code", "prompts", "corpus"):
            self.assertEqual(data[field], ranking[field])
        self.assertEqual(set(data["metrics"]), set(MODES))
        self.assertEqual(data["metrics"], summary(data["rows"]))
        self.assertEqual([case["q"] for case in data["negatives"]], NEGATIVES)
        for row in data["negatives"]:
            for scope in ("all", "articles", "docs"):
                self.assertEqual(row[scope], "empty", (scope, row["q"]))
        for scope in ("all", "docs"):
            key = scope + "_auto_deep"
            self.assertTrue(any(row[key] for row in data["rows"]))
            self.assertTrue(any(not row[key] for row in data["rows"]))
        with self.assertRaises(ValueError):
            summary(data["rows"][:-1])

    def test_saved_report(self):
        report = json.loads(REPORT.with_name(OUTPUT.name).read_text(encoding="utf-8"))
        self.assertEqual(public_report(report), report)
        cases = questions()
        self.assertEqual(len(frozen_hints()), len(cases))
        ranking = json.loads(REPORT.with_name("final-ranking.json").read_text(encoding="utf-8"))
        self.assertEqual(report["corpus"], ranking["corpus"])
        self.assertEqual(report["code"], ranking["code"])
        rows = report["rows"]
        self.assertEqual(len(rows), len(cases) + len(NEGATIVES))
        for i, row in enumerate(rows):
            with self.subTest(i=i):
                self.assertEqual(row["kind"] == "qwen", bool(row["citations"]))
                self.assertNotIn("answer", row)
                for c in row["citations"]:
                    self.assertGreater(c["quotes"], 0)
                    self.assertTrue(c["url"].startswith("https://"))
                if i < len(cases):
                    self.assertEqual(row["retrieved"], ranking["rows"][i]["baseline"]["result"])
                    self.assertEqual(row["target_cited"], bool(rank(row["citations"], cases[i])))
                    self.assertIn(row["retrieved"], (None, 1, 2, 3, 4, 5))
                else:
                    self.assertIsNone(row["target_cited"])
                    self.assertIsNone(row["retrieved"])
        with self.assertRaises(ValueError):
            public_report(dict(report, rows=rows[:-1]))
