import json
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from experiments.answers import CASES, evaluate_case, summarize
from experiments.fusion import analyze, metrics, rank_of, split_urls
from techrag.generation import generate_with_evidence, numbered_context, segments, validate_claims, verify
from techrag.search.retrieval import fuse
from techrag.storage import insert_unique, prepare
from techrag.web.api import create_app


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.hits = [
            dict(title="A", body="Первая статья. " * 45),
            dict(title="Б", body="Второй материал о методе поиска."),
        ]
        self.context, self.spans = numbered_context(self.hits)

    def test_lossless_segments(self):
        for text in ["Слово. " * 80, "тест" * 540, "слово " * 150, "с" * 320]:
            pieces = list(segments(text))
            self.assertTrue(all(0 < len(s) <= 320 and s in text for s in pieces))
            self.assertEqual("".join("".join(pieces).split()), "".join(text.split()))

    def test_anchor_to_article(self):
        key = self.context[1]["excerpts"][0]["id"]
        self.assertGreater(key, 2)
        answer = validate_claims({"claims": [{"id": key, "answer": "Поиск."}]}, self.hits, self.spans)
        self.assertEqual(answer, "Поиск. [2]")
        self.assertEqual(self.hits[1]["evidence"], [self.hits[1]["body"]])
        self.assertNotIn("evidence", self.hits[0])

    def test_reject_malformed_or_partial(self):
        valid = {"id": 1, "answer": "Ответ."}
        for item in [
            None,
            {},
            dict(valid, id=0),
            dict(valid, id=True),
            dict(valid, id=100),
            dict(valid, answer=" "),
            dict(valid, answer="Ссылка [4]"),
        ]:
            result = validate_claims({"claims": [valid, item]}, self.hits, self.spans)
            self.assertIsNone(result)
            self.assertNotIn("evidence", self.hits[0])
        self.assertEqual(validate_claims({"claims": []}, self.hits, self.spans), "")
        self.assertIsNone(validate_claims({}, self.hits, self.spans))

    def test_schema_and_truncation(self):
        client = Mock()
        for content, reason, expected in [
            ('{"claims":[]}', "stop", ""),
            ('{"claims":[]}', "length", None),
            ("wrong", "stop", None),
        ]:
            client.post.return_value.raise_for_status.return_value.json.return_value = {
                "choices": [{"message": {"content": content}, "finish_reason": reason}]
            }
            self.assertEqual(generate_with_evidence(client, "Тест", self.hits), expected)
        self.assertEqual(client.post.call_args.kwargs["json"]["response_format"]["type"], "json_schema")

    def test_documentation_requires_russian_explanation_before_attaching_evidence(self):
        self.hits[0]["collection"] = "docs"
        payload = {
            "claims": [
                {"id": 1, "answer": "Используйте str.count."},
                {"id": 2, "answer": "Return the count."},
            ]
        }
        self.assertIsNone(validate_claims(payload, self.hits, self.spans))
        self.assertNotIn("evidence", self.hits[0])
        payload["claims"].pop()
        self.assertEqual(validate_claims(payload, self.hits, self.spans), "Используйте str.count. [1]")

    def test_merge_identical_claims(self):
        ids = [row["excerpts"][0]["id"] for row in self.context]
        payload = {"claims": [{"id": k, "answer": "Итог."} for k in ids]}
        self.assertEqual(validate_claims(payload, self.hits, self.spans), "Итог. [1] [2]")

    def test_verifier_boolean_contract(self):
        client = Mock()
        self.hits[0]["evidence"] = ["Первая статья."]
        for value in (True, False, "false", None):
            verdict = {"relevant": value, "supported": True}
            client.post.return_value.raise_for_status.return_value.json.return_value = {
                "choices": [{"message": {"content": json.dumps(verdict)}, "finish_reason": "stop"}]
            }
            if isinstance(value, bool):
                self.assertEqual(verify(client, "Тест", "Итог [1]", self.hits), verdict)
            else:
                with self.assertRaises(ValueError):
                    verify(client, "Тест", "Итог [1]", self.hits)


class ExperimentTests(unittest.TestCase):
    def test_url_split(self):
        urls = list(map(str, range(125)))
        self.assertEqual(len(split_urls(urls + urls)), 25)
        self.assertEqual(split_urls(urls), split_urls(reversed(urls)))

    def test_ranks_and_ties(self):
        order = [("a", 1), ("a", 2), ("b", 1)]
        self.assertEqual(rank_of("b", order), 3)
        self.assertIsNone(rank_of("c", order))
        self.assertEqual(metrics([1, 2, 6, None]), {"n": 4, "recall@5": 0.5, "mrr@5": 0.375})
        result = fuse(["a", "b"], ["b", "a"], weight=1, offset=5)
        self.assertEqual(sorted(result, key=result.get, reverse=True), ["a", "b"])

    def test_no_tuning_on_test(self):
        row = dict(query="Q", group="terms", target="a", dense=[("a", 1)], bm25=[("b", 1)])
        dev = dict(row, split="dev")
        first = analyze([dev, dict(row, split="test")])
        second = analyze([dev, dict(row, split="test", target="b")])
        self.assertEqual(first["selected_on_dev"], second["selected_on_dev"])
        self.assertEqual(first["test"]["all"]["selected"]["n"], 1)

    def test_quotes_are_not_generation(self):
        case = dict(id=1, question="Что?", target="x", reference="Ответ", checks=["Ответ"])
        response = dict(
            answer="Ответ [1]",
            kind="quotes",
            generation_status="invalid",
            sources=[],
            search_ms=1,
            answer_ms=2,
            elapsed_ms=3,
        )
        row = evaluate_case(case, response)
        self.assertFalse(row["matches_reference"])
        self.assertEqual(summarize([row])["generated"], 0)

    def test_reference_cases(self):
        cases = json.loads(CASES.read_text(encoding="utf-8"))
        self.assertEqual(len({case["question"] for case in cases}), 24)
        self.assertEqual(sum(not case["target"] for case in cases), 6)
        for case in cases:
            if case["target"]:
                self.assertTrue(case["checks"])
                for pattern in case["checks"]:
                    self.assertRegex(case["reference"], re.compile(pattern, re.IGNORECASE))

    def test_separate_holdout_articles(self):
        dev = json.loads(CASES.read_text(encoding="utf-8"))
        test = json.loads(CASES.with_name("holdout.json").read_text(encoding="utf-8"))
        retrieval = json.loads(CASES.with_name("questions.json").read_text(encoding="utf-8"))
        known = {c["target"] for c in dev} | {c["url"] for c in retrieval}
        held = {c["target"] for c in test if c["target"]}
        self.assertEqual((len(held), len(test)), (8, 12))
        self.assertFalse(held & known)
        for case in test:
            for pattern in case["checks"]:
                self.assertRegex(case["reference"], re.compile(pattern, re.IGNORECASE))


class ReviewedAPITests(unittest.TestCase):
    def test_api_never_exposes_rejected_generation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "test.sqlite")
            db = sqlite3.connect(path)
            prepare(db)
            insert_unique(
                db,
                [
                    dict(
                        url="test",
                        date="",
                        title="Поиск",
                        text="Поиск возвращает фрагменты с номерами статей.",
                    )
                ],
            )
            db.close()
            with (
                patch("techrag.web.api.local_model"),
                patch("techrag.web.api.verify") as verify_answer,
                patch("techrag.web.api.generate_with_evidence", return_value="Ложный ответ [1]") as llm,
                TestClient(create_app(path, enable_llm=True)) as client,
            ):
                self.assertEqual(client.get("/quality").status_code, 200)
                verify_answer.return_value = {"relevant": False, "supported": True}
                data = client.get("/ask", params={"q": "Поиск"}).json()
                self.assertEqual((data["kind"], data["generation_status"]), ("empty", "rejected"))
                self.assertEqual(data["sources"], [])
                verify_answer.side_effect = ValueError("Invalid review")
                with self.assertLogs("uvicorn.error", level="WARNING"):
                    data = client.get("/ask", params={"q": "Поиск"}).json()
                self.assertEqual(data["generation_status"], "error")
                self.assertNotIn("Ложный", str(data))
                data = client.get("/ask", params={"q": "Поиск", "generate_answer": False}).json()
                self.assertEqual((data["kind"], data["generation_status"]), ("quotes", "disabled"))
                self.assertEqual(llm.call_count, 2)
