import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from experiments.control import DIGEST, load_questions, summarize
from techrag.ingest.reference import BASE, rebuild
from techrag.search.query import QueryTools, Spelling, combine_names, relevance, suggestions
from techrag.web.api import create_app, tokens
from tests.test_reference import articles


class ControlTests(unittest.TestCase):
    def test_scattered_matches_are_not_a_fact(self):
        question = "Когда отправляется поезд?"
        hit = {
            "collection": "articles",
            "title": "Поезда и технологии",
            "body": "Чтобы остановить поезд, машинист отправляет сигнал.",
        }
        level, _ = relevance(question, [hit], tokens(question, True))
        self.assertEqual(level, "low")

    def test_control_split_and_report(self):
        root = Path(__file__).resolve().parents[1]
        cases = load_questions()
        self.assertEqual(len(cases), 200)
        self.assertEqual(set(BASE), {row["source"] for row in cases})
        self.assertEqual(len({case["q"].casefold() for case in cases}), 200)
        anchors = {a for case in cases for a in case["anchors"]}
        self.assertEqual(len(anchors), 200)
        for name in ("reference", "reference_check", "reference_ml", "reference_holdout"):
            old = json.loads((root / f"benchmarks/{name}.json").read_text(encoding="utf-8"))
            self.assertTrue(anchors.isdisjoint(a for row in old for a in row["anchors"]))
        report = json.loads((root / "docs/reports/reference-control.json").read_text(encoding="utf-8"))
        self.assertEqual(report.pop("sha256"), DIGEST)
        for row in report.values():
            self.assertEqual(row, summarize(row["ranks"]))
            self.assertEqual(row["questions"], 200)
            self.assertTrue(all(i is None or 1 <= i <= 5 for i in row["ranks"]))

    def test_spelling_changes_only_unambiguous_neighbors(self):
        spelling = Spelling(["pandas", "numpy", "group_by", "group_bz"])
        for word in ("pands", "panads", "pandas", "pandass", "pendas"):
            self.assertEqual(spelling.correct(word), "pandas")
        for word in ("group_bx", "pd", "unknown", "pandsxy"):
            self.assertEqual(spelling.correct(word), word)
        tools = QueryTools()
        self.assertEqual(
            tools.correct("Как удалить дублиакты в pandass?"), "Как удалить дубликаты в pandas?"
        )
        self.assertEqual(tools.correct("Как написать функцию?"), "Как написать функцию?")

    def test_spelling_preserves_submodules_in_known_paths(self):
        docs = Mock(
            names={"torch.optim.lr_scheduler.steplr": {"url"}, "lrscheduler": {"other"}}, modules={}
        )
        tools = QueryTools(docs)
        question = "Как работает torch.optim.lr_scheduler.StepLR в pandass?"
        self.assertEqual(tools.correct(question), question.replace("pandass", "pandas"))

    def test_two_prompts_and_malformed_output(self):
        self.assertEqual(combine_names(("a", "b"), ("c", "a")), ("a", "c", "b"))
        with patch(
            "techrag.search.query.model_choice",
            return_value={"finish_reason": "stop", "message": {"content": "This is a non-API sentence."}},
        ):
            with self.assertRaises(ValueError):
                suggestions(None, "Тест")

    def test_off_topic_and_corrected_function(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "docs.sqlite"
        rebuild(path, articles())
        c = self.enterContext(TestClient(create_app(path, reference=True, lexical=True)))
        for question in ("Как приготовить борщ?", "np.unknown_function()", "asdfghjkl", "?!"):
            data = c.get("/ask", params={"q": question}).json()
            self.assertEqual((data["kind"], data["confidence"], data["sources"]), ("empty", "low", []))
        corrected = c.get("/ask", params={"q": "df.drop_duplciates()"}).json()
        self.assertEqual(corrected["corrected_query"], "df.drop_duplicates()")
        self.assertIn("drop_duplicates", corrected["answer"])
        self.assertEqual(corrected["confidence"], "high")

    def test_model_only_selects_existing_docs_and_respects_filters(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "docs.sqlite"
        rebuild(path, articles())
        client = self.enterContext(TestClient(create_app(path, reference=True, lexical=True)))
        client.app.state.model = object()
        params = {"q": "Разобраться с повторениями в таблице", "generate_answer": False, "expand": True}
        with patch(
            "techrag.web.api.suggestions", return_value=("pandas.DataFrame.drop_duplicates", "made.up_name")
        ) as suggest:
            result = client.get("/ask", params=params).json()
            self.assertIn("drop_duplicates", result["answer"])
            self.assertEqual(result["confidence"], "medium")
            self.assertNotIn("made.up", result["answer"])
            filtered = client.get("/ask", params=dict(params, source="python")).json()
            self.assertNotIn("drop_duplicates", filtered["answer"])
            self.assertEqual(suggest.call_count, 2)
            client.get("/ask", params=dict(params, expand=False))
            self.assertEqual(suggest.call_count, 2)
        with patch("techrag.web.api.suggestions", side_effect=ValueError()):
            with self.assertLogs("uvicorn.error", level="WARNING"):
                response = client.get(
                    "/ask", params=dict(params, q="Как удалить дубликаты строк в pandas?")
                )
            self.assertIn("drop_duplicates", response.json()["answer"])
