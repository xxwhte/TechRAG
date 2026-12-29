"""Regression checks for query handling, collection routing and slow local models."""

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient

from techrag.ingest.reference import PANDAS, rebuild
from techrag.search.query import QueryTools, needs_current_data, suggestions
from techrag.search.reference import alignment_context
from techrag.web.api import create_app
from tests.test_reference import articles


class ReleaseSearchTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        library = root / "manual.sqlite"
        entries = list(articles())
        for owner in ("Series", "DataFrame"):
            for name in ("drop_duplicates", "dropna", "fillna"):
                if owner == "DataFrame" and name == "drop_duplicates":
                    continue
                title = f"pandas.{owner}.{name}"
                entries.append(
                    dict(
                        entries[-1],
                        title=title,
                        url=PANDAS + title + ".html#" + title,
                        text=f"{title}() Return the updated {owner}.",
                    )
                )
        rebuild(library, entries)
        corpus = root / "articles.sqlite"
        rebuild(
            corpus,
            [
                dict(
                    url="https://habr.com/1",
                    title="Цена билета на DUMP-2016",
                    date="2016-03-10",
                    text="Сейчас билет стоит 4500 рублей. Столько стоил билет на DUMP-2016.",
                    tags=["events"],
                )
            ],
        )
        self.client = self.enterContext(TestClient(create_app(corpus, manual_path=library)))
        self.state = self.client.app.state

    def ask(self, q, **kwargs):
        params = dict(q=q, result_count=5, scope="docs", generate_answer=False) | kwargs
        return self.client.get("/ask", params=params).raise_for_status().json()

    def test_russian_words_keep_their_meaning(self):
        tools = QueryTools()
        for text in (
            "измерить",
            "изменения метрики",
            "кодировать",
            "справа налево",
            "Как применять преобразование?",
            "Как объединять массивы?",
        ):
            with self.subTest(text=text):
                self.assertEqual(tools.correct(text), text)
        self.assertEqual(tools.correct("дублиакты в pandass"), "дубликаты в pandas")
        self.assertEqual(tools.correct("масив"), "массив")

    def test_only_retrieval_uses_spelling_correction(self):
        self.state.model = object()
        question = "df.drop_duplciates()"
        with (
            patch("techrag.web.api.generate_with_evidence", return_value="Ответ [1]") as generate,
            patch("techrag.web.api.verify", return_value=dict(relevant=True, supported=True)) as verify,
        ):
            data = self.ask(question, generate_answer=True)
        self.assertEqual(data["corrected_query"], "df.drop_duplicates()")
        self.assertEqual(generate.call_args.args[1], question)
        self.assertEqual(verify.call_args.args[1], question)

    def test_dataframe_and_series_are_distinct(self):
        self.state.model = object()
        for owner, other in (("DataFrame", "Series"), ("Series", "DataFrame")):
            for task, method in (
                ("удалить дубликаты", "drop_duplicates"),
                ("удалить пропуски", "dropna"),
                ("заполнить пропуски", "fillna"),
            ):
                q = f"Как {task} в {owner} в pandas?"
                with (
                    self.subTest(q=q),
                    patch("techrag.web.api.suggestions", return_value=[f"pandas.{other}.{method}"]),
                ):
                    for scope in ("all", "docs"):
                        data = self.ask(q, scope=scope, expand=True)
                        self.assertEqual(data["sources"][0]["title"], f"pandas.{owner}.{method}")
                        self.assertFalse(any(f".{other}." in h["title"] for h in data["results"]))
                    self.assertFalse(self.ask(q, source="python")["sources"])

    def test_live_questions_skip_generation_but_keep_archive_search(self):
        self.state.model = object()
        with (
            patch("techrag.web.api.suggestions") as hints,
            patch("techrag.web.api.generate_with_evidence") as generate,
        ):
            for scope in ("all", "docs", "articles"):
                for q in (
                    "Какая завтра погода в Москве?",
                    "Сколько сейчас стоит билет до Казани?",
                    "Какой сегодня курс евро?",
                    "Актуальная цена билета до Тулы",
                ):
                    for enabled in (False, True):
                        result = self.ask(q, scope=scope, expand=True, generate_answer=enabled)
                        self.assertEqual(
                            (result["kind"], result["confidence"], result["sources"]), ("empty", "low", [])
                        )
                        self.assertIn("актуальн", result["answer"])
            hints.assert_not_called()
            generate.assert_not_called()
        result = self.client.get(
            "/search", params={"q": "Сколько сейчас стоит билет до Казани?", "scope": "articles"}
        )
        self.assertTrue(result.raise_for_status().json())
        self.assertEqual(self.ask("Сколько стоил билет на DUMP-2016?", scope="articles")["kind"], "quotes")

    def test_technical_and_historical_questions_are_allowed(self):
        for q in (
            "Как через API получить погоду на завтра?",
            "Как в Python узнать курс евро сегодня?",
            "Какая погода была в 2018 году?",
            "Как получить текущую дату?",
            "Как прогнозировать цены моделью?",
        ):
            self.assertFalse(needs_current_data(q), q)

    def test_auto_respects_exact_names_and_manual_selection(self):
        bge = self.state.manual_bge = Mock(gpu=True)
        bge.refine.side_effect = lambda original, q, hits, *a, **kw: [dict(h, fused=True) for h in hits]
        self.ask("Как удалить дубликаты в pandas?", scope="all", auto_docs=True)
        bge.refine.assert_called_once()
        bge.refine.reset_mock()
        self.ask("Как работает df.drop_duplicates()?", auto_docs=True)
        self.ask("Как удалить дубликаты в pandas?", scope="articles", auto_docs=True)
        self.ask("Как удалить дубликаты в pandas?")
        bge.gpu = False
        self.ask("Как удалить дубликаты в pandas?", auto_docs=True)
        bge.refine.assert_not_called()
        self.ask("Как удалить дубликаты в pandas?", deep_docs=True)
        bge.refine.assert_called_once()

    def test_auto_recovers_from_model_failure(self):
        bge = self.state.manual_bge = Mock(gpu=True)
        bge.refine.side_effect = RuntimeError("unavailable")
        with self.assertLogs("uvicorn.error", level="ERROR"):
            result = self.ask("Как удалить дубликаты в pandas?", auto_docs=True)
        self.assertFalse(result["deep_docs"])
        self.assertIn("drop_duplicates", result["answer"])

    def test_hints_share_one_budget(self):
        with (
            patch("techrag.search.query.time") as clock,
            patch("techrag.search.query.propose", return_value=("len",)) as propose,
        ):
            clock.monotonic.side_effect = [12, 34]
            self.assertEqual(suggestions(None, "Длина", deadline=32), ("len",))
            propose.assert_called_once()
            self.assertEqual(propose.call_args.kwargs["timeout"], 20)

    def test_timeout_keeps_search_and_allows_next_question(self):
        self.state.model = object()
        bge = self.state.manual_bge = Mock(gpu=True)
        bge.refine.side_effect = lambda original, q, hits, *a, **kw: hits
        with (
            patch("techrag.web.api.time", wraps=time) as clock,
            patch("techrag.web.api.suggestions", side_effect=httpx.ReadTimeout("slow")),
            patch("techrag.web.api.translate") as translate,
            self.assertLogs("uvicorn.error", level="WARNING"),
        ):
            clock.monotonic.side_effect = [101, 122]
            result = self.ask("Как удалить дубликаты в pandas?", deep_docs=True, expand=True)
            translate.assert_not_called()
        self.assertIn("drop_duplicates", result["answer"])
        with patch("techrag.web.api.suggestions", return_value=[]) as suggest:
            self.ask("Как удалить дубликаты в pandas?", expand=True)
            suggest.assert_called_once()


class AlignmentTests(unittest.TestCase):
    def test_padding_is_opposite_to_alignment(self):
        hits = [
            dict(body=f"Return text {side}-aligned. Padding uses spaces.") for side in ("left", "right")
        ]
        self.assertEqual(alignment_context("Дополнить строку справа символом", hits), hits[:1])
        self.assertEqual(alignment_context("Добавить пробелы слева", hits), hits[1:])
        for question in ("Заполнить строку", "Добавить пробелы справа и слева", "Удалить символ справа"):
            self.assertFalse(alignment_context(question, hits))
        self.assertFalse(alignment_context("Добавить пробелы слева", hits[:1]))
