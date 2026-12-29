import hashlib
import json
import re
import unittest
from collections import Counter
from unittest.mock import patch

from experiments.control import ROOT
from experiments.final_questions import DIGEST, hints, questions
from experiments.final_ranking import summarize
from experiments.independent import REPORT, load_cases
from experiments.rank_catboost import assign_folds
from experiments.rewrite import parse
from techrag.manuals import BASE
from techrag.search.intents import patterns
from techrag.search.learned import MODEL, ensemble, features, learned_order, predict
from techrag.search.manual_bge import ManualBGE


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold().replace("ё", "е")))


class RankerTests(unittest.TestCase):
    def test_new_questions_and_targets_are_disjoint(self):
        cases = questions()
        queries = {normalize(c["q"]) for c in cases}
        targets = {a.casefold() for c in cases for a in c["anchors"]}
        self.assertEqual((len(cases), len(queries), len(targets)), (200, 200, 200))
        self.assertEqual({c["source"] for c in cases}, set(BASE))
        self.assertTrue(all(0 < len(c["q"]) <= 300 and len(c["anchors"]) == 1 for c in cases))
        self.assertTrue(targets.isdisjoint(a.casefold() for names, _ in patterns() for a in names))
        for file in (ROOT / "benchmarks").glob("reference*.json"):
            if file.name == "reference_final.json":
                continue
            older = json.loads(file.read_text(encoding="utf-8"))
            self.assertTrue(queries.isdisjoint(normalize(c["q"]) for c in older))
            self.assertTrue(targets.isdisjoint(a.casefold() for c in older for a in c["anchors"]))

    def test_folds_group_libraries(self):
        groups = [dict(source=s) for s in "aaaabbbccd"]
        self.assertEqual(assign_folds(groups, 2), assign_folds(groups[::-1], 2))
        self.assertEqual(set(assign_folds(groups, 2).values()), {0, 1})
        with self.assertRaises(ValueError):
            assign_folds(groups, 5)

    def test_numeric_tree_border_and_bit_order(self):
        trees = [[[[1, 2.0], [0, 1.0]], [1, 2, 3, 4]]]
        rows = [[1, 2], [1, 3], [2, 2], [2, 3]]
        self.assertEqual(list(predict(rows, trees)), [1, 2, 3, 4])

    def test_trained_model_scores_only_supplied_links(self):
        ru = {"a": 0.1, "b": 1.1}
        en = {"a": 0.5, "b": 0.2}
        neighbors = [["a", "b"], ["b", "a"]]
        base = {"b": {"match": "terms"}}
        self.assertEqual(len(ensemble()), 80)
        self.assertEqual(len(next(features(base, neighbors, ru, en))), 17)
        self.assertCountEqual(learned_order(base, neighbors, ru, en), ["a", "b"])

    def test_learned_order_is_gated_and_has_fallback(self):
        engine = object.__new__(ManualBGE)
        base = {u: dict(url=u, match="suggestion") for u in "ab"}
        scores = dict(a=2, b=1)

        def search():
            return engine.refine("Как выбрать?", "Как выбрать?", list(base.values()), None, catboost=True)

        with (
            patch.object(
                engine, "candidates", return_value=(base, ["a"], ["b"], scores, scores)
            ) as candidates,
            patch("techrag.search.manual_bge.learned_order", return_value=["b", "a"]) as model,
        ):
            hit = search()[0]
            self.assertEqual((hit["url"], hit["ranker"]), ("b", "catboost"))
            base["a"]["match"] = "identifier"
            self.assertNotIn("ranker", search()[0])
            base["a"]["match"] = "semantic"
            self.assertEqual(search()[0]["url"], "a")
            base["a"]["match"] = "terms"
            candidates.return_value = (base, ["a"], [], scores, {})
            self.assertNotIn("ranker", search()[0])
            model.assert_called_once()
            candidates.return_value = (base, ["a"], ["b"], scores, scores)
            model.side_effect = FileNotFoundError()
            with self.assertLogs("techrag.search.manual_bge", level="WARNING"):
                self.assertNotIn("ranker", search()[0])

    def test_rewrites_are_search_terms_only(self):
        self.assertEqual(parse("NONE"), ([], []))
        self.assertEqual(
            parse("1. Find values\n2. Match records\n3. pandas.DataFrame.get, invalid();"),
            (["Find values", "Match records"], ["pandas.DataFrame.get"]),
        )

    def test_audit_covers_every_old_miss(self):
        data = json.loads(REPORT.with_name("rank-audit.json").read_text(encoding="utf-8"))
        before = json.loads(REPORT.with_name("ranking-test.json").read_text(encoding="utf-8"))
        for key in ("sha256", "corpus"):
            self.assertEqual(data[key], before[key])
        self.assertEqual([r["prior"] for r in data["rows"]], [r["both"]["result"] for r in before["rows"]])
        self.assertEqual(
            Counter(r["category"] for r in data["rows"]),
            dict(found=148, retrieval=22, ranking=26, abstained=4),
        )
        self.assertEqual(len(data["rows"]), len(load_cases()))
        self.assertTrue(all(not r["pool"] or r["extra_pool"] for r in data["rows"]))

    def test_final_comparison_reproducible_from_positions(self):
        report = json.loads(REPORT.with_name("final-ranking.json").read_text(encoding="utf-8"))
        self.assertEqual(report["sha256"], DIGEST)
        saved = hints(REPORT.with_name("final-questions.json"))
        self.assertEqual(len(saved), 200)
        self.assertEqual(
            report["inputs"], hashlib.sha256(json.dumps(saved, ensure_ascii=False).encode()).hexdigest()
        )
        self.assertEqual(
            report["model"], hashlib.sha256(MODEL.read_text(encoding="utf-8").encode()).hexdigest()
        )
        rows = report["rows"]
        for k, v in summarize(questions(), rows).items():
            self.assertEqual(report[k], v)
        for row in rows:
            if not row["applied"]:
                self.assertEqual(row["baseline"], row["learned"])
            for mode in ("baseline", "learned"):
                self.assertIn(row[mode]["result"], [None, 1, 2, 3, 4, 5])
                self.assertIn(row[mode]["source"], [None, 1, 2, 3])
