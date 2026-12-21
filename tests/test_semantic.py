import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from experiments.paraphrases import PARA, REPORTS, baseline, restore, summary
from experiments.uncertainty import bootstrap
from techrag.search.bge import (
    CANDIDATES,
    DIM,
    PRIOR_WEIGHT,
    WIDTH,
    ArticleSearch,
    index_id,
    load_index,
    standardize,
)


class SemanticTests(unittest.TestCase):
    def setUp(self):
        rows = [
            dict(title=url, url=url, part=part, body=str(part))
            for url, part in [("a", 1), ("a", 2), ("b", 1), ("c", 1)]
        ]
        self.search = ArticleSearch(rows, np.array([0, 2, 3]), np.eye(3))
        self.search.encoder = Mock()
        self.search.encoder.encode.return_value = np.array([[0.7, 0.2, 0.1]])
        self.cos = np.array([0.1, 0.8, 0.4, 0.3])

    def test_best_fragment_and_filter_before_limit(self):
        hits = self.search.candidates("query", self.cos, 3)
        self.assertEqual([(h["url"], h["part"]) for h in hits], [("a", 2), ("b", 1), ("c", 1)])
        self.assertEqual(self.search.candidates("query", self.cos, 1, {"c"}), hits[-1:])
        self.assertEqual(self.search.candidates("query", self.cos, 1, set()), [])
        self.assertNotIn("score", self.search.rows[1])

    def test_empty_and_constant_scores(self):
        self.assertEqual(self.search.rescore("x", []), [])
        for values in ([], [1], [2, 2, 2]):
            np.testing.assert_array_equal(standardize(values), np.zeros(len(values)))

    def test_cross_encoder_keeps_positions_and_inputs(self):
        self.search.cross = Mock()
        self.search.can_rerank = True
        self.search.cross.score.side_effect = [np.array([-5.0, 5.0, 1.0]), np.array([-3.0])]
        hits = self.search.candidates("query", self.cos, 3)
        ranked = self.search.rescore("query", hits)
        self.assertEqual(ranked[0]["hybrid_rank"], 2)
        self.assertEqual(ranked[0]["url"], "b")
        self.assertNotIn("hybrid_rank", hits[0])
        self.assertTrue(all(np.isfinite(h["score"]) for h in ranked))

    def test_stale_index_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "test.npz"
            vectors = np.eye(2, DIM, dtype=np.float32)
            np.savez(cache, key=index_id("key", WIDTH), vectors=vectors)
            np.testing.assert_array_equal(load_index(cache, "key", 2, WIDTH), vectors)
            self.assertIsNone(load_index(cache, "changed", 2, WIDTH))
            self.assertIsNone(load_index(cache, "key", 2, WIDTH + 1))
            with self.assertRaises(ValueError):
                load_index(cache, "key", 3, WIDTH)

    def test_return_opening_when_it_matches_better(self):
        self.search.cross = Mock()
        self.search.can_rerank = True
        self.search.cross.score.side_effect = [np.array([-2.0]), np.array([3.0])]
        hits = self.search.candidates("query", self.cos, 1)
        self.assertEqual(hits[0]["part"], 2)
        (hit,) = self.search.rescore("query", hits)
        self.assertEqual(hit["part"], 1)
        self.assertEqual(hit["body"], "1")
        self.assertEqual(hit["score"], 0.0)

    def test_opening_is_not_scored_twice(self):
        self.search.cross = Mock()
        self.search.can_rerank = True
        self.search.cross.score.return_value = np.array([2.0])
        pool = self.search.candidates("query", self.cos, 1, {"c"})
        self.search.rescore("query", pool)
        self.search.cross.score.assert_called_once_with("query", pool)


class SemanticReportTests(unittest.TestCase):
    def test_resume_only_for_matching_question_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            questions = [{"query": "a", "target": "url1"}, {"query": "b", "target": "url2"}]
            config = ["key", 192, 32, 0.5, True]
            self.assertEqual(restore(path, config, questions), [])
            partial = [dict(**questions[0], ranks={"dual": 1})]
            path.write_text(json.dumps({"config": config, "cases": partial}), encoding="utf-8")
            self.assertEqual(restore(path, config, questions), partial)
            for other, rows in [(["stale"], questions), (config, questions[::-1]), (config, [])]:
                with self.assertRaises(ValueError):
                    restore(path, other, rows)

    def test_paired_evaluation(self):
        ref = json.loads((REPORTS / "paraphrases.json").read_text(encoding="utf-8"))
        rows = ref["cases"]
        self.assertEqual((len(rows), ref["articles"], ref["chunks"]), (250, 10000, 49461))
        old = baseline(rows, ref["index"], ref["chunks"])
        for row in rows:
            self.assertEqual(old[row["group"], row["query"], row["target"]], row["ranks"]["minilm"])
            urls = [item["url"] for item in row["top5"]]
            self.assertEqual(len(set(urls)), 5)
            pos = row["ranks"]["bge_rerank"]
            self.assertEqual(bool(pos and pos <= 5), row["target"] in urls)
            if pos and pos <= 5:
                self.assertEqual(urls[pos - 1], row["target"])
        self.assertEqual(summary(rows), ref["summary"])
        para = [r for r in rows if r["group"] == PARA]
        self.assertEqual(bootstrap(para, "minilm", "bge_rerank"), ref["paired"])
        self.assertEqual(ref["summary"]["para_test"]["bge_rerank"]["n"], 25)

    def test_selection_matches_implementation(self):
        grid = json.loads((REPORTS / "tune-semantic.json").read_text(encoding="utf-8"))
        self.assertEqual(len(grid), 48)
        self.assertTrue(all(item["n"] == 100 for item in grid))
        self.assertEqual(grid[0]["recall@5"], max(item["recall@5"] for item in grid))
        self.assertEqual(
            (grid[0]["limit"], grid[0]["aggregation"], grid[0]["weight"]),
            (CANDIDATES, "mean", PRIOR_WEIGHT),
        )
