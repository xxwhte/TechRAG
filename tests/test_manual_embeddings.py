import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from experiments.manual_embeddings import (
    DIGEST,
    NAMES,
    PROJECT,
    difference,
    fuse_orders,
    quality,
    ranks,
    search,
    targets,
)
from experiments.manual_rerank import keep_three, pools, rescore
from techrag.manuals import BASE
from techrag.search.section_index import index, sections, signature


class EmbeddingTests(unittest.TestCase):
    def test_one_section_per_url(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE articles (url);
                INSERT INTO articles VALUES ('a'), ('b');
                CREATE TABLE fragments (url,title,body,part);
                INSERT INTO fragments VALUES ('b','BB','Second',1),('a','AA','First',1),('a','AA','Extra',2);
            """)
            docs = sections(db)
            self.assertEqual(docs, [("a", "AA. First"), ("b", "BB. Second")])
            self.assertNotEqual(signature(docs), signature(docs[::-1]))
            db.execute("DELETE FROM fragments WHERE url='b'")
            with self.assertRaises(ValueError):
                sections(db)

    @patch("builtins.print")
    def test_checkpoint_restores_url_order(self, _print):
        model = Mock(batch=2)
        model.encode.side_effect = lambda batch: np.eye(3, dtype=np.float32)[[len(t) - 1 for t in batch]]
        texts = ["zzz", "x", "yy"]
        with tempfile.TemporaryDirectory() as tmp, patch("techrag.search.section_index.BLOCK", 2):
            matrix, seconds = index(model, texts, Path(tmp))
            np.testing.assert_array_equal(matrix, np.eye(3)[[2, 0, 1]])
            model.encode.reset_mock()
            again, original = index(model, texts, Path(tmp))
            model.encode.assert_not_called()
            self.assertEqual(seconds, original)
            np.testing.assert_array_equal(matrix, again)
            np.savez(Path(tmp) / "0.npz", vectors=np.zeros((2, 3)), seconds=1)
            with self.assertRaises(ValueError):
                index(model, texts, Path(tmp))

    def test_full_ranking_before_target_match(self):
        urls = [BASE["pandas"] + "#len", BASE["python"] + "#len", BASE["python"] + "#list"]
        case = dict(source="python", anchors=["len"])
        labels = targets(urls, [case])
        model = Mock()
        model.encode.return_value = np.array([[1.0, 0.0]])
        order = search(model, np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), "Длина")
        model.encode.assert_called_once_with(["Длина"], query=True)
        self.assertEqual(order.tolist(), [0, 1, 2])
        self.assertEqual(ranks([order], labels), [2])
        with self.assertRaises(ValueError):
            targets(urls[:1], [case])
        with self.assertRaises(ValueError):
            ranks([], labels)

    def test_metrics_and_fusion(self):
        data = quality([1, 5, 20, 50, 100, None])
        self.assertEqual(data["recall@20"], 0.5)
        self.assertAlmostEqual(data["recall@5"], 1 / 3, places=5)
        self.assertEqual(difference([5, None, 1, 6], [9, 1, 2, 7]), dict(left_only=[1], right_only=[2]))
        self.assertEqual(fuse_orders([1, 2], [3, 2]), [2, 1, 3])
        self.assertEqual(fuse_orders([2, 4, 0], [2, 1]), fuse_orders([2, 1], [2, 4, 0]))

    def test_only_score_members_of_each_pool(self):
        baseline = [[7, 3], []]
        extra = [[3, 5], list(range(22))]
        candidates = pools(baseline, extra)
        self.assertEqual(candidates, [[7, 3, 5], list(range(20))])
        self.assertEqual(rescore(candidates[0], {7: 0.1, 3: 0.1, 5: 1, 9: 2}), [5, 7, 3])
        self.assertEqual(baseline, [[7, 3], []])
        with self.assertRaises(ValueError):
            pools(baseline, extra[:1])

    def test_protect_top_three_and_allow_new_links(self):
        baseline = [1, 2, 3, 4, 5]
        self.assertEqual(keep_three(baseline, [6, 3, 4, 1, 2, 5]), [1, 2, 3, 6, 4, 5])
        self.assertEqual(keep_three([1], [3, 1, 2]), [1, 3, 2])
        self.assertEqual(keep_three([], [3, 1]), [3, 1])


class SavedEmbeddingTests(unittest.TestCase):
    def test_saved_api_counts(self):
        report = json.loads((PROJECT / "docs/reports/manual-api.json").read_text(encoding="utf-8"))
        self.assertEqual(report["sha256"], DIGEST)
        self.assertEqual(len(report["cases"]), 200)
        for mode, stats in report["stats"].items():
            rows = [case[mode] for case in report["cases"]]
            for key, limit in (("result", 5), ("source", 3)):
                self.assertTrue(all(row[key] is None or 1 <= row[key] <= limit for row in rows))
                self.assertEqual(sum(bool(row[key]) for row in rows), stats[f"{key}s_at_{limit}"])
            self.assertEqual(sum(row["reranked"] for row in rows), stats["reranked"])
            self.assertEqual(sum(row["confidence"] == "low" for row in rows), stats["abstained"])

    def test_comparisons_share_corpus_and_match_ranks(self):
        reports = PROJECT / "docs/reports"
        dense = json.loads((reports / "manual-embeddings.json").read_text(encoding="utf-8"))
        rerank = json.loads((reports / "manual-rerank.json").read_text(encoding="utf-8"))
        self.assertEqual(dense["sha256"], DIGEST)
        self.assertEqual(rerank["sha256"], DIGEST)
        self.assertEqual(dense["corpus"], rerank["corpus"])
        baseline = json.loads((reports / "reference-routing.json").read_text(encoding="utf-8"))["ranks"]
        self.assertEqual(rerank["base_ranks"], baseline)
        self.assertEqual(set(rerank["models"]), {"baseline", *NAMES})
        for key, row in dense["models"].items():
            with self.subTest(model=key):
                self.assertEqual(row["quality"], quality(row["ranks"]))
                self.assertEqual(len(row["ranks"]), len(baseline))
                extra = [
                    i
                    for i, (before, after) in enumerate(zip(baseline, row["ranks"], strict=True), 1)
                    if before is None and after is not None and after <= 20
                ]
                self.assertEqual(row["extra_at_20"], extra)
                if key in NAMES:
                    self.assertEqual(row["sections"], dense["sections"])
                    self.assertEqual(row["corpus"], dense["corpus"])
                    self.assertEqual(row["questions"], DIGEST)
        for key, row in rerank["models"].items():
            with self.subTest(pool=key):
                self.assertEqual(row["quality"], quality(row["ranks"]))
                self.assertEqual(row["changes"], difference(baseline, row["ranks"]))
                self.assertEqual(row["blend"], quality(row["blend_ranks"]))
                self.assertEqual(row["protected"], quality(row["protected_ranks"]))
                changes = difference(baseline, row["protected_ranks"])
                self.assertEqual(row["paired"]["wins"], len(changes["right_only"]))
                self.assertEqual(row["paired"]["losses"], len(changes["left_only"]))
                for a, b in zip(baseline, row["protected_ranks"], strict=True):
                    if a is not None and a <= 3:
                        self.assertEqual(b, a)
                expected = sum(r is not None for r in baseline)
                if key != "baseline":
                    self.assertEqual(row["rrf"], quality(row["rrf_ranks"]))
                    expected += len(dense["models"][key]["extra_at_20"])
                self.assertEqual(row["pool_hits"], expected)
                for order in ["ranks", "blend_ranks", "protected_ranks"]:
                    self.assertEqual(sum(r is not None for r in row[order]), expected)
