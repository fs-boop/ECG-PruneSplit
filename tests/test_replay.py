"""Selection rules and archive checks. No ML dependencies required."""

import math
import unittest

from ecg.feedback_rules import deployment_eligible, feasible
from replay import REFERENCE, read_rows, select


class SelectionTests(unittest.TestCase):
    def test_generation_and_selection_are_separate(self):
        self.assertTrue(feasible(89.5, 0.82)[0])  # accuracy in percent
        self.assertFalse(deployment_eligible(0.895, 0.82))
        self.assertTrue(deployment_eligible(0.90, 0.82))
        self.assertFalse(deployment_eligible(math.nextafter(0.90, 0.0), 0.82))
        self.assertFalse(deployment_eligible(0.90, math.nextafter(0.82, 0.0)))

    def test_invalid_fractions(self):
        for value in (math.nan, math.inf, -math.inf, -0.1, 1.01, 90.0):
            with self.subTest(value=value):
                self.assertFalse(deployment_eligible(value, 0.90))
                self.assertFalse(deployment_eligible(0.90, value))

    def test_replay_excludes_faster_candidate_below_accuracy_floor(self):
        row = dict(read_rows(REFERENCE / "candidates.csv")[0], accuracy=0.90, macro_recall=0.82)
        faster = dict(row, model_id="below_floor", accuracy=0.895, median=1)
        (_, best), _ = select([faster, row], 137500, 5, "median")
        self.assertEqual(best["model_id"], row["model_id"])
        with self.assertRaises(ValueError):
            select([faster], 137500, 5, "median")

    def test_archive_and_post_hoc_recall_sensitivity(self):
        pool = read_rows(REFERENCE / "candidates.csv")
        eligible = [r for r in pool if deployment_eligible(float(r["accuracy"]), float(r["macro_recall"]))]
        self.assertEqual((len(pool), len(eligible)), (243, 236))
        stricter = [r for r in eligible if float(r["macro_recall"]) >= 0.83]
        self.assertEqual(len(stricter), 228)
        (ms, best), _ = select(stricter, 137500, 5, "median")
        self.assertEqual(best["cut"], "Block05")
        self.assertAlmostEqual(ms, 35.789137441, places=8)
