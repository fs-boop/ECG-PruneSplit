#!/usr/bin/env python3
import math
import unittest

from ecg.feedback_rules import (
    ACCURACY_MIN_PERCENT,
    MACRO_RECALL_MIN,
    fallback_budgets,
    feasible,
    macro_recall_from_confusion,
    stop_state,
    updated_small_gain_count,
)


class FrozenQ82RulesTest(unittest.TestCase):
    def test_both_pass(self):
        self.assertEqual(feasible(ACCURACY_MIN_PERCENT + 1e-12, MACRO_RECALL_MIN), (True, []))

    def test_accuracy_boundary_is_strict(self):
        ok, reasons = feasible(ACCURACY_MIN_PERCENT, 0.99)
        self.assertFalse(ok)
        self.assertIn("accuracy_not_strictly_above_threshold", reasons)

    def test_recall_boundary_is_inclusive(self):
        self.assertTrue(feasible(99.0, 0.82)[0])

    def test_either_failure_rejects(self):
        self.assertFalse(feasible(99.0, 0.819999999999)[0])
        self.assertFalse(feasible(80.0, 0.99)[0])
        ok, reasons = feasible(80.0, 0.1)
        self.assertFalse(ok)
        self.assertEqual(len(reasons), 2)

    def test_nonfinite_rejects(self):
        self.assertFalse(feasible(math.nan, 0.9)[0])

    def test_fallback_rounding_and_dedup(self):
        self.assertEqual(fallback_budgets(5, 99), [5, 3, 2])
        self.assertEqual(fallback_budgets(2, 1), [1])

    def test_stop_or_and_priority(self):
        value = stop_state(
            all_fallbacks_failed=True, consecutive_small_gains=3, attempts=16, epochs=32
        )
        self.assertEqual(
            set(value.reasons), {"S1_ALL_FALLBACKS_FAILED", "S2_PATIENCE", "S3_BUDGET_OR_RESOURCE"}
        )
        self.assertEqual(value.primary_reason, "S3_BUDGET_OR_RESOURCE")

    def test_gain_equality_resets(self):
        self.assertEqual(updated_small_gain_count(2, 0.005), 0)
        self.assertEqual(updated_small_gain_count(2, 0.004999), 3)

    def test_macro_recall(self):
        matrix = [[8, 2, 0, 0], [0, 9, 1, 0], [0, 0, 10, 0], [0, 0, 2, 8]]
        self.assertAlmostEqual(macro_recall_from_confusion(matrix), 0.875)


if __name__ == "__main__":
    unittest.main(verbosity=2)
