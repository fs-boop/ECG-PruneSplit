#!/usr/bin/env python3
"""Frozen EXP03 V0.5-Q82 feasibility and feedback-stop semantics."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

# Candidate generation (H). The archived reference accuracy minus four
# percentage points is a strict cutoff. Keep these names for existing callers.
ACCURACY_MIN_FRACTION = 0.8904556354916068
ACCURACY_MIN_PERCENT = 100.0 * ACCURACY_MIN_FRACTION
MACRO_RECALL_MIN = 0.82

# Final deployment selection (Q). Both inputs are fractions, both bounds inclusive.
DEPLOYMENT_ACCURACY_MIN = 0.90
DEPLOYMENT_MACRO_RECALL_MIN = 0.82

GAIN_MIN = 0.005
PATIENCE = 3
MAX_ATTEMPTS = 16
MAX_EPOCHS = 32


def deployment_eligible(accuracy: float, macro_recall: float) -> bool:
    """Check validation fractions for final selection, including the endpoints."""
    return (
        DEPLOYMENT_ACCURACY_MIN <= accuracy <= 1.0
        and DEPLOYMENT_MACRO_RECALL_MIN <= macro_recall <= 1.0
    )


def feasible(accuracy_percent: float, macro_recall: float) -> tuple[bool, list[str]]:
    """Generation metrics only. The caller also checks the strict cost decrease."""
    if not (math.isfinite(accuracy_percent) and math.isfinite(macro_recall)):
        return False, ["nonfinite_metric"]
    failures: list[str] = []
    if not accuracy_percent > ACCURACY_MIN_PERCENT:
        failures.append("accuracy_not_strictly_above_threshold")
    if not macro_recall >= MACRO_RECALL_MIN:
        failures.append("macro_recall_below_threshold")
    return not failures, failures


def fallback_budgets(initial_budget: int, remaining_capacity: int) -> list[int]:
    """V0.5 b0, ceil(b0/2), ceil(b0/4), clipped and deduplicated."""
    if not isinstance(initial_budget, int) or initial_budget < 1:
        raise ValueError("initial_budget must be a positive integer")
    if not isinstance(remaining_capacity, int) or remaining_capacity < 0:
        raise ValueError("remaining_capacity must be a nonnegative integer")
    result: list[int] = []
    for divisor in (1, 2, 4):
        budget = min(remaining_capacity, math.ceil(initial_budget / divisor))
        if budget > 0 and budget not in result:
            result.append(budget)
    return result


@dataclass(frozen=True)
class StopState:
    reasons: tuple[str, ...]
    primary_reason: str | None


def stop_state(
    *,
    all_fallbacks_failed: bool,
    consecutive_small_gains: int,
    attempts: int,
    epochs: int,
    resource_or_structure_stop: bool = False,
) -> StopState:
    """Evaluate S1/S2/S3 simultaneously; primary priority is S3>S1>S2."""
    if min(consecutive_small_gains, attempts, epochs) < 0:
        raise ValueError("stop counters cannot be negative")
    reasons: list[str] = []
    if all_fallbacks_failed:
        reasons.append("S1_ALL_FALLBACKS_FAILED")
    if consecutive_small_gains >= PATIENCE:
        reasons.append("S2_PATIENCE")
    if attempts >= MAX_ATTEMPTS or epochs >= MAX_EPOCHS or resource_or_structure_stop:
        reasons.append("S3_BUDGET_OR_RESOURCE")
    priority = ("S3_BUDGET_OR_RESOURCE", "S1_ALL_FALLBACKS_FAILED", "S2_PATIENCE")
    primary = next((value for value in priority if value in reasons), None)
    return StopState(tuple(reasons), primary)


def updated_small_gain_count(previous: int, relative_gain: float) -> int:
    """Exactly 0.5% resets patience; only strictly smaller gains increment it."""
    if previous < 0 or not math.isfinite(relative_gain):
        raise ValueError("invalid patience input")
    return previous + 1 if relative_gain < GAIN_MIN else 0


def macro_recall_from_confusion(confusion: Iterable[Iterable[int]]) -> float:
    rows = [list(row) for row in confusion]
    if len(rows) != 4 or any(len(row) != 4 for row in rows):
        raise ValueError("expected a 4x4 confusion matrix")
    recalls = []
    for index, row in enumerate(rows):
        support = sum(row)
        if support <= 0:
            raise ValueError("every class must occur in validation")
        recalls.append(row[index] / support)
    return sum(recalls) / 4.0
