"""Reconstruct each feedback decision from archived costs and validation scores."""

import math
from .feedback_rules import (
    deployment_eligible, fallback_budgets, feasible, stop_state, updated_small_gain_count,
)


def verify_screens(rows, attempts):
    """Audit this frozen archive only. New runs may yield different candidate sets."""
    by_id = {r["model_id"]: r for r in rows}
    eligible = set()
    generation_metrics = set()
    for key, row in by_id.items():
        acc, recall = float(row["accuracy"]), float(row["macro_recall"])
        if deployment_eligible(acc, recall):
            eligible.add(key)
        if feasible(acc * 100, recall)[0]:
            generation_metrics.add(key)
    if len(eligible) != 236 or eligible != generation_metrics:
        raise ValueError("Generation and deployment screens disagree on the reference archive")
    for step in attempts:
        key = step["attempt_id"]
        row = by_id[key]
        audit_pass = (
            float(row["accuracy"]) > 0.90
            and float(row["macro_recall"]) >= 0.82
            and float(step["t_gen_after_ms"]) < float(step["t_gen_before_ms"])
        )
        if audit_pass != (step["accepted"] == "True"):
            raise ValueError(f"Retrospective screen differs from the recorded decision at {key}")
    print(f"Deployment: {len(eligible)}/{len(rows)} eligible (accuracy >= 90%, macro recall >= 82%).")
    print(f"Retrospective audit: {len(attempts)} decisions agree with the strict 90% screen.")


def verify_feedback(rows, attempts, branches):
    by_id = {r["model_id"]: r for r in rows}
    if len(attempts) != 226 or len({b["cut"] for b in branches}) != 17:
        raise ValueError("Incomplete feedback archive")
    accepted = 0
    for branch in branches:
        cut = branch["cut"]
        history = [r for r in attempts if r["cut"] == cut]
        first = history[0]
        width = int(first["remaining_root_channels"]) + int(first["actual_deleted_channels"])
        initial = math.ceil(width / 16)
        minimum = math.ceil(width * 0.01)
        parent = float(first["t_gen_before_ms"])
        n = epochs = small = retry = 0
        state = None
        for index, step in enumerate(history, 1):
            budgets = fallback_budgets(initial, width - minimum)
            key = f"B_{cut}_D{n+1:02d}_R{retry}_A{index:02d}"
            if (
                step["attempt_id"] != key
                or int(step["step_budget"]) != budgets[retry]
                or int(step["feedback_decision_id"]) != n + 1
                or int(step["retry_index"]) != retry
                or int(step["remaining_root_channels"])
                != width - int(step["actual_deleted_channels"])
                or not math.isclose(float(step["t_gen_before_ms"]), parent, rel_tol=1e-12)
                or (state and state.primary_reason)
            ):
                raise ValueError(f"Inconsistent branch history at {key}")
            result = by_id[key]
            ok, _ = feasible(100 * float(result["accuracy"]), float(result["macro_recall"]))
            after = float(step["t_gen_after_ms"])
            passed = ok and after < parent
            if passed != (step["accepted"] == "True"):
                raise ValueError(f"Decision mismatch at {key}")
            epochs += int(step["train_epochs"])
            if passed:
                small = updated_small_gain_count(small, (parent - after) / parent)
                parent = after
                width = int(step["remaining_root_channels"])
                n += 1
                retry = 0
            else:
                retry += 1
            state = stop_state(
                all_fallbacks_failed=retry == len(budgets),
                consecutive_small_gains=small,
                attempts=index,
                epochs=epochs,
                resource_or_structure_stop=width <= minimum,
            )
        if (
            n != int(branch["accepted_rounds"])
            or len(history) != int(branch["attempts"])
            or epochs != int(branch["finetune_epochs"])
            or state.primary_reason != branch["stop_primary"]
        ):
            raise ValueError(f"Stop mismatch at {cut}")
        accepted += n
    print(
        f"Verified {len(attempts)} feedback attempts: {accepted} accepted, {len(attempts)-accepted} rolled back."
    )
