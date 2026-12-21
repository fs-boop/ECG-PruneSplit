"""Exact two-level selection on validation aggregates. Standard library only."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from ecg.feedback_rules import ACCURACY_MIN_FRACTION, MACRO_RECALL_MIN

REFERENCE = Path(__file__).resolve().parent / "reference"
STATS = ("median", "mean", "p95")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def score(row, rate, gamma, stat):
    """All component times are in ms. Rate is in decimal bytes per second."""
    if not math.isfinite(rate) or rate <= 0 or not math.isfinite(gamma) or gamma < 0:
        raise ValueError("Expected positive rate and nonnegative gamma")
    if stat not in STATS:
        raise ValueError("Unknown frame statistic")
    pre, enc, dec, post, size = (
        float(row[k])
        for k in ("t_pre_ref_ms", "t_enc_ref_ms", "t_dec_ref_ms", "t_post_ref_ms", stat)
    )
    if any(not math.isfinite(v) or v < 0 for v in (pre, enc, dec, post, size)):
        raise ValueError("Invalid timing or frame size")
    return gamma * (pre + enc) + 1000 * size / rate + dec + post


def pick(items, stat):
    best = min(t for t, row in items)
    return min(
        ((t, row) for t, row in items if t <= best + 1e-9),
        key=lambda x: (float(x[1][stat]), int(x[1]["prefix_macs"]), x[1]["model_id"]),
    )


def select(rows, rate, gamma, stat):
    groups = defaultdict(list)
    for row in rows:
        if (
            ACCURACY_MIN_FRACTION < float(row["accuracy"]) <= 1
            and MACRO_RECALL_MIN <= float(row["macro_recall"]) <= 1
        ):
            groups[row["cut"]].append((score(row, rate, gamma, stat), row))
    if not groups:
        raise ValueError("No candidate passes both validation thresholds")
    winners = {cut: pick(group, stat) for cut, group in groups.items()}
    result = pick(winners.values(), stat)
    flat = pick([item for group in groups.values() for item in group], stat)
    if result[1]["model_id"] != flat[1]["model_id"]:
        raise ArithmeticError("Two-level and exhaustive search disagree within tie tolerance")
    return result, winners


def verify(rows):
    from ecg.audit import verify_feedback

    verify_feedback(
        rows, read_rows(REFERENCE / "attempts.csv"), read_rows(REFERENCE / "branches.csv")
    )
    cases = read_rows(REFERENCE / "expected.csv")
    if len(cases) != 27 or len(rows) != 243 or len({r["model_id"] for r in rows}) != 243:
        raise ValueError("Incomplete reference tables")
    for case in cases:
        (ms, row), winners = select(rows, float(case["rate"]), float(case["gamma"]), case["stat"])
        if (
            len(winners) != 17
            or row["model_id"] != case["model_id"]
            or abs(ms - float(case["latency_ms"])) > 1e-9
        ):
            raise AssertionError(f"Mismatch at {case['scenario']}: {ms}, {row['model_id']}")
        print(f"{case['scenario']}  {row['model_id']:24} {ms:10.6f} ms")
    print("Verified 27/27 scenarios against the archived winners and direct enumeration.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=REFERENCE / "candidates.csv")
    parser.add_argument("--verify", action="store_true", help="Check the complete archived grid")
    parser.add_argument("--rate", type=float, default=137500, help="Upload rate in B/s")
    parser.add_argument("--gamma", type=float, default=5, help="Edge time multiplier")
    parser.add_argument("--stat", choices=STATS, default="median")
    parser.add_argument("--branches", action="store_true")
    args = parser.parse_args()
    rows = read_rows(args.candidates)
    if args.verify:
        verify(rows)
    else:
        (ms, row), winners = select(rows, args.rate, args.gamma, args.stat)
        if args.branches:
            for cut, (time, item) in winners.items():
                print(f"{cut:8} {item['model_id']:24} {time:10.6f} ms")
        print(
            f"{row['model_id']}  predicted={ms:.6f} ms  frame={row[args.stat]} B  "
            f"accuracy={float(row['accuracy']):.6f}  macro_recall={float(row['macro_recall']):.6f}"
        )
