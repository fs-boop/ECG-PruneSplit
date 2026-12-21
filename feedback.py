"""Generate a fresh candidate table from independent Step1 feedback branches."""

import argparse
import csv
from copy import deepcopy
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ecg.allocation import (
    CUTS,
    ProfileScaledCost,
    allocate,
    candidate_dependency_groups,
    root_group,
)
from ecg.data import PTBData
from ecg.feedback_rules import fallback_budgets, feasible, stop_state, updated_small_gain_count
from ecg.importance import diagnosis_taylor
from ecg.labels import DiagnosisDataset
from ecg.model import load_checkpoint, profile_cpu, save_checkpoint, split_model
from evaluate import assess
from replay import REFERENCE
from train import fit, seed_stage


@torch.inference_mode()
def macs(model, cut):
    edge, cloud = split_model(model, cut)
    counts = []

    def count(module, inputs, output):
        width = (
            module.in_channels // module.groups * module.kernel_size[0]
            if isinstance(module, nn.Conv1d)
            else module.in_features
        )
        counts.append(output.numel() * width)

    hooks = [
        m.register_forward_hook(count)
        for m in model.modules()
        if isinstance(m, (nn.Conv1d, nn.Linear))
    ]
    try:
        z = edge(torch.zeros(1, model.in_channels, model.seq_len))
        pre = sum(counts)
        cloud(z)
        return pre, sum(counts) - pre
    finally:
        for hook in hooks:
            hook.remove()


def archive(model, cut, key, val, out):
    cpu = deepcopy(model).cpu().eval()
    pre, post = macs(cpu, cut)
    row = dict(model_id=key, prefix_macs=pre, suffix_macs=post, **assess(cpu, cut, val))
    path = out / "candidates.csv"
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not f.tell():
            writer.writeheader()
        writer.writerow(row)
    return row


def branch(parent, cut, train, rank, val, estimator, out):
    root = root_group(cut)
    width = parent.group_sizes[root]
    minimum = math.ceil(0.01 * width)
    initial = math.ceil(width / 16)
    before = estimator.estimate(deepcopy(parent).cpu(), cut)["total_ms_hat"]
    archive(parent, cut, f"Bfb_{cut}_R0", val, out)
    attempts = epochs = small = 0
    decision = 1
    failed = False
    while True:
        budgets = fallback_budgets(initial, parent.group_sizes[root] - minimum)
        state = stop_state(
            all_fallbacks_failed=failed,
            consecutive_small_gains=small,
            attempts=attempts,
            epochs=epochs,
            resource_or_structure_stop=not budgets,
        )
        if state.primary_reason:
            print(cut, state.primary_reason, flush=True)
            return state
        groups = candidate_dependency_groups(parent, cut)
        risk = diagnosis_taylor(parent, rank, groups, lam=0.2, rho=0.5)
        failed = True
        for retry, budget in enumerate(budgets):
            if stop_state(
                all_fallbacks_failed=False,
                consecutive_small_gains=small,
                attempts=attempts,
                epochs=epochs,
            ).primary_reason:
                break
            attempts += 1
            key = f"B_{cut}_D{decision:02d}_R{retry}_A{attempts:02d}"
            seed = seed_stage(key)
            child, plan = allocate(parent, cut, risk, estimator, budget)
            after = plan["after"]["total_ms_hat"]
            accepted = False
            log = dict(
                model_id=key,
                budget=budget,
                before_ms=before,
                after_ms=after,
                deleted=[s["root_original_id"] for s in plan["selections"]],
            )
            if plan["selected_root_channels"]:
                for _ in fit(child, train, 2, 1e-4, order_seed=seed):
                    epochs += 1
                row = archive(child, cut, key, val, out)
                ok, reasons = feasible(100 * row["accuracy"], row["macro_recall"])
                accepted = ok and after < before
                log.update(gate_failures=reasons)
                save_checkpoint(out / (key + ".pt"), child, dict(model_id=key, accepted=accepted))
            log.update(accepted=accepted, epochs=epochs)
            with (out / "attempts.jsonl").open("a") as f:
                f.write(json.dumps(log) + "\n")
            print(json.dumps(log), flush=True)
            if accepted:
                small = updated_small_gain_count(small, (before - after) / before)
                parent, before = child, after
                decision += 1
                failed = False
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/feedback"))
    parser.add_argument(
        "--step1", type=Path, help="New Step1 checkpoint. Defaults to the archived root."
    )
    parser.add_argument("--cuts", choices=CUTS, nargs="+", default=CUTS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if len(set(args.cuts)) != len(args.cuts):
        parser.error("Duplicate cut")
    torch.set_num_threads(4)
    train = PTBData(args.data, "train")
    meta = Path(train.manifest["source_root"]) / "ptbxl_database.csv"
    rank = DataLoader(DiagnosisDataset(train, meta), batch_size=32)
    val = DataLoader(PTBData(args.data, "val"), batch_size=1)
    step1, _ = load_checkpoint(args.step1 or REFERENCE / "weights/Step1.pt")
    profile = (
        profile_cpu(step1, 10, 50)
        if args.step1
        else json.loads((REFERENCE / "step1_profile.json").read_text())
    )
    estimator = ProfileScaledCost(step1, profile)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "profile.json").write_text(json.dumps(profile, indent=2))
    for cut in args.cuts:
        branch(deepcopy(step1).to(args.device), cut, train, rank, val, estimator, args.out)


if __name__ == "__main__":
    main()
