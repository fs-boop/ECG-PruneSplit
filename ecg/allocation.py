"""Greedy structural dependency-group allocation using risk AND latency benefit.

Measured CPU stage times anchor an explicitly labeled operation-scaled predictor.
Every candidate is physically built by the structured pruner, then forwarded to
count its actual shape/operations/bytes. No claimed device/network measurements.
"""

from copy import deepcopy
import math
import torch
from torch import nn
from ecg.model import ChannelMap, split_model
from ecg.pruning import prune_channels
from .importance import channel_ids


CUTS = ["Stem"] + ["Block%02d" % i for i in range(1, 17)]


def root_group(cut):
    if cut not in CUTS:
        raise ValueError("Scheme B requires a compressible single-tensor boundary")
    return "Stem" if cut == "Stem" else cut + ".output"


def dependency_plan(model, cut, index, policy="identity_chain"):
    """One root channel plus its identity-linked successor outputs.

    identity_chain is an explicit B allocation policy, NOT a mandatory equality
    constraint: A's ChannelMap also supports cutting just the root (minimal).
    Follow an original channel ID until absent, projection, or a one-channel
    output. This yields unequal group footprints on an irregular Step1 network.
    Hidden channels are not added: they need not affect this cut's payload.
    """
    if policy not in ("identity_chain", "minimal"):
        raise ValueError("Unknown dependency group policy")
    root = root_group(cut)
    ids = channel_ids(model, root)
    if not isinstance(index, int) or not 0 <= index < len(ids) or len(ids) <= 1:
        raise ValueError("Illegal root channel")
    plan = {root: [index]}
    if policy == "minimal":
        return plan
    original_id = ids[index]
    next_block = 0 if root == "Stem" else int(root[5:7])
    for offset in range(next_block, 16):
        block = model.cfg["blocks"][offset]
        if (
            block["projection"]
            or original_id not in block["output_ids"]
            or len(block["output_ids"]) <= 1
        ):
            break
        plan["Block%02d.output" % (offset + 1)] = [block["output_ids"].index(original_id)]
    return plan


def candidate_dependency_groups(model, cut, policy="identity_chain"):
    """Describe every currently legal root-channel dependency group."""
    root = root_group(cut)
    if model.group_sizes[root] <= 1:
        return []
    rows = []
    for index, root_id in enumerate(channel_ids(model, root)):
        plan = dependency_plan(model, cut, index, policy)
        original_ids = {
            name: [channel_ids(model, name)[position] for position in positions]
            for name, positions in plan.items()
        }
        rows.append(
            {
                "key": str(root_id),
                "root_original_id": root_id,
                "plan_current_indices": plan,
                "plan_original_ids": original_ids,
                "dependency_policy": policy,
            }
        )
    return rows


def measure_structure(model):
    """Count primitive arithmetic/gather proxy work on actual batch-one tensors.

    Dense Conv/Linear: 2 operations per MAC; BN:4, ReLU:1 per output;
    pooling: kernel/input reductions; merge:1; ChannelMap gather+multiply:2.
    This is an operations proxy, NOT a latency measurement or FLOPs guarantee.
    """
    reference = next(model.parameters())
    if reference.device.type != "cpu":
        raise ValueError("Cost predictor uses CPU model copies")
    modes = {m: m.training for m in model.modules()}
    current, operations, handles = [None], {}, []

    def count(name):
        def hook(module, inputs, output):
            n = output.numel()
            if isinstance(module, nn.Conv1d):
                work = n * (
                    2 * (module.in_channels // module.groups) * module.kernel_size[0]
                    + int(module.bias is not None)
                )
            elif isinstance(module, nn.Linear):
                work = n * (2 * module.in_features + int(module.bias is not None))
            elif isinstance(module, nn.BatchNorm1d):
                work = 4 * n
            elif isinstance(module, nn.ReLU):
                work = n
            elif isinstance(module, nn.MaxPool1d):
                work = n * module.kernel_size
            elif isinstance(module, nn.AdaptiveAvgPool1d):
                work = inputs[0].numel() + n
            elif isinstance(module, ChannelMap):
                work = 0 if module.is_identity else 2 * n
            elif name.endswith(".merge"):
                work = n
            else:
                return
            operations[current[0]] += int(work)

        return hook

    stages = []
    try:
        model.eval()
        for name, module in model.named_modules():
            if isinstance(
                module,
                (
                    nn.Conv1d,
                    nn.Linear,
                    nn.BatchNorm1d,
                    nn.ReLU,
                    nn.MaxPool1d,
                    nn.AdaptiveAvgPool1d,
                    ChannelMap,
                ),
            ) or name.endswith(".merge"):
                handles.append(module.register_forward_hook(count(name)))
        with torch.inference_mode():
            x = torch.zeros(1, model.in_channels, model.seq_len, dtype=reference.dtype)
            input_bytes = x.numel() * x.element_size()
            for name, stage in model.stages.items():
                current[0] = name
                operations[name] = 0
                x = stage(x)
                stages.append(
                    {
                        "name": name,
                        "shape": list(x.shape),
                        "bytes": x.numel() * x.element_size(),
                        "ops": operations[name],
                    }
                )
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite candidate forward")
    finally:
        for handle in handles:
            handle.remove()
        for module, mode in modes.items():
            module.training = mode
    return {
        "stages": stages,
        "input_bytes": input_bytes,
        "dtype": str(reference.dtype),
        "parameters": sum(p.numel() for p in model.parameters()),
    }


class ProfileScaledCost:
    """Step1 CPU measurements * actual after/before per-stage operation ratio."""

    kind = "measured_step1_cpu_anchor_with_operation_scaled_latency_proxy"

    def __init__(self, step1, anchor_profile, rate_kBps=137.5, gamma=5.0, overhead_ms=0.0):
        if (
            not math.isfinite(rate_kBps)
            or rate_kBps <= 0
            or not math.isfinite(gamma)
            or gamma < 0
            or not math.isfinite(overhead_ms)
            or overhead_ms < 0
        ):
            raise ValueError("Invalid bandwidth, device/server ratio, or overhead")
        self.rate, self.gamma, self.overhead = rate_kBps, gamma, overhead_ms
        self.anchor = measure_structure(step1)
        if anchor_profile.get("batch_size") != 1 or anchor_profile.get("device") != "cpu":
            raise ValueError("Expected batch-one CPU profile")
        if anchor_profile.get("dtype") != self.anchor["dtype"]:
            raise ValueError("Profile dtype differs from checkpoint")
        if len(anchor_profile["stages"]) != len(self.anchor["stages"]):
            raise ValueError("Profile stage topology mismatch")
        self.times = {}
        for stage, recorded in zip(self.anchor["stages"], anchor_profile["stages"]):
            if any(stage[k] != recorded[k] for k in ["name", "shape", "bytes"]):
                raise ValueError("Profile does not match selected Step1 structure")
            if (
                stage["ops"] <= 0
                or not math.isfinite(recorded["time_ms"])
                or recorded["time_ms"] < 0
            ):
                raise ValueError("Invalid measured anchor")
            self.times[stage["name"]] = recorded["time_ms"]
        self.anchor_ops = {s["name"]: s["ops"] for s in self.anchor["stages"]}

    def estimate(self, model, cut):
        root_group(cut)
        structure = measure_structure(model)
        prefix = suffix = 0.0
        reached, payload = False, None
        for stage in structure["stages"]:
            estimate = self.times[stage["name"]] * stage["ops"] / self.anchor_ops[stage["name"]]
            if reached:
                suffix += estimate
            else:
                prefix += estimate
            if stage["name"] == cut:
                reached, payload = True, stage["bytes"]
        if payload is None:
            raise ValueError("Missing cut in model")
        return {
            "kind": self.kind,
            "cut": cut,
            "rate_kBps": self.rate,
            "gamma": self.gamma,
            "overhead_ms_hat": self.overhead,
            "payload_format": "raw_contiguous_tensor_no_codec_no_transport_header",
            "dtype": structure["dtype"],
            "payload_bytes": payload,
            "device_ms_hat": self.gamma * prefix,
            "server_ms_hat": suffix,
            "transmission_ms_hat": payload / self.rate,
            "total_ms_hat": self.gamma * prefix + suffix + payload / self.rate + self.overhead,
            "operations": {s["name"]: s["ops"] for s in structure["stages"]},
            "parameters": structure["parameters"],
        }


def utility(risk, before, after, epsilon=1e-12):
    if not math.isfinite(risk) or risk < 0 or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Invalid risk or epsilon")
    if after["payload_bytes"] >= before["payload_bytes"]:
        raise ValueError("A candidate must actually shrink this cut payload")
    parts = {
        key: before[key] - after[key]
        for key in ["device_ms_hat", "server_ms_hat", "transmission_ms_hat", "overhead_ms_hat"]
    }
    delta = sum(parts.values())
    if not all(math.isfinite(v) for v in parts.values()):
        raise ValueError("Nonfinite latency estimate")
    return {
        "risk_proxy": risk,
        "delta_device_ms_hat": parts["device_ms_hat"],
        "delta_server_ms_hat": parts["server_ms_hat"],
        "delta_transmission_ms_hat": parts["transmission_ms_hat"],
        "delta_overhead_ms_hat": parts["overhead_ms_hat"],
        "delta_total_ms_hat": delta,
        "utility": max(0.0, delta) / (risk + epsilon),
        "bytes_saved": before["payload_bytes"] - after["payload_bytes"],
    }


def group_risk(model, plan, importance, root_original_id):
    original_ids = {}
    for name, indices in plan.items():
        ids = channel_ids(model, name)
        original_ids[name] = [ids[index] for index in indices]
    record = importance["candidate_groups"].get(str(root_original_id))
    if record is None or record["plan_original_ids"] != original_ids:
        raise ValueError("Importance has stale/unmatched dependency group")
    risk = record["diagnosis"]
    if not math.isfinite(risk) or risk < 0:
        raise ValueError("Invalid dependency-group risk")
    return risk, original_ids


def allocate(
    model,
    cut,
    importance,
    estimator,
    count,
    policy="identity_chain",
    epsilon=1e-12,
    min_gain_ms=0.0,
):
    """Sequential greedy allocation; recompute costs/dependencies after each choice.

    Saliency is held fixed within this round by ORIGINAL IDs; re-evaluated after
    each fine-tuning round. Each marginal trial calls the existing real pruner.
    Equal-shape/cost groups can legitimately tie; never fabricate a benefit.
    """
    if not isinstance(count, int) or count < 0 or not math.isfinite(min_gain_ms) or min_gain_ms < 0:
        raise ValueError("Invalid allocation budget")
    source_device = next(model.parameters()).device
    working = deepcopy(model).cpu().eval()
    root = root_group(cut)
    initial = estimator.estimate(working, cut)
    selections, trials = [], []
    for slot in range(count):
        if working.group_sizes[root] <= 1:
            break
        before = estimator.estimate(working, cut)
        best = None
        for index in range(working.group_sizes[root]):
            plan = dependency_plan(working, cut, index, policy)
            candidate = prune_channels(working, plan)
            after = estimator.estimate(candidate, cut)
            root_original_id = channel_ids(working, root)[index]
            risk, ids = group_risk(working, plan, importance, root_original_id)
            result = utility(risk, before, after, epsilon)
            row = {
                "slot": slot,
                "root_original_id": root_original_id,
                "plan_current_indices": plan,
                "plan_original_ids": ids,
                "dependency_policy": policy,
                "before": before,
                "after": after,
                **result,
                "eligible": result["delta_total_ms_hat"] > min_gain_ms,
            }
            trials.append(row)
            key = (row["utility"], -risk, -row["root_original_id"])
            if row["eligible"] and (best is None or key > best[0]):
                best = (key, row, candidate)
        if best is None:
            break
        selections.append(best[1])
        working = best[2]
    # Functional guard: selected model's split and whole-network outputs coincide.
    with torch.inference_mode():
        x = torch.zeros(
            1, working.in_channels, working.seq_len, dtype=next(working.parameters()).dtype
        )
        prefix, tail = split_model(working, cut)
        if not torch.allclose(working(x), tail(prefix(x)), rtol=1e-5, atol=1e-6):
            raise RuntimeError("Candidate split failed equivalence check")
    final_cost = estimator.estimate(working, cut)
    return working.to(source_device), {
        "cost_kind": estimator.kind,
        "requested_root_channels": count,
        "selected_root_channels": len(selections),
        "before": initial,
        "after": final_cost,
        "selections": selections,
        "trials": trials,
        "within_round_risk": "per-sample CE Taylor score for the exact dependency group; fixed within round",
    }
