"""Per-sample four-class CE Taylor risk for legal dependency groups."""

import math
import torch
from torch.nn import functional as F


def channel_ids(model, name):
    if name == "Stem":
        return list(model.cfg["stem_ids"])
    block, kind = name.split(".")
    return list(model.cfg["blocks"][int(block[5:]) - 1][kind + "_ids"])


def normalize(vector, epsilon):
    """L2-normalize the candidate-group axis; exact zero stays zero."""
    return vector / vector.norm(p=2, dim=-1, keepdim=True).clamp_min(epsilon)


def _validate_groups(model, candidate_groups):
    if not isinstance(candidate_groups, list) or not candidate_groups:
        raise ValueError("At least one dependency group is required")
    names = set(model.group_modules)
    keys = set()
    for group in candidate_groups:
        if group.get("key") in keys:
            raise ValueError("Duplicate dependency-group key")
        keys.add(group.get("key"))
        plan = group.get("plan_current_indices")
        if not isinstance(plan, dict) or not plan:
            raise ValueError("Dependency group has no pruning plan")
        for name, indices in plan.items():
            if name not in names or not isinstance(indices, list) or not indices:
                raise ValueError("Invalid dependency-group member")
            width = model.group_sizes[name]
            if len(set(indices)) != len(indices) or any(
                not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < width for i in indices
            ):
                raise ValueError("Invalid dependency-group channel index")


def diagnosis_taylor(
    model,
    loader,
    candidate_groups,
    lam=0.2,
    rho=0.5,
    epsilon=1e-12,
    max_batches=None,
    require_all_classes=True,
):
    """Evaluate the audit formula without changing parameters or model state.

    For each sample n and legal dependency group g:
      r[n,g] = abs(sum_(activation,channel,time in g) z * dCE_n/dz)
    The global and y==c means are normalized across groups with the same L2
    rule, then fused by configurable lambda/rho.
    """
    if not (0 <= lam <= 1 and 0 <= rho <= 1 and math.isfinite(epsilon) and epsilon > 0):
        raise ValueError("Invalid diagnosis fusion parameters")
    if max_batches is not None and (not isinstance(max_batches, int) or max_batches < 1):
        raise ValueError("max_batches must be a positive integer")
    _validate_groups(model, candidate_groups)
    reference = next(model.parameters())
    device, classes = reference.device, model.num_classes
    if classes != 4:
        raise ValueError("Scheme B requires the existing four-class classifier")
    names = list(model.group_modules)
    group_count = len(candidate_groups)
    global_sum = torch.zeros(group_count, dtype=torch.float64, device=device)
    class_sum = torch.zeros(classes, group_count, dtype=torch.float64, device=device)
    class_counts = torch.zeros(classes, dtype=torch.long, device=device)
    activations, handles = {}, []
    modes = {module: module.training for module in model.modules()}
    batches = samples = 0

    def capture(name):
        def hook(module, inputs, output):
            activations[name] = output

        return hook

    try:
        model.eval()
        for name, module in model.group_modules.items():
            handles.append(module.register_forward_hook(capture(name)))
        with torch.enable_grad():
            for x, target, ovr_target in loader:
                x = x.to(device)
                target = target.to(device=device)
                if target.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
                    raise ValueError("Original CE labels must use an integer dtype")
                target = target.long()
                ovr_target = ovr_target.to(device=device, dtype=reference.dtype)
                if target.ndim != 1 or target.shape[0] != len(x):
                    raise ValueError("Expected original B-element CE class labels")
                if not ((target >= 0) & (target < classes)).all():
                    raise ValueError("Original CE class label is out of range")
                expected = F.one_hot(target, num_classes=classes).to(reference.dtype)
                if ovr_target.shape != expected.shape or not torch.equal(ovr_target, expected):
                    raise ValueError("One-vs-rest targets must exactly encode original CE labels")

                activations.clear()
                logits = model(x)
                if logits.shape != (len(x), classes):
                    raise ValueError("Expected B x 4 logits from the original classifier")
                tensors = [activations[name] for name in names]
                # Sum preserves each d(CE_n)/dz without 1/B scaling.
                loss = F.cross_entropy(logits, target, reduction="sum")
                gradients = torch.autograd.grad(loss, tensors)
                contribution = {
                    name: (activation.detach() * gradient.detach()).sum(dim=2)
                    for name, activation, gradient in zip(names, tensors, gradients)
                }
                risks = []
                for group in candidate_groups:
                    value = torch.zeros(len(x), device=device, dtype=reference.dtype)
                    for name, indices in group["plan_current_indices"].items():
                        value = value + contribution[name][:, indices].sum(dim=1)
                    risks.append(value.abs())
                risks = torch.stack(risks, dim=1).double()
                global_sum.add_(risks.sum(dim=0))
                for class_index in range(classes):
                    mask = target == class_index
                    class_counts[class_index] += int(mask.sum())
                    if mask.any():
                        class_sum[class_index].add_(risks[mask].sum(dim=0))
                batches += 1
                samples += len(x)
                activations.clear()
                if max_batches is not None and batches >= max_batches:
                    break
    finally:
        for handle in handles:
            handle.remove()
        activations.clear()
        for module, mode in modes.items():
            module.training = mode

    if not samples:
        raise ValueError("Empty diagnosis ranking loader")
    if require_all_classes and not (class_counts > 0).all():
        raise ValueError("Ranking subset lacks a CE class: " + str(class_counts.cpu().tolist()))
    global_raw = global_sum / samples
    class_raw = class_sum / class_counts.clamp_min(1).double()[:, None]
    global_norm = normalize(global_raw, epsilon)
    class_norm = normalize(class_raw, epsilon)
    diagnosis = lam * global_norm + (1 - lam) * (
        (1 - rho) * class_norm.mean(dim=0) + rho * class_norm.max(dim=0).values
    )
    if not torch.isfinite(diagnosis).all():
        raise ValueError("Nonfinite diagnostic dependency-group risk")

    records = {}
    for index, group in enumerate(candidate_groups):
        records[group["key"]] = {
            **group,
            "global_raw": float(global_raw[index]),
            "global_norm": float(global_norm[index]),
            "class_raw": class_raw[:, index].cpu().tolist(),
            "class_norm": class_norm[:, index].cpu().tolist(),
            "diagnosis": float(diagnosis[index]),
        }
    return {
        "kind": "per_sample_ce_dependency_group_taylor",
        "samples": samples,
        "batches": batches,
        "lambda": lam,
        "rho": rho,
        "epsilon": epsilon,
        "class_counts": class_counts.cpu().tolist(),
        "all_classes_present": bool((class_counts > 0).all()),
        "loss": "original mutually-exclusive four-class CrossEntropyLoss",
        "score_formula": "abs(sum_group_time(z * dCE_sample/dz))",
        "normalization": "same L2 rule across candidate groups at this cut",
        "candidate_groups": records,
    }
