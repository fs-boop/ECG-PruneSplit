"""Residual-safe structured pruning using explicit original channel identities."""

from copy import deepcopy
import torch
from torch import nn
from .model import ResNet1D34


def taylor_scores(model, loader, max_batches=None, device=None):
    """Signed per-channel mean activation*gradient, summed, then abs/layer L2.

    Stem/hidden hook pre-BN convolutions; output hooks observe the jointly
    merged main+skip value before ReLU. Caller selects model.train()/eval();
    train mode updates BN running stats. Grads are cleared and hooks removed.
    """
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive")
    reference = next(model.parameters())
    device = reference.device if device is None else torch.device(device)
    if device.type != reference.device.type or (
        device.index is not None and device.index != reference.device.index
    ):
        raise ValueError("move model explicitly to ranking device first")
    device = reference.device
    ranks = {name: torch.zeros(width, device=device) for name, width in model.group_sizes.items()}
    handles, tensor_handles = [], []

    def make_hook(name):
        def hook(module, inputs, output):
            activation = output.detach()

            def collect(gradient):
                ranks[name].add_((activation * gradient.detach()).mean(dim=(0, 2)))

            tensor_handles.append(output.register_hook(collect))

        return hook

    count = 0
    try:
        for name, module in model.group_modules.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        with torch.enable_grad():
            for batch in loader:
                images, targets = batch[:2]
                model.zero_grad(set_to_none=True)
                nn.functional.cross_entropy(model(images.to(device)), targets.to(device)).backward()
                for handle in tensor_handles:
                    handle.remove()
                tensor_handles.clear()
                count += 1
                if max_batches is not None and count >= max_batches:
                    break
    finally:
        for handle in handles + tensor_handles:
            handle.remove()
        model.zero_grad(set_to_none=True)
    if not count:
        raise ValueError("ranking loader is empty")
    result = {}
    for name, values in ranks.items():
        values = values.abs()
        norm = values.norm()
        if norm > 0:
            values = values / norm
        if not torch.isfinite(values).all():
            raise ValueError("non-finite Taylor scores in " + name)
        result[name] = values.cpu()
    return result


def select_pruning_plan(model, scores, count, group=None):
    """Global groups for Step 1; pass Stem or BlockNN.output for Step 2.

    Each group retains at least one channel; a request beyond available
    capacity returns the maximum feasible plan. Count means group channels,
    not the number of individual Conv filters affected by tied outputs.
    """
    if not isinstance(count, int) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    sizes = model.group_sizes
    names = list(sizes) if group is None else [group]
    if any(name not in sizes for name in names):
        raise ValueError("unknown pruning group")
    candidates = []
    for name in names:
        score = scores[name]
        if score.ndim != 1 or len(score) != sizes[name] or not torch.isfinite(score).all():
            raise ValueError("invalid scores for " + name)
        candidates.extend((float(v), name, i) for i, v in enumerate(score))
    plan, taken = {}, 0
    for _, name, channel in sorted(candidates):
        if taken == count:
            break
        if len(plan.get(name, [])) >= sizes[name] - 1:
            continue
        plan.setdefault(name, []).append(channel)
        taken += 1
    return plan


def _copy_cba(old, new, outputs, inputs):
    new.conv.weight.copy_(old.conv.weight[outputs][:, inputs])
    for attr in ("weight", "bias", "running_mean", "running_var"):
        getattr(new.bn, attr).copy_(getattr(old.bn, attr)[outputs])
    new.bn.num_batches_tracked.copy_(old.bn.num_batches_tracked)
    new.bn.eps, new.bn.momentum = old.bn.eps, old.bn.momentum


def prune_channels(model, plan):
    """Return smaller model exactly equivalent to zeroed dense activations.

    Indices refer to current model tensor positions, NOT original channel IDs.
    Stem masks are applied after stem activation, hidden masks after conv1's
    BN/ReLU, output masks after block merge/ReLU. Rebuild optimizer afterward.
    """
    sizes = model.group_sizes
    if any(name not in sizes for name in plan):
        raise ValueError("unknown pruning group")
    keeps = {}
    for name, width in sizes.items():
        remove = list(plan.get(name, []))
        if len(set(remove)) != len(remove) or any(
            not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < width for i in remove
        ):
            raise ValueError("invalid/duplicate indices for " + name)
        if len(remove) >= width:
            raise ValueError("cannot delete every channel in " + name)
        removed = set(remove)
        keeps[name] = [i for i in range(width) if i not in removed]
    cfg = deepcopy(model.cfg)
    cfg["stem_ids"] = [cfg["stem_ids"][i] for i in keeps["Stem"]]
    for index, block in enumerate(cfg["blocks"], 1):
        for suffix in ("hidden", "output"):
            key = suffix + "_ids"
            block[key] = [block[key][i] for i in keeps["Block%02d.%s" % (index, suffix)]]
    reference = next(model.parameters())
    result = ResNet1D34(cfg=cfg).to(device=reference.device, dtype=reference.dtype)
    with torch.no_grad():
        previous = keeps["Stem"]
        _copy_cba(
            model.stages["Stem"], result.stages["Stem"], previous, list(range(model.in_channels))
        )
        for index, block_cfg in enumerate(cfg["blocks"], 1):
            name = "Block%02d" % index
            old, new = model.stages[name], result.stages[name]
            hidden, output = keeps[name + ".hidden"], keeps[name + ".output"]
            _copy_cba(old.conv1, new.conv1, hidden, previous)
            _copy_cba(old.conv2, new.conv2, output, hidden)
            if block_cfg["projection"]:
                _copy_cba(old.short, new.short, output, previous)
            previous = output
        old, new = model.stages["FC"], result.stages["FC"]
        new.linear1.weight.copy_(old.linear1.weight[:, previous])
        new.linear1.bias.copy_(old.linear1.bias)
        new.linear2.load_state_dict(old.linear2.state_dict())
    old_modules = dict(model.named_modules())
    for name, module in result.named_modules():
        module.training = old_modules[name].training
    old_parameters = dict(model.named_parameters())
    for name, parameter in result.named_parameters():
        parameter.requires_grad_(old_parameters[name].requires_grad)
    return result
