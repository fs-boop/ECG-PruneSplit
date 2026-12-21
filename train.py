"""Train the baseline and apply global Taylor pruning on the validation budget."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ecg.data import PTBData
from ecg.model import ResNet1D34, save_checkpoint
from ecg.pruning import prune_channels, select_pruning_plan, taylor_scores
from evaluate import metrics


def seed_stage(name=""):
    seed = (42 + (int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) if name else 0)) % 2**32
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return seed


def fit(model, dataset, epochs, lr, order_seed=None, batch_size=32):
    device = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        if order_seed is None:
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        else:
            generator = torch.Generator().manual_seed((order_seed + epoch * 104729) % 2**32)
            order = torch.randperm(len(dataset), generator=generator).tolist()
            loader = DataLoader(Subset(dataset, order), batch_size=batch_size)
        model.train()
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        yield epoch + 1


@torch.inference_mode()
def validate(model, loader):
    model.eval()
    device = next(model.parameters()).device
    cm = torch.zeros(4, 4, dtype=torch.long)
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        cm += torch.bincount(4 * y + pred, minlength=16).reshape(4, 4)
    return metrics(cm.numpy())


def global_step(model, train, val, initial_accuracy, out, rounds=16):
    initial = sum(model.group_sizes.values())
    minimum = math.ceil(0.2 * initial)
    chunk = math.ceil(initial / 16)
    for step in range(1, rounds + 1):
        count = min(chunk, sum(model.group_sizes.values()) - minimum)
        if count <= 0:
            break
        seed_stage(f"step1_iteration_{step}")
        scores = taylor_scores(model.eval(), DataLoader(train, batch_size=32))
        plan = select_pruning_plan(model, scores, count)
        if not plan:
            break
        candidate = prune_channels(model, plan)
        for _ in fit(candidate, train, 2, 1e-4):
            pass
        result = validate(candidate, val)
        accepted = result["accuracy"] > initial_accuracy - 0.02
        print(json.dumps(dict(step=step, accepted=accepted, **result)), flush=True)
        if not accepted:
            break
        model = candidate
        save_checkpoint(out / "Step1.pt", model, dict(step=step, **result))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/train"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    train = PTBData(args.data, "train")
    val = DataLoader(PTBData(args.data, "val"), batch_size=32)
    args.out.mkdir(parents=True, exist_ok=False)
    seed_stage()
    model = ResNet1D34().to(args.device)
    best_accuracy = -1.0
    for epoch in fit(model, train, 50, 1e-3):
        result = validate(model, val)
        print(json.dumps(dict(epoch=epoch, **result)), flush=True)
        if result["accuracy"] > best_accuracy:
            best_accuracy = result["accuracy"]
            best = deepcopy(model)
            save_checkpoint(args.out / "Original.pt", best, dict(epoch=epoch, **result))
    save_checkpoint(args.out / "Step1.pt", best, dict(step=0, accuracy=best_accuracy))
    global_step(best, train, val, best_accuracy, args.out)


if __name__ == "__main__":
    main()
