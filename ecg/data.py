"""Audited four-class PTB-XL data, standardized on training folds only."""

import math
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CLASS_NAMES = ["AF", "PXC", "Sinus", "Normal"]
CLASS_CODES = [
    ("AFIB", "AFLT"),
    ("PAC", "PVC", "BIGU", "TRIGU", "PRC(S)"),
    ("SBRAD", "STACH", "SARRH", "SVTAC", "PSVT", "SVARR"),
    ("SR",),
]
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def map_label(codes):
    """Source policy: presence with nonmissing value, including zero confidence.

    Class 2 was called Other by source mapper and Sinus by source class list.
    This uses the source numeric index and exact code set without reinterpretation.
    """
    present = {
        key
        for key, value in codes.items()
        if value is not None and not (isinstance(value, (float, np.floating)) and math.isnan(value))
    }
    return next((i for i, group in enumerate(CLASS_CODES) if present.intersection(group)), None)


def lead_statistics(signals, batch_size=32):
    """Population mean/std over N and T of raw N,C,T training data only."""
    if len(signals) == 0:
        raise ValueError("Cannot fit normalization to empty training data")
    count = 0
    mean = np.zeros(signals.shape[1], dtype=np.float64)
    m2 = np.zeros_like(mean)
    for start in range(0, len(signals), batch_size):
        batch = np.asarray(signals[start : start + batch_size], dtype=np.float64)
        if not np.isfinite(batch).all():
            raise ValueError("Nonfinite ECG values")
        size = batch.shape[0] * batch.shape[2]
        local = batch.mean(axis=(0, 2))
        local_m2 = ((batch - local[None, :, None]) ** 2).sum(axis=(0, 2))
        delta = local - mean
        total = count + size
        m2 += local_m2 + delta**2 * count * size / total
        mean += delta * size / total
        count = total
    std = np.sqrt(m2 / count)
    std[std == 0] = 1.0
    return mean, std, count


class PTBData(Dataset):
    """Read prepared, train-standardized float32 arrays without loading all RAM.

    Returns (tensor[12,5000], integer label). No augmentation or normalization
    fitting occurs here. Limit selects first records in original metadata order.
    """

    def __init__(self, data_dir, split, limit=None):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val, or test")
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
        ):
            raise ValueError("limit must be a positive integer")
        root = Path(data_dir)
        self.manifest = json.loads((root / "manifest.json").read_text())
        if self.manifest.get("format_version") != 1 or not self.manifest.get("standardized"):
            raise ValueError("Unsupported/unstandardized data manifest")
        self.classes = list(self.manifest["classes"])
        if self.classes != CLASS_NAMES or self.manifest["sampling_rate"] != 500:
            raise ValueError("Data class order or sampling rate mismatch")
        self.records = np.load(root / (split + "_x.npy"), mmap_mode="r", allow_pickle=False)
        self.labels = np.load(root / (split + "_y.npy"), mmap_mode="r", allow_pickle=False)
        self.ids = np.load(root / (split + "_ids.npy"), mmap_mode="r", allow_pickle=False)
        self.patient_ids = np.load(
            root / (split + "_patient_ids.npy"), mmap_mode="r", allow_pickle=False
        )
        if self.records.shape[1:] != (12, 5000) or self.records.dtype != np.float32:
            raise ValueError("Expected float32 N x 12 x 5000 ECGs")
        if not all(len(x) == len(self.records) for x in [self.labels, self.ids, self.patient_ids]):
            raise ValueError("Signal/label/ID counts disagree")
        if self.labels.ndim != 1 or not np.isin(self.labels, np.arange(4)).all():
            raise ValueError("Invalid class labels")
        self.length = len(self.records) if limit is None else min(limit, len(self.records))

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if index < 0:
            index += self.length
        if index < 0 or index >= self.length:
            raise IndexError(index)
        return torch.from_numpy(np.array(self.records[index], copy=True)), int(self.labels[index])
