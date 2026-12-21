"""Audited one-vs-rest targets for the existing four-class CE task."""

import ast
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from ecg.data import CLASS_CODES, CLASS_NAMES, map_label


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def one_vs_rest_label(label, classes=4):
    """Convert one original mutually exclusive class index to an OVR target."""
    if not isinstance(label, (int, np.integer)) or isinstance(label, bool):
        raise ValueError("Original class label must be an integer")
    if not 0 <= int(label) < classes:
        raise ValueError("Original class label is out of range")
    target = np.zeros(classes, dtype=np.float32)
    target[int(label)] = 1.0
    return target


class DiagnosisDataset(Dataset):
    """Return x, the original CE label and its exact OVR encoding.

    SCP metadata is read only to re-audit the original priority mapping. It is
    never used to create additional positive labels for Scheme B.
    """

    def __init__(self, base, metadata_path):
        if set(np.asarray(base.ids[: len(base)]).tolist()) == set():
            raise ValueError("Empty ranking dataset")
        metadata_path = Path(metadata_path)
        digest = sha256(metadata_path)
        if digest != base.manifest["metadata_sha256"]:
            raise ValueError("SCP metadata differs from the audited original source")
        wanted = set(map(int, base.ids[: len(base)]))
        rows = {}
        with metadata_path.open() as stream:
            for row in csv.DictReader(stream):
                key = int(row["ecg_id"])
                if key in wanted:
                    if key in rows:
                        raise ValueError("Duplicate ECG ID in metadata")
                    rows[key] = row
        targets = []
        for index in range(len(base)):
            key = int(base.ids[index])
            if key not in rows:
                raise ValueError("Missing ECG ID in SCP metadata: %d" % key)
            row = rows[key]
            if int(row["strat_fold"]) not in range(1, 9):
                raise ValueError("Diagnosis ranking may use train folds 1-8 only")
            if int(float(row["patient_id"])) != int(base.patient_ids[index]):
                raise ValueError("Patient alignment mismatch")
            codes = ast.literal_eval(row["scp_codes"])
            if map_label(codes) != int(base.labels[index]):
                raise ValueError("Original CE label does not match SCP metadata")
            targets.append(one_vs_rest_label(int(base.labels[index]), len(CLASS_NAMES)))
        self.base = base
        self.targets = np.asarray(targets, dtype=np.float32)
        self.provenance = {
            "kind": "original_four_class_one_vs_rest",
            "metadata_path": str(metadata_path.resolve()),
            "metadata_sha256": digest,
            "classes": CLASS_NAMES,
            "code_groups_in_priority_order": CLASS_CODES,
            "scp_mapping": "first matching group in priority order",
            "zero_confidence_included": True,
            "records": len(base),
            "split": "train",
            "positive_counts": self.targets.sum(0).astype(int).tolist(),
            "negative_counts": (1 - self.targets).sum(0).astype(int).tolist(),
            "positives_per_record": 1,
            "target_source": "one_hot(original_integer_class_label)",
            "original_task": "unchanged mutually-exclusive four-class CE",
        }

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, y = self.base[index]
        return x, y, torch.from_numpy(self.targets[index].copy())
