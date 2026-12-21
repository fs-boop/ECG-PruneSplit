"""Prepare PTB-XL 1.0.3 from 500 Hz WFDB records."""

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
from itertools import combinations

import numpy as np
import wfdb
from ecg.data import CLASS_NAMES, CLASS_CODES, LEADS, map_label, lead_statistics


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(source_root, output):
    source_root, output = map(Path, (source_root, output))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output directory is not empty; use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    metadata = source_root / "ptbxl_database.csv"
    with metadata.open() as f:
        source_rows = list(csv.DictReader(f))
    rows = {"train": [], "val": [], "test": []}
    excluded = []
    for row in source_rows:
        y = map_label(ast.literal_eval(row["scp_codes"]))
        if y is None:
            excluded.append(int(row["ecg_id"]))
            continue
        fold = int(row["strat_fold"])
        if fold not in range(1, 11):
            raise ValueError("Invalid fold")
        split = "train" if fold <= 8 else ("val" if fold == 9 else "test")
        rows[split].append((row, y))
    ids = {s: {int(r["ecg_id"]) for r, y in v} for s, v in rows.items()}
    patients = {s: {int(float(r["patient_id"])) for r, y in v} for s, v in rows.items()}
    for a, b in combinations(rows, 2):
        if ids[a] & ids[b] or patients[a] & patients[b]:
            raise ValueError("Record or patient leakage between " + a + " and " + b)
    all_records = []
    manifest = {
        "format_version": 1,
        "standardized": True,
        "classes": CLASS_NAMES,
        "class_codes_in_priority_order": CLASS_CODES,
        "class_2_alias": "Source mapper Other == source class index 2 Sinus; exact code set retained",
        "zero_confidence_codes_included": True,
        "sampling_rate": 500,
        "samples": 5000,
        "leads": LEADS,
        "signal_layout": "N,C,T",
        "signal_dtype": "float32",
        "augmentation": None,
        "source_root": str(source_root.resolve()),
        "metadata_sha256": sha256(metadata),
        "raw500_pickle_loaded": False,
        "source_records": len(source_rows),
        "selected_records": sum(map(len, rows.values())),
        "excluded_records": len(excluded),
        "patient_overlap": 0,
        "record_overlap": 0,
        "normalization": {
            "fit_split": "train",
            "fit_folds": list(range(1, 9)),
            "axes": "all training records and time points, separately per lead",
            "variance_ddof": 0,
            "dtype_compute": "float64",
            "file": "normalization.npz",
        },
        "splits": {},
        "files": {},
        "software": {"numpy": np.__version__, "wfdb": wfdb.__version__},
    }
    for split, selected in rows.items():
        labels = np.asarray([y for r, y in selected], dtype=np.int64)
        arr = np.lib.format.open_memmap(
            output / (split + "_x.npy"),
            mode="w+",
            dtype=np.float32,
            shape=(len(selected), 12, 5000),
        )
        source_digest = hashlib.sha256()
        for i, (row, y) in enumerate(selected):
            record_path = source_root / row["filename_hr"]
            signal, fields = wfdb.rdsamp(str(record_path))
            if fields["fs"] != 500 or fields["sig_len"] != 5000 or fields["n_sig"] != 12:
                raise ValueError("Wrong WFDB dimensions/rate: " + str(record_path))
            if fields["sig_name"] != LEADS:
                raise ValueError("Lead order mismatch: " + str(record_path))
            signal = signal.astype(np.float32)
            if not np.isfinite(signal).all():
                raise ValueError("Nonfinite signal: " + str(record_path))
            arr[i] = signal.T
            source_digest.update(str(row["ecg_id"]).encode() + b"\0")
            source_digest.update(signal.tobytes())
            all_records.append(
                {
                    "ecg_id": int(row["ecg_id"]),
                    "patient_id": int(float(row["patient_id"])),
                    "fold": int(row["strat_fold"]),
                    "split": split,
                    "label": y,
                    "class": CLASS_NAMES[y],
                    "filename_hr": row["filename_hr"],
                }
            )
            if (i + 1) % 1000 == 0:
                print(
                    json.dumps(
                        {
                            "phase": "wfdb_rebuild",
                            "split": split,
                            "done": i + 1,
                            "total": len(selected),
                        }
                    ),
                    flush=True,
                )
        arr.flush()
        del arr
        for suffix, values in [
            ("y", labels),
            ("ids", [int(r["ecg_id"]) for r, y in selected]),
            ("patient_ids", [int(float(r["patient_id"])) for r, y in selected]),
            ("folds", [int(r["strat_fold"]) for r, y in selected]),
        ]:
            np.save(output / (split + "_" + suffix + ".npy"), np.asarray(values, dtype=np.int64))
        manifest["splits"][split] = {
            "records": len(selected),
            "patients": len(patients[split]),
            "folds": sorted({int(r["strat_fold"]) for r, y in selected}),
            "class_counts": dict(zip(CLASS_NAMES, np.bincount(labels, minlength=4).tolist())),
            "raw_id_signal_stream_sha256": source_digest.hexdigest(),
        }
    raw_train = np.load(output / "train_x.npy", mmap_mode="r")
    mean, std, count = lead_statistics(raw_train)
    del raw_train
    np.savez(output / "normalization.npz", mean=mean, std=std, count_per_lead=count)
    manifest["normalization"].update(mean=mean.tolist(), std=std.tolist(), count_per_lead=count)
    for split in rows:
        signals = np.load(output / (split + "_x.npy"), mmap_mode="r+")
        for begin in range(0, len(signals), 32):
            x = signals[begin : begin + 32].astype(np.float64)
            signals[begin : begin + 32] = ((x - mean[None, :, None]) / std[None, :, None]).astype(
                np.float32
            )
        signals.flush()
        del signals
        print(json.dumps({"phase": "standardized", "split": split}), flush=True)
    with (output / "records.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_records[0]))
        writer.writeheader()
        writer.writerows(all_records)
    np.save(output / "excluded_ids.npy", np.asarray(excluded, dtype=np.int64))
    for path in sorted(output.iterdir()):
        if path.suffix in (".npy", ".npz", ".csv"):
            manifest["files"][path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False))
    temporary.replace(output / "manifest.json")
    print(
        json.dumps(
            {
                "phase": "complete",
                "selected_records": manifest["selected_records"],
                "output": str(output),
            }
        ),
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    prepare(args.source_root, args.output)
