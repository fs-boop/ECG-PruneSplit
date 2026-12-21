"""Check split inference and optionally recompute validation metrics from PTB-XL."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from torch.utils.data import DataLoader

from ecg.allocation import CUTS
from ecg.codec_frame import encode_frame, decode_frame
from ecg.data import PTBData
from ecg.model import load_checkpoint, split_model
from replay import REFERENCE, read_rows


def metrics(cm):
    support = cm.sum(1)
    if (support == 0).any():
        raise ValueError("Validation requires all four classes")
    tp = np.diag(cm)
    return dict(
        accuracy=float(tp.sum() / cm.sum()),
        macro_recall=float((tp / support).mean()),
        macro_f1=float((2 * tp / (support + cm.sum(0))).mean()),
    )


@torch.inference_mode()
def assess(model, cut, data):
    """One ECF2 frame per record. Local CPU timing is hardware dependent."""
    model.eval()
    edge, cloud = split_model(model, cut)
    idx = CUTS.index(cut)
    cm = np.zeros((4, 4), dtype=np.int64)
    times, sizes = [], []
    for x, y in data:
        if len(x) != 1:
            raise ValueError("One record per frame required")
        whole = model(x)
        t0 = perf_counter_ns()
        z = edge(x)
        t1 = perf_counter_ns()
        frame, info = encode_frame(idx, [z])
        t2 = perf_counter_ns()
        tensors, _ = decode_frame(frame, idx)
        restored = torch.from_numpy(tensors[0])
        t3 = perf_counter_ns()
        logits = cloud(restored)
        t4 = perf_counter_ns()
        if z.numpy().tobytes() != tensors[0].tobytes():
            raise AssertionError("Lossless feature transport failed")
        torch.testing.assert_close(logits, whole, rtol=1e-5, atol=1e-6)
        times.append([t1 - t0, t2 - t1, t3 - t2, t4 - t3])
        sizes.append(len(frame))
        if y is not None:
            cm[int(y.item()), int(logits.argmax(1).item())] += 1
    if not sizes:
        raise ValueError("Empty evaluation dataset")
    pre, enc, dec, post = np.median(times, axis=0) / 1e6
    return dict(
        cut=cut,
        **(metrics(cm) if cm.sum() else {}),
        parameters=sum(p.numel() for p in model.parameters()),
        raw_feature_bytes=info.raw_feature_bytes,
        t_pre_ref_ms=pre,
        t_enc_ref_ms=enc,
        t_dec_ref_ms=dec,
        t_post_ref_ms=post,
        median=np.median(sizes),
        mean=np.mean(sizes),
        p95=np.percentile(sizes, 95),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="Prepared PTB-XL directory. Omit for synthetic checks."
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    data = (
        DataLoader(PTBData(args.data, "val"), batch_size=1)
        if args.data
        else [(torch.randn(1, 12, 5000), None)]
    )
    rows = {r["model_id"]: r for r in read_rows(REFERENCE / "candidates.csv")}
    for key in ["Step1"] + sorted({r["model_id"] for r in read_rows(REFERENCE / "expected.csv")}):
        expected = rows["Bfb_Block08_R0" if key == "Step1" else key]
        model, meta = load_checkpoint(REFERENCE / "weights" / (key + ".pt"))
        if meta["model_id"] != key:
            raise ValueError("Wrong weights")
        result = assess(model, expected["cut"], data)
        for name in ["parameters", "raw_feature_bytes"] + (
            ["accuracy", "macro_recall", "macro_f1"] if args.data else []
        ):
            if abs(float(expected[name]) - result[name]) > 1e-8:
                raise AssertionError(f"{key} {name}: {result[name]} vs {expected[name]}")
        print(f"{key}: {len(data)} split and codec checks passed", flush=True)
        if args.data:
            print(
                "  "
                + "  ".join(
                    f"{k}={result[k]:.6f}" for k in ("accuracy", "macro_recall", "macro_f1")
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
