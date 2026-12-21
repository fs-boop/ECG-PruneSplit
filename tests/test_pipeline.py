from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from ecg.allocation import ProfileScaledCost
from ecg.codec_frame import encode_frame, decode_frame
from ecg.model import ResNet1D34, profile_cpu
from feedback import branch
from train import global_step, seed_stage
from replay import select, verify, REFERENCE, read_rows


class PipelineTests(unittest.TestCase):
    def test_archive(self):
        rows = read_rows(REFERENCE / "candidates.csv")
        with redirect_stdout(StringIO()):
            verify(rows)
        with self.assertRaises(ValueError):
            select(rows, 0, 1, "median")
        with self.assertRaises(ValueError):
            select([dict(rows[0], macro_recall=0.8199)], 1, 1, "median")
        a = dict(rows[0], model_id="a", prefix_macs=4)
        b = dict(rows[0], model_id="b", prefix_macs=3)
        self.assertEqual(select([a, b], 1, 1, "median")[0][1]["model_id"], "b")

    def test_codec(self):
        a = np.array([0.0, -0.0, np.inf, np.nan], dtype=np.float32)
        frame, stats = encode_frame(6, [a, a[::-1]])
        arrays, info = decode_frame(frame, 6)
        self.assertEqual(arrays[1].tobytes(), a[::-1].tobytes())
        self.assertEqual(stats.raw_sha256, info["raw_sha256"])
        with self.assertRaises(ValueError):
            decode_frame(frame, 5)
        with self.assertRaises(ValueError):
            decode_frame(frame[:-1], 6)

    def test_small_training_run(self):
        torch.set_num_threads(1)
        seed_stage()
        x = torch.randn(8, 3, 64)
        y = torch.arange(8) % 4
        train = TensorDataset(x, y)
        val = DataLoader(train, batch_size=1)
        rank = DataLoader(
            TensorDataset(x, y, torch.nn.functional.one_hot(y, 4).float()), batch_size=8
        )
        model = ResNet1D34(in_channels=3, seq_len=64, widths=(4, 6, 8, 10), head_hidden=8)
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            out = Path(directory)
            root = global_step(model, train, val, 0.0, out, rounds=1)
            self.assertLess(sum(root.group_sizes.values()), sum(model.group_sizes.values()))
            est = ProfileScaledCost(root, profile_cpu(root, 1, 2))
            state = branch(root, "Block16", train, rank, val, est, out)
            self.assertEqual(state.primary_reason, "S1_ALL_FALLBACKS_FAILED")
            self.assertEqual(len(read_rows(out / "candidates.csv")), 2)
