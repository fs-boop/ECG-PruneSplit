import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from ecg.data import CLASS_NAMES, PTBData, map_label, lead_statistics


class DataTests(unittest.TestCase):
    def test_source_priority_and_zero_confidence(self):
        self.assertEqual(map_label({"SR": 0}), 3)
        self.assertEqual(map_label({"SR": 100, "SVARR": 0}), 2)
        self.assertEqual(map_label({"SR": 100, "SBRAD": 100, "PVC": 0}), 1)
        self.assertEqual(map_label({"PAC": 100, "AFLT": 0}), 0)
        self.assertEqual(map_label({"SARRH": 10}), 2)
        self.assertIsNone(map_label({"NORM": 100}))
        self.assertIsNone(map_label({"AFIB": float("nan"), "SR": None}))

    def test_train_only_population_statistics_and_constant_lead(self):
        rng = np.random.RandomState(42)
        train = rng.normal(size=(9, 12, 77)).astype(np.float32)
        train[:, 2] = 17
        val = rng.normal(1000, 10, size=(3, 12, 77))
        before = train.copy()
        mean, std, count = lead_statistics(train, batch_size=4)
        np.testing.assert_allclose(mean, train.astype(np.float64).mean(axis=(0, 2)), atol=1e-12)
        reference = train.astype(np.float64).std(axis=(0, 2))
        reference[2] = 1
        np.testing.assert_allclose(std, reference, atol=1e-12)
        self.assertEqual(count, 9 * 77)
        self.assertEqual(std[2], 1)
        self.assertGreater(((val - mean[None, :, None]) / std[None, :, None]).mean(), 900)
        np.testing.assert_array_equal(train, before)

    def test_data_shape_label_and_limit_no_augmentation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {
                "format_version": 1,
                "standardized": True,
                "classes": CLASS_NAMES,
                "sampling_rate": 500,
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            values = np.arange(2 * 12 * 5000, dtype=np.float32).reshape(2, 12, 5000)
            for name, array in [
                ("x", values),
                ("y", [0, 3]),
                ("ids", [71, 82]),
                ("patient_ids", [3, 9]),
            ]:
                np.save(root / ("train_" + name + ".npy"), np.asarray(array))
            dataset = PTBData(root, "train", limit=1)
            self.assertEqual(len(dataset), 1)
            x, label = dataset[0]
            self.assertEqual(x.shape, (12, 5000))
            self.assertEqual(x.dtype, torch.float32)
            self.assertEqual(label, 0)
            self.assertEqual(int(dataset.ids[0]), 71)
            self.assertTrue(torch.equal(x, dataset[0][0]))
            x[0, 0] = -10
            self.assertEqual(float(dataset[0][0][0, 0]), 0)
            with self.assertRaises(IndexError):
                dataset[1]
            with self.assertRaises(ValueError):
                PTBData(root, "invalid")
            with self.assertRaises(ValueError):
                PTBData(root, "train", limit=0)
            # Release memory-mapped arrays before TemporaryDirectory unlinks them on Windows.
            del dataset

    def test_statistics_reject_nonfinite_and_empty(self):
        with self.assertRaises(ValueError):
            lead_statistics(np.zeros((0, 12, 5)))
        with self.assertRaises(ValueError):
            lead_statistics(np.full((1, 12, 5), np.nan))


if __name__ == "__main__":
    unittest.main()
