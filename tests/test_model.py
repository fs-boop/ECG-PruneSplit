"""Numerical tests of residual-safe physical pruning and deployable cuts."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from ecg.model import (
    BLOCK_COUNTS,
    ChannelMap,
    ResNet1D34,
    load_checkpoint,
    profile_cpu,
    save_checkpoint,
    split_model,
)
from ecg.pruning import prune_channels, select_pruning_plan, taylor_scores


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)
        self.model = ResNet1D34(
            in_channels=3, seq_len=128, widths=(4, 6, 8, 10), head_hidden=12, dropout=0.1
        ).eval()
        with torch.no_grad():
            for module in self.model.modules():
                if isinstance(module, nn.BatchNorm1d):
                    module.running_mean.uniform_(-0.15, 0.15)
                    module.running_var.uniform_(0.6, 1.2)
                    module.weight.uniform_(0.7, 1.1)
                    module.bias.uniform_(0.01, 0.2)
                    module.num_batches_tracked.fill_(9)
        self.x = torch.randn(2, 3, 128)

    def compare_mask(self, model, plan):
        pruned = prune_channels(model, plan)
        hooks = []
        for name, indices in plan.items():
            if name == "Stem":
                module = model.stages["Stem"]
            else:
                block, suffix = name.split(".")
                module = model.stages[block].conv1 if suffix == "hidden" else model.stages[block]

            def mask(module, inputs, output, indices=indices):
                result = output.clone()
                result[:, indices] = 0
                return result

            hooks.append(module.register_forward_hook(mask))
        with torch.no_grad():
            expected, actual = model(self.x), pruned(self.x)
        for hook in hooks:
            hook.remove()
        torch.testing.assert_close(expected, actual, rtol=2e-5, atol=3e-6)
        self.assertLess(
            sum(p.numel() for p in pruned.parameters()), sum(p.numel() for p in model.parameters())
        )
        return pruned

    def test_architecture(self):
        self.assertEqual(BLOCK_COUNTS, (3, 4, 6, 3))
        self.assertEqual(len(self.model.cfg["blocks"]), 16)
        self.assertEqual(sum(isinstance(m, nn.Conv1d) for m in self.model.modules()), 36)
        self.assertEqual(sum(isinstance(m, nn.Linear) for m in self.model.modules()), 2)
        self.assertEqual(
            [i + 1 for i, b in enumerate(self.model.cfg["blocks"]) if b["projection"]], [4, 8, 14]
        )
        self.assertEqual(self.model(self.x).shape, (2, 4))
        self.assertEqual(len(self.model.group_widths), 33)

    def test_channel_map_exact_gather_zero_and_gradient(self):
        x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], requires_grad=True)
        mapping = ChannelMap([1, 3, 5], [0, 1, 4, 5])
        actual = mapping(x)
        torch.testing.assert_close(
            actual, torch.tensor([[[0.0, 0.0], [1.0, 2.0], [0.0, 0.0], [5.0, 6.0]]])
        )
        actual.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]]]))
        self.assertEqual(sum(p.numel() for p in mapping.parameters()), 0)

    def test_each_identity_and_projection_output(self):
        for name in ["Stem"] + ["Block%02d.output" % i for i in range(1, 17)]:
            with self.subTest(name=name):
                self.compare_mask(self.model, {name: [0, self.model.group_sizes[name] - 1]})

    def test_multiple_hidden_output_and_input_groups(self):
        plan = {
            "Stem": [1],
            "Block01.hidden": [0, 2],
            "Block01.output": [0, 3],
            "Block02.output": [1],
            "Block03.output": [2],
            "Block04.hidden": [2, 3],
            "Block04.output": [0, 5],
            "Block08.output": [1, 7],
            "Block14.hidden": [1],
            "Block16.output": [0, 3, 9],
        }
        pruned = self.compare_mask(self.model, plan)
        self.assertEqual(pruned.cfg["blocks"][0]["output_ids"], [1, 2])
        self.assertEqual(pruned.stages["Block02"].short.present.tolist(), [False, True, False])
        self.assertEqual(pruned.stages["Block01"].conv1.bn.num_batches_tracked.item(), 9)
        torch.testing.assert_close(
            pruned.stages["Block04"].short.bn.running_var,
            self.model.stages["Block04"].short.bn.running_var[[1, 2, 3, 4]],
        )
        self.assertEqual(pruned.stages["FC"].linear1.in_features, 7)

    def test_repeated_pruning_preserves_original_ids(self):
        model = self.compare_mask(self.model, {"Block01.output": [0, 3], "Block02.output": [1]})
        model = self.compare_mask(
            model, {"Block01.output": [1], "Block02.hidden": [0], "Block02.output": [2]}
        )
        self.assertEqual(model.cfg["blocks"][0]["output_ids"], [1])
        self.assertEqual(model.cfg["blocks"][1]["output_ids"], [0, 2])
        self.assertFalse(model.stages["Block02"].short.present.any())

    def test_all_single_tensor_cuts(self):
        model = prune_channels(
            self.model, {"Stem": [0], "Block01.output": [1], "Block15.output": [3]}
        )
        with torch.no_grad():
            expected = model(self.x)
            for cut in list(range(21)) + ["Input"] + list(model.stages):
                prefix, tail = split_model(model, cut)
                transport = prefix(self.x)
                self.assertIsInstance(transport, torch.Tensor)
                torch.testing.assert_close(tail(transport), expected, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            split_model(model, "Block01.hidden")

    def test_no_empty_channels_and_step2_scope(self):
        scores = {
            name: torch.arange(width, dtype=torch.float32)
            for name, width in self.model.group_sizes.items()
        }
        plan = select_pruning_plan(self.model, scores, 10000)
        self.assertEqual(sum(map(len, plan.values())), sum(self.model.group_sizes.values()) - 33)
        pruned = prune_channels(self.model, plan)
        self.assertEqual(pruned(self.x).shape, (2, 4))
        one = select_pruning_plan(self.model, scores, 2, group="Block09.output")
        self.assertEqual(one, {"Block09.output": [0, 1]})
        with self.assertRaises(ValueError):
            prune_channels(self.model, {"Stem": [0, 1, 2, 3]})
        with self.assertRaises(ValueError):
            prune_channels(self.model, {"Block01.output": [0, 0]})
        with self.assertRaises(ValueError):
            select_pruning_plan(self.model, scores, 1, group="Pool")

    def test_taylor_output_matches_joint_merge_and_cleanup(self):
        targets = torch.tensor([1, 2])
        captured = []

        def capture(module, inputs, output):
            output.retain_grad()
            captured.append(output)

        handle = self.model.stages["Block02"].merge.register_forward_hook(capture)
        nn.functional.cross_entropy(self.model(self.x), targets).backward()
        expected = (captured[0].detach() * captured[0].grad).mean(dim=(0, 2)).abs()
        expected /= expected.norm()
        handle.remove()
        scores = taylor_scores(self.model, [(self.x, targets)])
        torch.testing.assert_close(scores["Block02.output"], expected)
        self.assertEqual(len(scores), 33)
        self.assertTrue(all(torch.isfinite(s).all() for s in scores.values()))
        self.assertTrue(all(not m._forward_hooks for m in self.model.group_modules.values()))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        with self.assertRaises(IndexError):
            taylor_scores(self.model, [(self.x, torch.tensor([50, 50]))])
        self.assertTrue(all(not m._forward_hooks for m in self.model.group_modules.values()))

    def test_checkpoint_and_profile(self):
        model = prune_channels(
            self.model, {"Stem": [1], "Block02.output": [1], "Block16.output": [0]}
        )
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "state.pt"
            save_checkpoint(file, model, {"step": 2})
            restored, metadata = load_checkpoint(file)
            self.assertEqual(restored.cfg, model.cfg)
            self.assertEqual(metadata, {"step": 2})
            torch.testing.assert_close(restored(self.x), model(self.x), rtol=0, atol=0)
        profile = profile_cpu(model, warmup=1, repeats=2)
        self.assertEqual(len(profile["stages"]), 20)
        self.assertEqual(profile["input_bytes"], 3 * 128 * 4)
        self.assertEqual(profile["stages"][0]["bytes"], 3 * 64 * 4)
        self.assertEqual(profile["stages"][-1]["name"], "FC")
        self.assertEqual(profile["stages"][-1]["bytes"], 4 * 4)
        self.assertEqual(profile["stages"][-2]["bytes"], 9 * 4)
        self.assertGreater(profile["total_ms"], 0)
        self.assertTrue(all(s["time_ms"] > 0 for s in profile["stages"]))


if __name__ == "__main__":
    unittest.main()
