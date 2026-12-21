"""Functional tests only: no formal training or A/B performance comparisons."""

import unittest
import numpy as np
import torch
from ecg.model import ResNet1D34, split_model
from ecg.pruning import prune_channels
from ecg.labels import one_vs_rest_label
from ecg.importance import diagnosis_taylor
from ecg.allocation import (
    ProfileScaledCost,
    measure_structure,
    dependency_plan,
    candidate_dependency_groups,
    allocate,
    utility,
    root_group,
)


def fixture_profile(model):
    structure = measure_structure(model)
    return {
        "device": "cpu",
        "batch_size": 1,
        "dtype": structure["dtype"],
        "test_fixture_not_a_measurement": True,
        "stages": [
            {**s, "time_ms": 100.0 if s["name"] in ["Block01", "Block02", "Block03"] else 0.01}
            for s in structure["stages"]
        ],
    }


def risks(model, root_scores=None, cut="Stem"):
    groups = candidate_dependency_groups(model, cut)
    scores = [0.0] * len(groups) if root_scores is None else root_scores
    return {
        "candidate_groups": {
            group["key"]: {**group, "diagnosis": score} for group, score in zip(groups, scores)
        }
    }


class SchemeBTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)
        self.model = ResNet1D34(
            in_channels=3, seq_len=64, widths=(4, 4, 8, 8), head_hidden=8, dropout=0.1
        ).eval()
        self.x = torch.randn(8, 3, 64)
        self.y = torch.arange(8) % 4
        self.labels = torch.nn.functional.one_hot(self.y, num_classes=4).float()

    def test_original_class_is_encoded_as_exact_one_vs_rest(self):
        np.testing.assert_array_equal(one_vs_rest_label(0), [1, 0, 0, 0])
        np.testing.assert_array_equal(one_vs_rest_label(np.int64(3)), [0, 0, 0, 1])
        with self.assertRaises(ValueError):
            one_vs_rest_label(4)

    def test_per_sample_ce_group_formula_and_fusion_match_spec(self):
        groups = candidate_dependency_groups(self.model, "Stem")
        batches = [
            (self.x[:4], self.y[:4], self.labels[:4]),
            (self.x[4:], self.y[4:], self.labels[4:]),
        ]
        result = diagnosis_taylor(self.model, batches, groups)

        # Independent one-sample reference: abs is applied only after summing
        # every time point and every activation/channel in the dependency group.
        observed = torch.zeros(len(self.x), len(groups), dtype=torch.float64)
        activations, handles = {}, []
        for name, module in self.model.group_modules.items():
            handles.append(
                module.register_forward_hook(
                    lambda module, inputs, output, name=name: activations.__setitem__(name, output)
                )
            )
        for sample in range(len(self.x)):
            activations.clear()
            logits = self.model(self.x[sample : sample + 1])
            tensors = [activations[name] for name in self.model.group_modules]
            gradient = torch.autograd.grad(
                torch.nn.functional.cross_entropy(
                    logits, self.y[sample : sample + 1], reduction="sum"
                ),
                tensors,
            )
            contribution = {
                name: (z * g).sum(2)
                for name, z, g in zip(self.model.group_modules, tensors, gradient)
            }
            for group_index, group in enumerate(groups):
                value = sum(
                    contribution[name][:, indices].sum()
                    for name, indices in group["plan_current_indices"].items()
                )
                observed[sample, group_index] = value.abs()
        for handle in handles:
            handle.remove()
        expected_global = observed.mean(0)
        expected_class = torch.stack([observed[self.y == c].mean(0) for c in range(4)])
        rows = [result["candidate_groups"][group["key"]] for group in groups]
        torch.testing.assert_close(
            torch.tensor([r["global_raw"] for r in rows], dtype=torch.float64), expected_global
        )
        torch.testing.assert_close(
            torch.tensor([r["class_raw"] for r in rows], dtype=torch.float64).T, expected_class
        )
        g = torch.tensor([r["global_norm"] for r in rows])
        c = torch.tensor([r["class_norm"] for r in rows]).T
        expected = 0.2 * g + 0.8 * (0.5 * c.mean(0) + 0.5 * c.max(0).values)
        torch.testing.assert_close(torch.tensor([r["diagnosis"] for r in rows]), expected)
        self.assertEqual(result["class_counts"], [2, 2, 2, 2])
        self.assertEqual(result["loss"], "original mutually-exclusive four-class CrossEntropyLoss")

    def test_class_scores_invariant_to_batch_partition(self):
        groups = candidate_dependency_groups(self.model, "Stem")
        one = diagnosis_taylor(self.model, [(self.x, self.y, self.labels)], groups)
        four = diagnosis_taylor(
            self.model,
            [
                (self.x[i : i + 2], self.y[i : i + 2], self.labels[i : i + 2])
                for i in range(0, 8, 2)
            ],
            groups,
        )
        for key in one["candidate_groups"]:
            torch.testing.assert_close(
                torch.tensor(one["candidate_groups"][key]["class_raw"]),
                torch.tensor(four["candidate_groups"][key]["class_raw"]),
                rtol=2e-4,
                atol=1e-7,
            )

    def test_importance_no_mutation_and_failure_hook_cleanup(self):
        self.model.train()
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        groups = candidate_dependency_groups(self.model, "Stem")
        diagnosis_taylor(self.model, [(self.x, self.y, self.labels)], groups)
        self.assertTrue(self.model.training)
        for k, v in before.items():
            self.assertTrue(torch.equal(v, self.model.state_dict()[k]))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        one_class_y = torch.zeros_like(self.y)
        one_class_ovr = torch.nn.functional.one_hot(one_class_y, num_classes=4).float()
        with self.assertRaisesRegex(ValueError, "lacks a CE class"):
            diagnosis_taylor(self.model, [(self.x, one_class_y, one_class_ovr)], groups)
        self.assertTrue(self.model.training)
        self.assertTrue(
            all(not module._forward_hooks for module in self.model.group_modules.values())
        )

    def test_invalid_labels_and_zero_score_finite(self):
        groups = candidate_dependency_groups(self.model, "Stem")
        with self.assertRaises(ValueError):
            diagnosis_taylor(self.model, [(self.x, self.y, self.y)], groups)
        wrong = self.labels.roll(1, dims=1)
        with self.assertRaisesRegex(ValueError, "exactly encode"):
            diagnosis_taylor(self.model, [(self.x, self.y, wrong)], groups)
        with self.assertRaises(ValueError):
            diagnosis_taylor(self.model, [], groups, lam=2)
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()
        result = diagnosis_taylor(self.model, [(self.x, self.y, self.labels)], groups)
        self.assertTrue(all(row["diagnosis"] == 0 for row in result["candidate_groups"].values()))

    def test_dependency_chain_and_exact_masked_dense_equivalence(self):
        model = prune_channels(self.model, {"Block01.output": [0]})
        self.assertEqual(len(dependency_plan(model, "Stem", 0)), 1)
        plan = dependency_plan(model, "Stem", 1)
        self.assertEqual(set(plan), {"Stem", "Block01.output", "Block02.output", "Block03.output"})
        candidate = prune_channels(model, plan)
        handles = []
        for name, indices in plan.items():
            module = model.stages["Stem" if name == "Stem" else name.split(".")[0]]

            def mask(module, inputs, output, indices=indices):
                masked = output.clone()
                masked[:, indices] = 0
                return masked

            handles.append(module.register_forward_hook(mask))
        with torch.no_grad():
            expected = model(self.x)
        for handle in handles:
            handle.remove()
        with torch.no_grad():
            torch.testing.assert_close(candidate(self.x), expected, rtol=2e-5, atol=1e-6)
            prefix, tail = split_model(candidate, "Stem")
            torch.testing.assert_close(candidate(self.x), tail(prefix(self.x)), rtol=0, atol=0)
        self.assertLess(
            measure_structure(candidate)["parameters"], measure_structure(model)["parameters"]
        )

    def test_profile_anchor_and_dtype_bytes_validated(self):
        profile = fixture_profile(self.model)
        estimator = ProfileScaledCost(self.model, profile, 137.5, 5.0, 7.0)
        base = estimator.estimate(self.model, "Stem")
        cut = prune_channels(self.model, {"Stem": [0]})
        after = estimator.estimate(cut, "Stem")
        self.assertEqual(base["payload_bytes"] - after["payload_bytes"], 32 * 4)
        self.assertGreater(base["total_ms_hat"] - after["total_ms_hat"], 0)
        self.assertAlmostEqual(base["device_ms_hat"], 5 * 0.01)
        self.assertEqual(base["overhead_ms_hat"], 7.0)
        self.assertAlmostEqual(
            base["total_ms_hat"],
            base["device_ms_hat"] + base["server_ms_hat"] + base["transmission_ms_hat"] + 7.0,
        )
        profile["stages"][0]["bytes"] += 4
        with self.assertRaisesRegex(ValueError, "does not match"):
            ProfileScaledCost(self.model, profile)
        with self.assertRaises(ValueError):
            root_group("Input")
        with self.assertRaises(ValueError):
            root_group("FC")

    def test_projection_groups_shrink_real_cut_tensor(self):
        estimator = ProfileScaledCost(self.model, fixture_profile(self.model))
        for cut in ["Block04", "Block16"]:
            with self.subTest(cut=cut):
                candidate = prune_channels(self.model, dependency_plan(self.model, cut, 1))
                before, after = estimator.estimate(self.model, cut), estimator.estimate(
                    candidate, cut
                )
                self.assertLess(after["payload_bytes"], before["payload_bytes"])
                with torch.no_grad():
                    prefix, tail = split_model(candidate, cut)
                    torch.testing.assert_close(
                        candidate(self.x), tail(prefix(self.x)), rtol=0, atol=0
                    )

    def test_no_positive_utility_keeps_source_checkpoint_structure(self):
        estimator = ProfileScaledCost(self.model, fixture_profile(self.model))
        candidate, result = allocate(
            self.model, "Stem", risks(self.model, [0.1] * 4), estimator, 2, min_gain_ms=1e12
        )
        self.assertEqual(result["selected_root_channels"], 0)
        self.assertEqual(candidate.cfg, self.model.cfg)

    def test_utility_selects_gain_risk_not_lowest_risk(self):
        model = prune_channels(self.model, {"Block01.output": [0]})
        estimator = ProfileScaledCost(model, fixture_profile(model), 1e12, 5.0)
        # ID 0 has lower risk, but ID 1 enables a larger legal identity chain.
        importance = risks(model, [0.01, 0.02, 10.0, 10.0])
        candidate, result = allocate(model, "Stem", importance, estimator, 1)
        self.assertEqual(result["selected_root_channels"], 1)
        chosen = result["selections"][0]
        self.assertEqual(chosen["root_original_id"], 1)
        lowest = min(result["trials"], key=lambda r: r["risk_proxy"])
        self.assertEqual(lowest["root_original_id"], 0)
        self.assertGreater(chosen["utility"], lowest["utility"])
        self.assertEqual(chosen["bytes_saved"], lowest["bytes_saved"])
        self.assertGreater(
            chosen["delta_device_ms_hat"] + chosen["delta_server_ms_hat"],
            lowest["delta_device_ms_hat"] + lowest["delta_server_ms_hat"],
        )

    def test_greedy_recomputes_marginals_and_preserves_source(self):
        model = prune_channels(self.model, {"Block01.output": [0]})
        old = {k: v.clone() for k, v in model.state_dict().items()}
        estimator = ProfileScaledCost(model, fixture_profile(model))
        candidate, result = allocate(
            model, "Stem", risks(model, [0.01, 0.02, 10.0, 10.0]), estimator, 2
        )
        self.assertEqual(result["selected_root_channels"], 2)
        choices = result["selections"]
        self.assertEqual(
            choices[0]["after"]["payload_bytes"], choices[1]["before"]["payload_bytes"]
        )
        self.assertNotEqual(choices[0]["root_original_id"], choices[1]["root_original_id"])
        self.assertEqual(candidate.group_sizes["Stem"], 2)
        for k, v in old.items():
            self.assertTrue(torch.equal(v, model.state_dict()[k]))

    def test_negative_gain_not_pruned_and_width_one_protected(self):
        b = {
            "payload_bytes": 8,
            "device_ms_hat": 1.0,
            "server_ms_hat": 1.0,
            "transmission_ms_hat": 1.0,
            "overhead_ms_hat": 0.0,
        }
        a = {
            "payload_bytes": 4,
            "device_ms_hat": 9.0,
            "server_ms_hat": 1.0,
            "transmission_ms_hat": 0.5,
            "overhead_ms_hat": 0.0,
        }
        self.assertEqual(utility(0.2, b, a)["utility"], 0.0)
        with self.assertRaises(ValueError):
            utility(float("nan"), b, a)
        with self.assertRaises(ValueError):
            utility(0.2, b, b)
        model = prune_channels(self.model, {"Stem": [0, 1, 2]})
        estimator = ProfileScaledCost(model, fixture_profile(model))
        candidate, result = allocate(model, "Stem", risks(model), estimator, 3)
        self.assertEqual(result["selected_root_channels"], 0)
        self.assertEqual(candidate.group_sizes["Stem"], 1)
