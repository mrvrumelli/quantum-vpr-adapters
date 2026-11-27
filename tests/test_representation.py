import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from vpr_baseline.data import load_manifests
from vpr_baseline.quantum import QuantumMixer
from vpr_baseline.representation import input_jacobians, linear_cka, perturbation_gain, residual_geometry
from vpr_baseline.residual_study import paired_block_bootstrap
from vpr_baseline.retrieval import l2_normalize


class RepresentationTests(unittest.TestCase):
    def test_linear_cka_invariances_and_constant_case(self):
        points = torch.tensor([[-2., 0.], [1., 0.], [1., -1.], [2., 4.]], dtype=torch.float64)
        transformed = 7 * points[:, [1, 0]] + torch.tensor([3., 12.])
        self.assertAlmostEqual(linear_cka(points, transformed), 1)
        self.assertAlmostEqual(linear_cka(points, torch.cat((transformed, torch.zeros(4, 1)), dim=1)), 1)
        self.assertLess(linear_cka(points, points[[0, 3, 2, 1]]), 1)
        self.assertIsNone(linear_cka(points, torch.full((4, 3), 0.1)))

    def test_jacobian_and_perturbation_gain_for_linear_map(self):
        points = torch.ones(3, 4, dtype=torch.float64)
        mixer = nn.Linear(4, 4, bias=False, dtype=torch.float64)
        diagonal = torch.tensor([2, 1, 0.5, 0], dtype=points.dtype)
        with torch.no_grad():
            mixer.weight.copy_(diagonal.diag())
        expected = mixer.weight.detach().expand(3, 4, 4)
        torch.testing.assert_close(input_jacobians(mixer, points), expected)
        torch.testing.assert_close(torch.linalg.svdvals(expected)[0], diagonal)
        gain = (diagonal.square().mean().sqrt()).expand(len(points))
        torch.testing.assert_close(perturbation_gain(mixer, points, 0.1), gain)

    def test_quantum_input_jacobian_against_central_differences(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(34)
            circuit = QuantumMixer().double()
        points = torch.tensor([[0.1, -0.4, 0.3, 0.2], [-0.7, 0.1, 0.5, -0.13]], dtype=torch.float64)
        differences = []
        step = 1e-6
        with torch.no_grad():
            for axis in torch.eye(4, dtype=points.dtype):
                differences.append((circuit(points + step * axis) - circuit(points - step * axis)) / (2 * step))
        torch.testing.assert_close(input_jacobians(circuit, points), torch.stack(differences, dim=-1), atol=1e-8, rtol=1e-7)

    def test_residual_direction_and_geometry(self):
        original = l2_normalize(torch.tensor([[1., 0.], [0., 1.], [-1., 0.]]))
        parallel = 2 * original
        stats = residual_geometry(original, original + parallel, parallel)
        self.assertAlmostEqual(stats["correction_cosine_to_original_mean"], 1)
        self.assertAlmostEqual(stats["descriptor_cka"], 1)
        self.assertEqual(stats["orthogonal_correction_mean"], 0)
        self.assertEqual(stats["displacement_mean"], 0)
        correction = original[:, [1, 0]]
        stats = residual_geometry(original, original + correction, correction)
        self.assertEqual(stats["orthogonal_correction_mean"], 1)
        self.assertAlmostEqual(stats["displacement_mean"], (2 - 2**0.5)**0.5)

    def test_bootstrap_weights_partial_block_by_query_count(self):
        diffs = np.array([[0., 0., 0., 0., 1.]])
        frames = tuple(range(5))
        # With one draw, seed 42 picks each of the two blocks once.
        result = paired_block_bootstrap(diffs, frames, block_length=4, partial_block=True, repeats=1, seed=42)
        np.testing.assert_allclose(result, (0.2, 0.2))
        with self.assertRaisesRegex(ValueError, "equal-length"):
            paired_block_bootstrap(diffs, frames, block_length=4)

    def test_explicit_validation_manifest_can_be_loaded_without_test_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "val").mkdir()
            for role in ("gallery", "query"):
                (root / "val" / f"{role}.csv").write_text(f"image_id,path\n{role}-1,{role}/01.jpg\n")
            manifests = load_manifests(root, splits=("val",))
            self.assertEqual(list(manifests), ["val"])
            with self.assertRaisesRegex(ValueError, "unique"):
                load_manifests(root, splits=("val", "val"))
