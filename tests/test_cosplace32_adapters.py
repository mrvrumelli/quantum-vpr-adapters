import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from vpr_baseline.adapters import AdapterConfig, MLPAdapter, load_adapter
from vpr_baseline.cache import DescriptorSet, SplitCache
from vpr_baseline.data import ImageRecord
from vpr_baseline.quantum import AmplitudeQuantumMixer, FiveQubitAngleMixer, ReuploadingQuantumMixer
from vpr_baseline.retrieval import l2_normalize
from vpr_baseline.training import TrainConfig, train_adapter


class CosPlace32AdapterTests(unittest.TestCase):
    def test_five_qubit_angle_mapping_and_partial_round(self):
        circuit = FiveQubitAngleMixer(depth=2).double()
        inputs = l2_normalize(torch.arange(-35., 29., dtype=torch.float64).reshape(2, 32))
        with patch.object(circuit, "_ry", wraps=circuit._ry) as ry, \
             patch.object(circuit, "_rz", wraps=circuit._rz) as rz, \
             patch.object(circuit, "_chain", wraps=circuit._chain) as chain:
            state = circuit.prepare_state(inputs)
        self.assertEqual(ry.call_count, 32)
        self.assertEqual([call.args[1] for call in ry.call_args_list], list(range(5)) * 6 + [0, 1])
        for component, call in enumerate(ry.call_args_list):
            torch.testing.assert_close(call.args[2], math.pi * inputs[:, component], rtol=0, atol=0)
        self.assertEqual([call.args[1] for call in rz.call_args_list], list(range(5)) * 6)
        self.assertEqual(chain.call_count, 6)
        for call in rz.call_args_list:
            self.assertEqual(call.args[2].item(), math.pi / 4)
        torch.testing.assert_close(state.abs().square().sum(dim=1), torch.ones(2, dtype=inputs.dtype))

    def test_interleaving_distinguishes_inputs_with_equal_per_wire_angle_sums(self):
        circuit = FiveQubitAngleMixer(depth=2).double()
        inputs = torch.zeros(2, 32, dtype=torch.float64)
        inputs[0, 0] = inputs[1, 5] = 1
        initial = circuit.prepare_state(inputs)
        overlap = (initial[0].conj() * initial[1]).sum().abs().item()
        self.assertLess(overlap, 0.99)

    def test_signed_amplitude_preparation_and_relative_sign_readout(self):
        circuit = AmplitudeQuantumMixer(depth=2).double()
        z = torch.zeros(1, 32, dtype=torch.float64)
        z[0, 1], z[0, 16] = 3, -4
        initial = circuit.prepare_state(z)
        torch.testing.assert_close(initial.real, z / 5)
        self.assertEqual(torch.count_nonzero(initial.imag).item(), 0)
        self.assertEqual(len(set(circuit.supports)), 16)
        # With zero rotations, wire 4 is unchanged by the CNOT chain for these states.
        inputs = torch.zeros(3, 32, dtype=z.dtype)
        inputs[0, [0, 16]] = 1
        inputs[1] = -inputs[0]
        inputs[2] = inputs[0]
        inputs[2, 16] = -1
        with torch.no_grad():
            circuit.angles.zero_()
            output = circuit(inputs)
        self.assertEqual(output.shape, (3, 32))
        torch.testing.assert_close(output[0], output[1], rtol=0, atol=0)
        torch.testing.assert_close(output[:, 20], z.new_tensor([1, 1, -1]))  # X on wire 4.

    def test_amplitude_gradients_and_global_sign_at_nonzero_angles(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            circuit = AmplitudeQuantumMixer(depth=2).double()
        z = torch.linspace(-0.2, 0.3, 32, dtype=torch.float64).unsqueeze(0)
        probe = torch.linspace(-1, 1, 32, dtype=z.dtype)
        score = (circuit(z) * probe).sum()
        (gradient,) = torch.autograd.grad(score, (circuit.angles,))
        self.assertTrue((gradient.flatten(1).norm(dim=1) > 0).all())
        with torch.no_grad():
            torch.testing.assert_close(circuit(z), circuit(-z), rtol=0, atol=0)
            angle = circuit.angles[0, 0, 1]
            start, epsilon = angle.item(), 1e-6
            angle.fill_(start + epsilon)
            high = (circuit(z) * probe).sum()
            angle.fill_(start - epsilon)
            low = (circuit(z) * probe).sum()
            angle.fill_(start)
        torch.testing.assert_close(gradient[0, 0, 1], (high - low) / (2 * epsilon), rtol=1e-6, atol=1e-8)

    def test_all_input_components_map_to_the_documented_wires_and_observables(self):
        circuit = ReuploadingQuantumMixer().double()
        self.assertEqual(len(set(circuit.pairs)), 24)
        self.assertEqual([sum(wire in pair for pair in circuit.pairs) for wire in range(8)], [6] * 8)
        expected = []
        for component in range(32):
            round_index, wire = divmod(component, 8)
            state = 1 << wire
            for _ in range(round_index, 4):
                for control in range(7):
                    state ^= ((state >> control) & 1) << (control + 1)
            signs = [1 - 2 * ((state >> i) & 1) for i in range(8)]
            expected.append(signs + [signs[i] * signs[j] for i, j in circuit.pairs])
        inputs = torch.eye(32, dtype=torch.float64)
        with torch.no_grad():
            circuit.angles.zero_()
            output = circuit(inputs)
        torch.testing.assert_close(output, inputs.new_tensor(expected), rtol=0, atol=1e-12)

    def test_eight_wire_input_and_parameter_gradients_against_finite_differences(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            circuit = ReuploadingQuantumMixer().double()
        x = torch.linspace(-0.2, 0.24, 32, dtype=torch.float64).unsqueeze(0).requires_grad_()
        probe = torch.linspace(-1, 1, 32, dtype=x.dtype)
        def objective(z):
            return (circuit(z) * probe).sum()

        x_grad, theta_grad = torch.autograd.grad(objective(x), (x, circuit.angles))
        self.assertTrue((theta_grad.flatten(1).norm(dim=1) > 0).all())
        epsilon = 1e-6
        with torch.no_grad():
            for i in (0, 8, 16, 24):
                offset = torch.zeros_like(x)
                offset[0, i] = epsilon
                numerical = (objective(x + offset) - objective(x - offset)) / (2 * epsilon)
                torch.testing.assert_close(x_grad[0, i], numerical, rtol=1e-6, atol=1e-8)
            angle = circuit.angles[2, 3, 0]
            initial = angle.item()
            angle.fill_(initial + epsilon)
            positive = objective(x)
            angle.fill_(initial - epsilon)
            numerical = (positive - objective(x)) / (2 * epsilon)
            angle.fill_(initial)
            torch.testing.assert_close(theta_grad[2, 3, 0], numerical, rtol=1e-6, atol=1e-8)

    def test_residual_forms_counts_and_matching_output_initialization(self):
        inputs = l2_normalize(torch.arange(1., 65.).reshape(2, 32))
        heads = []
        with torch.random.fork_rng(devices=[]):
            for transform, count in (("mlp", 2112), ("quantum32", 1120), ("amplitude32", 1076), ("angle32", 1076)):
                torch.manual_seed(42)
                model = MLPAdapter(AdapterConfig("residual", 32, 32, descriptor_dim=32, transform=transform))
                projected, readout, correction, _ = model.components(inputs)
                self.assertEqual(readout.shape, (2, 32))
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                torch.testing.assert_close(model(inputs), l2_normalize(inputs + 0.1 * correction))
                if transform != "mlp":
                    torch.testing.assert_close(projected, inputs, rtol=0, atol=0)
                heads.append(model.up.state_dict())
        for head in heads[1:]:
            for key, value in heads[0].items():
                torch.testing.assert_close(value, head[key], rtol=0, atol=0)

    def test_same_sampled_triplets_and_quantum_parameter_updates_after_checkpointing(self):
        rng = torch.Generator().manual_seed(7)
        caches = {}
        for split, start in (("train", 0), ("val", 40)):
            groups = {}
            descriptors = l2_normalize(torch.randn(4, 32, generator=rng))
            for role, order in (("query", descriptors), ("gallery", descriptors.roll(1, dims=0))):
                images = tuple(ImageRecord(f"{split}-{role}-{i}", f"{split}/{role}/Image{i:03d}.jpg")
                               for i in range(start, start + 40, 10))
                groups[role] = DescriptorSet(images, order)
            caches[split] = SplitCache(split, {"descriptor_dim": 32}, **groups)
        labels = [{row} for row in range(4)]
        digests = []
        with TemporaryDirectory() as directory:
            for transform in ("mlp", "quantum32", "amplitude32", "angle32"):
                config = AdapterConfig("residual", 32, 32, descriptor_dim=32, transform=transform)
                folder = Path(directory) / transform
                result = train_adapter(config, TrainConfig(epochs=2, seed=42), caches["train"], labels,
                                       caches["val"], labels, folder)
                loaded, epoch = load_adapter(folder / "best.pt", caches["val"])
                self.assertEqual(loaded.config, config)
                digests.append(result["triplet_order_sha256"])
                if transform != "mlp":
                    updated = result["history"][epoch - 1]["mixer_diagnostics"]
                    self.assertGreater(updated["mixer_gradient_norm"], 0)
                    self.assertGreater(updated["mixer_parameter_drift"], 0)
        self.assertEqual(len(set(digests)), 1)
