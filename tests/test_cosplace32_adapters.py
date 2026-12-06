import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from vpr_baseline.adapters import AdapterConfig, MLPAdapter, load_adapter
from vpr_baseline.cache import DescriptorSet, SplitCache
from vpr_baseline.data import ImageRecord
from vpr_baseline.quantum import ReuploadingQuantumMixer
from vpr_baseline.retrieval import l2_normalize
from vpr_baseline.training import TrainConfig, train_adapter


class CosPlace32AdapterTests(unittest.TestCase):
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
            for transform, count in (("mlp", 2112), ("quantum32", 1120)):
                torch.manual_seed(42)
                model = MLPAdapter(AdapterConfig("residual", 32, 32, descriptor_dim=32, transform=transform))
                projected, readout, correction, _ = model.components(inputs)
                self.assertEqual(readout.shape, (2, 32))
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                torch.testing.assert_close(model(inputs), l2_normalize(inputs + 0.1 * correction))
                if transform == "quantum32":
                    torch.testing.assert_close(projected, inputs, rtol=0, atol=0)
                heads.append(model.up.state_dict())
        for key in heads[0]:
            torch.testing.assert_close(heads[0][key], heads[1][key], rtol=0, atol=0)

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
            for transform in ("mlp", "quantum32"):
                config = AdapterConfig("residual", 32, 32, descriptor_dim=32, transform=transform)
                folder = Path(directory) / transform
                result = train_adapter(config, TrainConfig(epochs=2, seed=42), caches["train"], labels,
                                       caches["val"], labels, folder)
                loaded, epoch = load_adapter(folder / "best.pt", caches["val"])
                self.assertEqual(loaded.config, config)
                digests.append(result["triplet_order_sha256"])
                if transform == "quantum32":
                    updated = result["history"][epoch - 1]["mixer_diagnostics"]
                    self.assertGreater(updated["mixer_gradient_norm"], 0)
                    self.assertGreater(updated["mixer_parameter_drift"], 0)
        self.assertEqual(digests[0], digests[1])
