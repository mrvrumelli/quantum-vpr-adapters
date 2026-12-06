import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from vpr_baseline.adapters import AdapterConfig, MLPAdapter, canonicalize_amplitude_blocks, load_adapter
from vpr_baseline.cache import DescriptorSet, SplitCache
from vpr_baseline.data import ImageRecord
from vpr_baseline.retrieval import l2_normalize
from vpr_baseline.training import TrainConfig, train_adapter


class BlockAmplitudeTests(unittest.TestCase):
    def test_signed_norm_canonicalization_and_first_tie(self):
        block = torch.zeros(32, dtype=torch.float64)
        block[[1, 5, 8]] = torch.tensor([-4., 4., 2.], dtype=block.dtype)
        inputs = torch.stack((block, -block, 2 * block, torch.zeros_like(block)))
        canonical, norms = canonicalize_amplitude_blocks(inputs)
        torch.testing.assert_close(canonical[:3], canonical[:1].expand(3, -1), atol=0, rtol=0)
        torch.testing.assert_close(norms[:, 0], block.new_tensor([-6., 6., -12., 0.]))
        torch.testing.assert_close(canonical * norms, inputs)
        torch.testing.assert_close(canonical[3], torch.zeros_like(block))

    def test_tiny_nonzero_block_prepares_a_unit_vector(self):
        inputs = torch.zeros(1, 32, dtype=torch.float32)
        inputs[0, 0] = -1e-30
        canonical, norms = canonicalize_amplitude_blocks(inputs)
        self.assertEqual(norms.item(), inputs[0, 0].item())
        self.assertEqual(canonical.norm().item(), 1)
        torch.testing.assert_close(canonical * norms, inputs, atol=0, rtol=0)

    def test_components_keep_block_order_and_skip_zeros(self):
        blocks = torch.arange(-512., 512.).reshape(2, 16, 32) / 512
        blocks[0, 1] = blocks[1, 14] = 0
        descriptors = l2_normalize(blocks.reshape(2, 512))
        reconstructed = torch.cat(tuple(descriptors.split(32, dim=1)), dim=1)
        self.assertTrue(torch.equal(descriptors, reconstructed))
        blocks = descriptors.reshape(2, 16, 32)
        active = blocks.abs().amax(dim=-1) != 0
        for variant in ("zero", "signed"):
            model = MLPAdapter(AdapterConfig("residual", transform=f"block_amplitude_{variant}"))
            with torch.no_grad():
                model.up.bias.fill_(0.1)
            with patch.object(model.mixer, "forward", wraps=model.mixer.forward) as call:
                canonical, readout, correction, raw = model.components(descriptors)
                call.assert_called_once()
            u, m = canonicalize_amplitude_blocks(blocks)
            torch.testing.assert_close(call.call_args.args[0], u[active])
            with torch.no_grad():
                separate = torch.cat([model.mixer(row.unsqueeze(0)) for row in u[active]])
            torch.testing.assert_close(readout[active][:, :-1], separate)
            torch.testing.assert_close(canonical.reshape_as(blocks) * m, blocks)
            torch.testing.assert_close(readout[..., -1:], m if variant == "signed" else torch.zeros_like(m))
            torch.testing.assert_close(correction.reshape_as(blocks)[~active], torch.zeros(2, 32))
            torch.testing.assert_close(correction.reshape_as(blocks)[active], model.up(readout[active]))
            torch.testing.assert_close(raw, descriptors + 0.1 * correction)
            self.assertEqual(model(descriptors).shape, (2, 512))
            torch.testing.assert_close(model(descriptors).norm(dim=1), torch.ones(2))
            with patch.object(model.mixer, "forward", side_effect=AssertionError("zero prepared a state")):
                _, readout, correction, raw = model.components(torch.zeros_like(descriptors))
            self.assertTrue(torch.isfinite(readout).all())
            self.assertEqual(torch.count_nonzero(correction).item(), 0)
            self.assertEqual(torch.count_nonzero(raw).item(), 0)

    def test_matched_training_entry_point_updates_shared_circuit(self):
        rng = torch.Generator().manual_seed(7)
        caches = {}
        for split, start in (("train", 0), ("val", 40)):
            desc = l2_normalize(torch.randn(4, 512, generator=rng))
            groups = {}
            for role, vectors in (("query", desc), ("gallery", desc.roll(1, dims=0))):
                ids = tuple(ImageRecord(f"{split}-{role}-{i}", f"{split}/{role}/Image{i:03d}.jpg")
                            for i in range(start, start + 40, 10))
                groups[role] = DescriptorSet(ids, vectors)
            caches[split] = SplitCache(split, {"descriptor_dim": 512}, **groups)
        labels = [{row} for row in range(4)]
        digests = []
        with TemporaryDirectory() as directory:
            for variant in ("zero", "signed"):
                config = AdapterConfig("residual", transform=f"block_amplitude_{variant}")
                folder = Path(directory) / variant
                report = train_adapter(config, TrainConfig(epochs=2, seed=42), caches["train"], labels,
                                       caches["val"], labels, folder)
                model, epoch = load_adapter(folder / "best.pt", caches["val"])
                self.assertEqual(sum(p.numel() for p in model.up.parameters()), 1088)
                self.assertEqual(sum(p.numel() for p in model.mixer.parameters()), 20)
                monitor = report["history"][epoch - 1]["mixer_diagnostics"]
                self.assertGreater(monitor["mixer_gradient_norm"], 0)
                self.assertGreater(monitor["mixer_parameter_drift"], 0)
                digests.append(report["triplet_order_sha256"])
        self.assertEqual(len(set(digests)), 1)
