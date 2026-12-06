"""Direct and residual adapters for frozen CosPlace descriptors."""

import math
from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError

import torch
from torch import Tensor, nn

from .cache import SplitCache
from .model import CHECKPOINTS, DESCRIPTOR_DIM
from .quantum import (
    QUBITS, AmplitudeQuantumMixer, ClassicalMixer, FiveQubitAngleMixer, QuantumMixer, ReuploadingQuantumMixer,
)
from .retrieval import evaluate_recall, evaluate_retrieval, l2_normalize

ADAPTER_KINDS = ("direct", "residual")
BOTTLENECK_ACTIVATIONS = ("relu", "leaky_relu")
NATIVE_QUANTUM_TRANSFORMS = ("quantum32", "amplitude32", "angle32")
BLOCK_AMPLITUDE_TRANSFORMS = ("block_amplitude_zero", "block_amplitude_signed")
ADAPTER_TRANSFORMS = ("mlp", "quantum", "surrogate", "identity", *NATIVE_QUANTUM_TRANSFORMS,
                      *BLOCK_AMPLITUDE_TRANSFORMS)
AMPLITUDE_BLOCK_WIDTH = 32
LEAKY_RELU_SLOPE = 0.01
RESIDUAL_UP_INIT_SCALE = 0.05
CHECKPOINT_VERSION = 1
FEATURE_FIELDS = (
    "descriptor_dim", "checkpoint_sha256", "image_size_hw", "resize", "rgb_mean", "rgb_std", "l2_normalized"
)


def canonicalize_amplitude_blocks(blocks: Tensor) -> tuple[Tensor, Tensor]:
    """Return canonical unit blocks and signed norms, with zeros fixed at zero."""
    # argmax returns the first maximal index. Scaling by that signed component
    # before the norm keeps tiny, nonzero blocks from underflowing.
    pivots = blocks.abs().argmax(dim=-1, keepdim=True)
    peaks = blocks.gather(-1, pivots)
    nonzero = peaks != 0
    scaled = blocks / torch.where(nonzero, peaks, 1)
    norms = scaled.norm(dim=-1, keepdim=True)
    return scaled / torch.where(nonzero, norms, 1), peaks * norms


@dataclass(frozen=True)
class AdapterConfig:
    kind: str
    down_dim: int = 8
    hidden_dim: int = 4
    alpha: float = 0.1
    up_bias: bool = True
    activation: str = "relu"
    transform: str = "mlp"
    circuit_depth: int = 2
    entangle: bool = True
    train_quantum: bool = True
    descriptor_dim: int = DESCRIPTOR_DIM

    def __post_init__(self) -> None:
        if self.kind not in ADAPTER_KINDS:
            raise ValueError(f"unknown adapter kind: {self.kind}")
        if any(type(size) is not int or size <= 0 for size in (self.down_dim, self.hidden_dim)):
            raise ValueError("adapter widths must be positive integers")
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        if type(self.up_bias) is not bool:
            raise ValueError("up_bias must be boolean")
        if self.transform not in ADAPTER_TRANSFORMS:
            raise ValueError(f"unknown bottleneck transform: {self.transform}")
        if self.descriptor_dim not in CHECKPOINTS:
            raise ValueError(f"unsupported CosPlace descriptor dimension: {self.descriptor_dim}")
        if self.descriptor_dim == 32 and (
            self.kind != "residual" or self.transform not in ("mlp", *NATIVE_QUANTUM_TRANSFORMS)
            or (self.down_dim, self.hidden_dim) != (32, 32)
        ):
            raise ValueError("CosPlace-32 requires a residual adapter with 32-wide layers")
        if self.transform in NATIVE_QUANTUM_TRANSFORMS and self.descriptor_dim != 32:
            raise ValueError(f"{self.transform} requires native CosPlace-32 descriptors")
        if self.transform in BLOCK_AMPLITUDE_TRANSFORMS and (self.descriptor_dim != DESCRIPTOR_DIM or self.kind != "residual"):
            raise ValueError("block amplitude encoding requires a CosPlace-512 residual adapter")
        if self.transform in ("quantum", "surrogate", "identity") and self.hidden_dim != QUBITS:
            raise ValueError("mixer controls require a four-dimensional bottleneck")
        if type(self.circuit_depth) is not int or self.circuit_depth < 1:
            raise ValueError("circuit depth must be a positive integer")
        if type(self.entangle) is not bool or type(self.train_quantum) is not bool:
            raise ValueError("entangle and train_quantum must be boolean")
        variable_depth = ("quantum", "amplitude32", "angle32", *BLOCK_AMPLITUDE_TRANSFORMS)
        if self.transform not in variable_depth and self.circuit_depth != 2:
            raise ValueError("this transform does not accept a custom circuit depth")
        if self.transform != "quantum" and (not self.entangle or not self.train_quantum):
            raise ValueError("entanglement and freezing options require the four-qubit quantum transform")
        classical_residual = self.kind == "residual" and self.transform == "mlp"
        if classical_residual and not self.up_bias:
            raise ValueError("up_bias must be boolean and may only be disabled for the Direct adapter")
        if self.activation not in BOTTLENECK_ACTIVATIONS:
            raise ValueError(f"unknown bottleneck activation: {self.activation}")
        if classical_residual and self.activation != "relu":
            raise ValueError("LeakyReLU is available only for the Direct adapter")


class MLPAdapter(nn.Module):
    def __init__(self, config: AdapterConfig) -> None:
        super().__init__()
        self.config = config
        activation = nn.LeakyReLU(LEAKY_RELU_SLOPE) if config.activation == "leaky_relu" else nn.ReLU()
        if config.transform in BLOCK_AMPLITUDE_TRANSFORMS:
            self.down = nn.Identity()
            self.mlp = nn.Identity()
            self.up = nn.Linear(AMPLITUDE_BLOCK_WIDTH + 1, AMPLITUDE_BLOCK_WIDTH, bias=config.up_bias)
        elif config.descriptor_dim == 32:
            self.up = nn.Linear(32, 32, bias=config.up_bias)
            self.down = nn.Identity()
            self.mlp = nn.Sequential(nn.Linear(32, 32), activation) if config.transform == "mlp" else nn.Identity()
        else:
            self.down = nn.Linear(config.descriptor_dim, config.down_dim)
            self.mlp = nn.Sequential(nn.Linear(config.down_dim, config.hidden_dim), activation)
            self.up = nn.Linear(config.hidden_dim, config.descriptor_dim, bias=config.up_bias)
        self.mixer: nn.Module | None = None
        if config.transform == "quantum":
            self.mixer = QuantumMixer(config.circuit_depth, entangle=config.entangle, trainable=config.train_quantum)
        elif config.transform == "quantum32":
            self.mixer = ReuploadingQuantumMixer()
        elif config.transform in ("amplitude32", *BLOCK_AMPLITUDE_TRANSFORMS):
            self.mixer = AmplitudeQuantumMixer(config.circuit_depth)
        elif config.transform == "angle32":
            self.mixer = FiveQubitAngleMixer(config.circuit_depth)
        elif config.transform == "surrogate":
            self.mixer = ClassicalMixer()
        elif config.transform == "identity":
            self.mixer = nn.Identity()
        if (self.mixer is not None or config.descriptor_dim == 32) and config.kind == "residual":
            with torch.no_grad():
                self.up.weight.mul_(RESIDUAL_UP_INIT_SCALE)
                if self.up.bias is not None:
                    self.up.bias.mul_(RESIDUAL_UP_INIT_SCALE)

    def _block_components(self, descriptors: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        blocks = descriptors.reshape(-1, AMPLITUDE_BLOCK_WIDTH)
        canonical, signed_norms = canonicalize_amplitude_blocks(blocks)
        active = signed_norms[:, 0].nonzero().flatten()
        measurements = torch.zeros_like(blocks)
        if active.numel():
            measurements = measurements.index_copy(0, active, self.mixer(canonical.index_select(0, active)))
        norm_slot = signed_norms if self.config.transform == "block_amplitude_signed" else torch.zeros_like(signed_norms)
        inputs = torch.cat((measurements, norm_slot), dim=-1)
        delta = torch.where(signed_norms != 0, self.up(inputs), 0).reshape_as(descriptors)
        blocks_per_descriptor = descriptors.shape[1] // AMPLITUDE_BLOCK_WIDTH
        raw = descriptors + self.config.alpha * delta
        return canonical.reshape_as(descriptors), inputs.unflatten(0, (len(descriptors), blocks_per_descriptor)), delta, raw

    def components(self, descriptors: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        dim = self.config.descriptor_dim
        if descriptors.ndim != 2 or descriptors.shape[1] != dim:
            raise ValueError(f"expected a (batch, {dim}) descriptor matrix")
        if self.config.transform in BLOCK_AMPLITUDE_TRANSFORMS:
            return self._block_components(descriptors)
        bottleneck = self.mlp(self.down(descriptors))
        features = self.mixer(bottleneck) if self.mixer is not None else bottleneck
        delta = self.up(features)
        raw = descriptors + self.config.alpha * delta if self.config.kind == "residual" else delta
        return bottleneck, features, delta, raw

    def forward(self, descriptors: Tensor) -> Tensor:
        return l2_normalize(self.components(descriptors)[-1])


def feature_spec(cache: SplitCache) -> dict:
    if cache.provenance["descriptor_dim"] not in CHECKPOINTS:
        raise ValueError("adapters require 32- or 512-dimensional CosPlace descriptors")
    return {field: cache.provenance[field] for field in FEATURE_FIELDS if field in cache.provenance}


def load_adapter(path: Path, cache: SplitCache) -> tuple[MLPAdapter, int]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["version"] != CHECKPOINT_VERSION:
            raise ValueError(f"{path}: unsupported adapter checkpoint version")
        if checkpoint["feature_spec"] != feature_spec(cache):
            raise ValueError(f"{path}: adapter checkpoint and descriptor cache use different features")
        with torch.random.fork_rng(devices=[]):
            model = MLPAdapter(AdapterConfig(**checkpoint["adapter"]))
        if model.config.descriptor_dim != cache.provenance["descriptor_dim"]:
            raise ValueError(f"{path}: adapter descriptor dimension differs from the cache")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        epoch = checkpoint["epoch"]
        if type(epoch) is not int or epoch < 1:
            raise ValueError(f"{path}: invalid adapter checkpoint epoch")
    except (KeyError, TypeError, EOFError, UnpicklingError) as exc:
        raise ValueError(f"{path}: invalid adapter checkpoint") from exc
    return model.eval(), epoch


@torch.inference_mode()
def evaluate_adapter(
    model: MLPAdapter, cache: SplitCache, positives: list[set[int]], query_batch_size: int = 256,
    *, include_mrr: bool = False,
) -> dict[str, float]:
    evaluate = evaluate_retrieval if include_mrr else evaluate_recall
    return evaluate(
        model(cache.query.descriptors), model(cache.gallery.descriptors), positives, query_batch_size
    )
