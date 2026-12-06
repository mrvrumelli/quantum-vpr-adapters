"""Batched differentiable statevector circuits and a classical control."""

import math
from itertools import combinations

import torch
from torch import Tensor, nn

from .retrieval import l2_normalize

QUBITS = 4
STATE_SIZE = 2**QUBITS


def encode_angles(features: Tensor) -> Tensor:
    """Map four real features to angles bounded by ±pi."""
    if features.ndim != 2 or features.shape[1] != QUBITS or features.dtype not in (torch.float32, torch.float64):
        raise ValueError("expected a (batch, 4) float32 or float64 feature matrix")
    return math.pi * features.tanh()


def _check_cosplace32(features: Tensor) -> None:
    if features.ndim != 2 or features.shape[1] != 32 or features.dtype not in (torch.float32, torch.float64):
        raise ValueError("expected a (batch, 32) float32 or float64 feature matrix")


class _StatevectorCircuit(nn.Module):
    def __init__(self, qubits: int) -> None:
        super().__init__()
        self.qubits = qubits
        self.state_size = 2**qubits
        # Basis index b uses wire i at bit i. CNOT is its own inverse.
        basis = torch.arange(self.state_size)
        wires = torch.arange(qubits)
        bits = (basis >> wires[:, None]) & 1
        self.register_buffer("partners", basis ^ (1 << wires[:, None]), persistent=False)
        self.register_buffer("z_signs", (1 - 2 * bits).T.to(torch.float32), persistent=False)
        self.register_buffer("cnot_indices", basis ^ (bits[:-1] << (wires[:-1, None] + 1)), persistent=False)
        self.register_buffer("initial", (basis == 0).to(torch.float32), persistent=False)

    def _rotation_parameters(self, depth: int, trainable: bool) -> nn.Parameter:
        angles = torch.empty(depth, self.qubits, 2).uniform_(-0.1, 0.1)
        angles[..., 1].add_(math.pi / 4)
        return nn.Parameter(angles, requires_grad=trainable)

    def _ry(self, state: Tensor, wire: int, theta: Tensor) -> Tensor:
        half = theta[..., None] / 2
        other = state.index_select(1, self.partners[wire])
        return half.cos() * state - half.sin() * self.z_signs[:, wire] * other

    def _rz(self, state: Tensor, wire: int, theta: Tensor) -> Tensor:
        half = theta / 2
        phase = torch.complex(half.cos().expand(self.state_size), -half.sin() * self.z_signs[:, wire])
        return state * phase

    def _encode(self, state: Tensor, angles: Tensor) -> Tensor:
        for wire in range(angles.shape[1]):
            state = self._ry(state, wire, angles[:, wire])
        return state

    def _rotate(self, state: Tensor, layer: Tensor) -> Tensor:
        for wire in range(self.qubits):
            state = self._rz(state, wire, layer[wire, 0])
            state = self._ry(state, wire, layer[wire, 1])
        return state

    def _chain(self, state: Tensor) -> Tensor:
        for indices in self.cnot_indices:
            state = state.index_select(1, indices)
        return state

    @staticmethod
    def _measure(state: Tensor, signs: Tensor) -> Tensor:
        probabilities = state.real.square() + state.imag.square()
        return (probabilities @ signs.to(probabilities.dtype)).clamp(-1, 1)


class QuantumMixer(_StatevectorCircuit):
    """RY encoding, layers of RZ then RY, optional linear CNOT chain, Z readout."""

    def __init__(self, depth: int = 2, *, entangle: bool = True, trainable: bool = True) -> None:
        if type(depth) is not int or depth < 1:
            raise ValueError("circuit depth must be a positive integer")
        super().__init__(QUBITS)
        self.entangle = entangle
        self.angles = self._rotation_parameters(depth, trainable)

    def statevector(self, features: Tensor) -> Tensor:
        angles = encode_angles(features)
        state = self.initial.to(angles.dtype).expand(len(features), -1)
        state = self._encode(state, angles)
        for layer in self.angles:
            state = self._rotate(state, layer)
            if self.entangle:
                state = self._chain(state)
        return state

    def forward(self, features: Tensor) -> Tensor:
        return self._measure(self.statevector(features), self.z_signs)


class ReuploadingQuantumMixer(_StatevectorCircuit):
    """Four rounds encode successive groups of eight inputs into eight wires."""

    rounds = 4
    width = 32
    pairs = tuple((i, j) for i, j in combinations(range(8), 2) if j - i != 4)

    def __init__(self) -> None:
        super().__init__(8)
        self.angles = self._rotation_parameters(self.rounds, trainable=True)
        zz_signs = torch.stack([self.z_signs[:, i] * self.z_signs[:, j] for i, j in self.pairs], dim=1)
        self.register_buffer("readout_signs", torch.cat((self.z_signs, zz_signs), dim=1), persistent=False)

    def statevector(self, features: Tensor) -> Tensor:
        _check_cosplace32(features)
        angles = math.pi * features.reshape(len(features), self.rounds, self.qubits)
        state = self.initial.to(angles.dtype).expand(len(features), -1)
        for group, layer in zip(angles.unbind(dim=1), self.angles, strict=True):
            state = self._chain(self._rotate(self._encode(state, group), layer))
        return state

    def forward(self, features: Tensor) -> Tensor:
        return self._measure(self.statevector(features), self.readout_signs)


class _FiveQubitMixer(_StatevectorCircuit):
    """Shared trainable block and 16 Z-type plus 16 X-type observables."""

    # Single wires, all lexicographic pairs, then the five-wire parity per axis.
    supports = tuple((i,) for i in range(5)) + tuple(combinations(range(5), 2)) + (tuple(range(5)),)

    def __init__(self, depth: int) -> None:
        if type(depth) is not int or depth < 1:
            raise ValueError("circuit depth must be a positive integer")
        super().__init__(5)
        self.angles = self._rotation_parameters(depth, trainable=True)
        basis = torch.arange(self.state_size)
        signs = torch.stack([self.z_signs[:, wires].prod(dim=1) for wires in self.supports], dim=1)
        x_indices = torch.stack([basis ^ sum(1 << wire for wire in wires) for wires in self.supports])
        self.register_buffer("readout_signs", signs, persistent=False)
        self.register_buffer("x_indices", x_indices, persistent=False)

    def prepare_state(self, features: Tensor) -> Tensor:
        raise NotImplementedError

    def statevector(self, features: Tensor) -> Tensor:
        state = self.prepare_state(features)
        for layer in self.angles:
            state = self._chain(self._rotate(state, layer))
        return state

    def forward(self, features: Tensor) -> Tensor:
        state = self.statevector(features)
        z_values = self._measure(state, self.readout_signs)
        partners = state[:, self.x_indices]
        # A tensor product of X operators XORs its wire mask into the basis index.
        x_values = (state.real[:, None] * partners.real + state.imag[:, None] * partners.imag).sum(dim=-1)
        return torch.cat((z_values, x_values.clamp(-1, 1)), dim=1)


class AmplitudeQuantumMixer(_FiveQubitMixer):
    """Initialize the five-qubit state with all 32 signed amplitudes."""

    def prepare_state(self, features: Tensor) -> Tensor:
        _check_cosplace32(features)
        amplitudes = l2_normalize(features)
        return torch.complex(amplitudes, torch.zeros_like(amplitudes))


class FiveQubitAngleMixer(_FiveQubitMixer):
    """Load 32 components in six full rounds and one two-wire round."""

    interleave_rz = math.pi / 4

    def prepare_state(self, features: Tensor) -> Tensor:
        _check_cosplace32(features)
        rounds = (math.pi * features).split(self.qubits, dim=1)
        state = self.initial.to(features.dtype).expand(len(features), -1)
        phase = features.new_tensor(self.interleave_rz)
        for angles in rounds[:-1]:
            state = self._encode(state, angles)
            for wire in range(self.qubits):
                state = self._rz(state, wire, phase)
            state = self._chain(state)
        return self._encode(state, rounds[-1])


class ClassicalMixer(nn.Module):
    """Bounded 4-by-4 mixer with 16 weights, matching the two-layer PQC count."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(QUBITS, QUBITS, bias=False)

    def forward(self, features: Tensor) -> Tensor:
        return self.linear(encode_angles(features) / math.pi).tanh()
