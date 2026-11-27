"""Analysis of four-dimensional readouts and residual descriptor geometry."""

import torch
from torch import Tensor, nn
from torch.func import jacrev, vmap

from .residual_study import distribution
from .retrieval import l2_normalize


def _center(matrix: Tensor) -> Tensor:
    shifted = matrix.double() - matrix[:1].double()
    return shifted - shifted.mean(dim=0)


def linear_cka(first: Tensor, second: Tensor) -> float | None:
    """Centered linear alignment on matched samples, allowing different feature widths."""
    if first.ndim != 2 or second.ndim != 2 or len(first) != len(second) or len(first) < 2:
        raise ValueError("CKA requires two feature matrices on the same set of at least two samples")
    x, y = _center(first), _center(second)
    xx, yy = x @ x.T, y @ y.T
    norm = xx.norm() * yy.norm()
    return ((xx * yy).sum() / norm).clamp(0, 1).item() if norm > 0 else None


def input_jacobians(mixer: nn.Module, projected: Tensor) -> Tensor:
    """One output-by-input Jacobian per sample, with no projection or skip derivative."""
    def one_image(row: Tensor) -> Tensor:
        return mixer(row.unsqueeze(0)).squeeze(0)

    return vmap(jacrev(one_image))(projected).detach()


@torch.inference_mode()
def perturbation_gain(mixer: nn.Module, projected: Tensor, step: float) -> Tensor:
    """RMS output-norm gain over equal positive and negative coordinate perturbations."""
    if step <= 0:
        raise ValueError("step must be positive")
    width = projected.shape[1]
    axes = torch.eye(width, dtype=projected.dtype, device=projected.device)
    offsets = step * torch.cat((axes, -axes))
    perturbed = mixer((projected[:, None] + offsets).reshape(-1, width)).reshape(len(projected), 2 * width, -1)
    changes = perturbed - mixer(projected)[:, None]
    return changes.square().sum(dim=2).mean(dim=1).sqrt() / step


@torch.inference_mode()
def residual_geometry(original: Tensor, adapted: Tensor, correction: Tensor) -> dict[str, float | int | None]:
    """Summarize how a scaled correction changes the direction and pair geometry of unit descriptors."""
    source, output = (l2_normalize(matrix.double()) for matrix in (original, adapted))
    correction = correction.double()
    norms = correction.norm(dim=1)
    parallel = (correction * source).sum(dim=1)
    perpendicular = (correction - parallel[:, None] * source).norm(dim=1)
    rows, columns = torch.triu_indices(len(source), len(source), offset=1, device=source.device)
    prior, posterior = ((matrix @ matrix.T)[rows, columns] for matrix in (source, output))
    x, y = prior - prior.mean(), posterior - posterior.mean()
    denominator = x.norm() * y.norm()
    valid = norms > 0
    metrics = {
        **distribution((output - source).norm(dim=1), "displacement"),
        **distribution(parallel, "parallel_correction"),
        **distribution(perpendicular, "orthogonal_correction"),
        "descriptor_cka": linear_cka(source, output),
        "pairwise_similarity_pearson": ((x * y).sum() / denominator).clamp(-1, 1).item() if denominator > 0 else None,
        "pairwise_similarity_rmse": (posterior - prior).square().mean().sqrt().item(),
        "zero_corrections": int((~valid).sum().item()),
    }
    if valid.any():
        directions = correction[valid] / norms[valid, None]
        metrics.update({**distribution(parallel[valid] / norms[valid], "correction_cosine_to_original"),
                        "correction_direction_coherence": directions.mean(dim=0).norm().item()})
    return metrics
