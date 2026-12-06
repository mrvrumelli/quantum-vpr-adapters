"""Local inference architecture based on gmberton/CosPlace (see LICENSES/CosPlace.txt)."""

import hashlib
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.functional import avg_pool2d, normalize
from torchvision.models import resnet18

DESCRIPTOR_DIM = 512
CHECKPOINT_NAME = "resnet18_512_cosplace.pth"
CHECKPOINT_URL = f"https://github.com/gmberton/CosPlace/releases/download/v1.0/{CHECKPOINT_NAME}"
CHECKPOINT_SHA256 = "db09310a175e325fe25e7a460b41886ab9357b19c41d370a9ed3ed81bc9abf9f"
CHECKPOINTS = {
    DESCRIPTOR_DIM: (CHECKPOINT_URL, CHECKPOINT_SHA256),
    32: (
        "https://github.com/gmberton/CosPlace/releases/download/v1.0/resnet18_32_cosplace.pth",
        "35222876f311283ae4c9ef3a1d32e5ba748524dd4549db692bf90d4ffea3ce4e",
    ),
}


class _ChannelNormalize(nn.Module):
    def forward(self, features: Tensor) -> Tensor:
        return normalize(features, dim=1)


class _GeM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.full((1,), 3.0))

    def forward(self, features: Tensor) -> Tensor:
        powered = features.clamp_min(1e-6).pow(self.p)
        return avg_pool2d(powered, features.shape[-2:]).pow(self.p.reciprocal())


class _CosPlace(nn.Module):
    def __init__(self, descriptor_dim: int) -> None:
        super().__init__()
        resnet = resnet18(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.aggregation = nn.Sequential(
            _ChannelNormalize(),
            _GeM(),
            nn.Flatten(1),
            nn.Linear(resnet.fc.in_features, descriptor_dim),
            _ChannelNormalize(),
        )

    def forward(self, images: Tensor) -> Tensor:
        return self.aggregation(self.backbone(images))


def load_cosplace(checkpoint: Path, descriptor_dim: int = DESCRIPTOR_DIM) -> nn.Module:
    """Verify the exact official asset and load every model parameter on CPU."""
    if descriptor_dim not in CHECKPOINTS:
        raise ValueError(f"unsupported CosPlace descriptor dimension: {descriptor_dim}")
    url, expected_digest = CHECKPOINTS[descriptor_dim]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"CosPlace checkpoint missing at {checkpoint}. Download {url}")
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_digest:
            raise ValueError(f"Unexpected SHA-256 for {checkpoint}: {digest}. Download {url}")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)

    model = _CosPlace(descriptor_dim)
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval()
