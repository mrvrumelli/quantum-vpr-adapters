"""Prepare the pinned VPR-Bench Corridor evaluation manifests and CosPlace cache."""

import argparse
import hashlib
from pathlib import Path

import torch
import torchvision
from PIL import __version__ as pillow_version

from protocol import CORRIDOR_LABEL_SHA256, CORRIDOR_REVISION
from vpr_baseline.cache import DescriptorSet, SplitCache, load_cache, save_cache
from vpr_baseline.data import IMAGE_COLUMNS, POSITIVE_COLUMNS, load_manifests
from vpr_baseline.extract import DEFAULT_IMAGE_SIZE, IMAGE_MEAN, IMAGE_STD, extract_descriptors
from vpr_baseline.gardens import _csv_text
from vpr_baseline.model import CHECKPOINTS, DESCRIPTOR_DIM, load_cosplace

FRAME_COUNT = 111


def write_manifest(path: Path, columns: tuple[str, ...], rows) -> None:
    expected = _csv_text(columns, rows)
    if path.exists():
        if path.read_text(encoding="utf-8") != expected:
            raise ValueError(f"existing manifest differs from the pinned Corridor protocol: {path}")
    else:
        with path.open("x", encoding="utf-8", newline="") as stream:
            stream.write(expected)


def prepare(dataset: Path, cache_dir: Path, checkpoint: Path, descriptor_dim: int = DESCRIPTOR_DIM) -> None:
    # The pinned object-array payload was inspected with pickletools. All 111 lists
    # are exactly the clipped ±2 frame rule. No pickle code is executed here.
    with (dataset / "ground_truth_new.npy").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CORRIDOR_LABEL_SHA256:
            raise ValueError("Corridor ground truth differs from the pinned VPR-Bench release")
    frames = range(FRAME_COUNT)
    records = {role: [(f"corridor-{role}-{i:03}", f"{folder}/{i:07}.jpg") for i in frames]
               for role, folder in (("query", "query"), ("gallery", "ref"))}
    for group in records.values():
        for _, path in group:
            if not (dataset / path).is_file():
                raise FileNotFoundError(dataset / path)
    cache_file = cache_dir / "val.npz"
    if cache_file.exists() and load_cache(cache_file).provenance["descriptor_dim"] != descriptor_dim:
        raise ValueError(f"{cache_file} holds another descriptor dimension. Use a separate --cache-dir.")
    model = load_cosplace(checkpoint, descriptor_dim)
    split = dataset / "val"
    split.mkdir(exist_ok=True)
    for role, rows in records.items():
        write_manifest(split / f"{role}.csv", IMAGE_COLUMNS, rows)
    positives = ((records["query"][i][0], records["gallery"][j][0]) for i in frames
                 for j in range(max(0, i - 2), min(FRAME_COUNT, i + 3)))
    write_manifest(split / "positives.csv", POSITIVE_COLUMNS, positives)
    manifest = load_manifests(dataset, splits=("val",))["val"]
    groups = {role: DescriptorSet(images, extract_descriptors(model, dataset, images, descriptor_dim))
              for role, images in manifest.items()}
    url, digest = CHECKPOINTS[descriptor_dim]
    provenance = {"model": "CosPlace ResNet18", "checkpoint_url": url,
                  "checkpoint_sha256": digest, "descriptor_dim": descriptor_dim,
                  "image_size_hw": DEFAULT_IMAGE_SIZE, "resize": "bilinear_antialias", "rgb_mean": IMAGE_MEAN,
                  "rgb_std": IMAGE_STD, "l2_normalized": True, "device": "cpu", "batch_size": 8,
                  "torch": str(torch.__version__), "torchvision": torchvision.__version__, "pillow": pillow_version,
                  "route_id": "vprbench_corridor", "label_sha256": CORRIDOR_LABEL_SHA256,
                  "source_revision": CORRIDOR_REVISION}
    save_cache(cache_file, SplitCache("val", provenance, **groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "cache-dir", "checkpoint"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--descriptor-dim", type=int, choices=CHECKPOINTS, default=DESCRIPTOR_DIM)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(args.dataset_root, args.cache_dir, args.checkpoint, args.descriptor_dim)
