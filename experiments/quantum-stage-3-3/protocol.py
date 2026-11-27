"""Fixed Stage 3.3 checkpoint and data protocol shared by the experiment scripts."""

import re
from dataclasses import replace
from pathlib import Path

from vpr_baseline.adapter_experiment import TRAINING
from vpr_baseline.adapters import AdapterConfig
from vpr_baseline.cache import SplitCache, load_split_cache
from vpr_baseline.data import ImageRecord, load_manifests, load_positives, load_training_positives
from vpr_baseline.quantum import QuantumMixer

SEEDS = (42, 123, 2026, 7, 31415)
SPLITS = ("train", "val")
CORRIDOR_REVISION = "77ad30f3684476717188c67d7f3f66be19f832af"
CORRIDOR_LABEL_SHA256 = "0b45a4e8aa884462e43f4fa6f61439ab4a71ec79933ec63c10bf6a4ccc70cd75"
PQC = AdapterConfig("residual", 64, alpha=0.5, up_bias=False, activation="leaky_relu", transform="quantum")
MODELS = {
    "cosplace": None,
    "residual_mlp": AdapterConfig("residual", 64),
    "pqc_trainable": PQC,
    "pqc_frozen": replace(PQC, train_quantum=False),
    "pqc_separable": replace(PQC, entangle=False),
    "classical_matched": replace(PQC, transform="surrogate"),
    "classical_identity": replace(PQC, transform="identity"),
}
STAGE32_ARMS = {"pqc_trainable": "pqc_050", "pqc_frozen": "pqc_frozen_050", "pqc_separable": "pqc_separable_050",
                "classical_matched": "classical_matched_050", "classical_identity": "classical_identity_050"}


def frame(record: ImageRecord) -> int:
    match = re.fullmatch(r"(?:Image)?(\d+)", Path(record.path).stem, re.IGNORECASE)
    if match is None:
        raise ValueError(f"query has no numeric frame index: {record.path}")
    return int(match[1])


def read_gardens(dataset: Path, cache_dir: Path) -> tuple[dict[str, SplitCache], dict[str, list[set[int]]]]:
    manifests = load_manifests(dataset, splits=SPLITS)
    caches = {split: load_split_cache(cache_dir, split, manifests[split]) for split in SPLITS}
    train, val = (caches[split] for split in SPLITS)
    labels = {"train": load_training_positives(dataset, train.gallery.images, train.query.images),
              "val": load_positives(dataset, "val", val.gallery.images, val.query.images)}
    return caches, labels


def parameter_counts(model) -> dict[str, int]:
    angles = model.mixer.angles if model is not None and isinstance(model.mixer, QuantumMixer) else None
    active = angles.numel() if angles is not None and angles.requires_grad else 0
    total = sum(p.numel() for p in model.parameters() if p.requires_grad) if model is not None else 0
    return {"classical_trainable": total - active, "quantum_trainable": active,
            "quantum_frozen": angles.numel() - active if angles is not None else 0}
