"""Run the fixed 50-epoch comparisons in isolated CPU profiling processes."""

import argparse
import json
import platform
import resource
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np
import torch

from protocol import MODELS, SEEDS, TRAINING, parameter_counts, read_gardens
from vpr_baseline.adapters import load_adapter
from vpr_baseline.retrieval import rank_cosine
from vpr_baseline.training import train_adapter

WARMUPS = 20
REPEATS = 101


def peak_rss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def latency(operation, prefix: str) -> dict[str, float]:
    for _ in range(WARMUPS):
        operation()
    samples = []
    for _ in range(REPEATS):
        start = perf_counter_ns()
        operation()
        samples.append((perf_counter_ns() - start) / 1000)
    return {f"{prefix}_median_us": float(np.median(samples)), f"{prefix}_p95_us": float(np.quantile(samples, 0.95))}


@torch.inference_mode()
def profile_inference(model, val) -> dict[str, float]:
    query, gallery = val.query.descriptors, val.gallery.descriptors
    metrics = {}
    if model is not None:
        one, batch = query[:1], query
        metrics.update(latency(lambda: model(one), "adapter_single"))
        metrics.update(latency(lambda: model(batch), "adapter_batch"))
        if model.mixer is not None:
            projected = model.mlp(model.down(batch))
            metrics.update(latency(lambda: model.mixer(projected), "mixer_batch"))
        retrieve = lambda: rank_cosine(model(query), model(gallery), len(gallery))
    else:
        retrieve = lambda: rank_cosine(query, gallery, len(gallery))
    metrics.update(latency(retrieve, "full_retrieval"))
    return metrics


def profile_arm(dataset: Path, cache_dir: Path, output: Path, arm: str) -> None:
    torch.set_num_threads(1)
    caches, labels = read_gardens(dataset, cache_dir)
    train, val = caches["train"], caches["val"]
    output.mkdir()
    records = []
    config = MODELS[arm]
    after_caches = peak_rss_mib()
    for seed in SEEDS if config is not None else (None,):
        model = None
        training = {"epochs_run": 0}
        if config is not None:
            folder = output / f"s{seed}"
            start = perf_counter()
            history = train_adapter(config, replace(TRAINING, seed=seed), train, labels["train"], val, labels["val"],
                                    folder, monitor_mixer=False)
            elapsed = perf_counter() - start
            if history["epochs_run"] != TRAINING.epochs:
                raise ValueError(f"{arm} seed {seed} did not complete the fixed budget")
            training = {"epochs_run": history["epochs_run"], "training_seconds": elapsed}
            model, epoch = load_adapter(folder / "best.pt", val)
            training["selected_epoch"] = epoch
        records.append({"arm": arm, "seed": seed, **parameter_counts(model), **training, **profile_inference(model, val)})
        print(f"Profile complete for {arm}, seed {seed}", flush=True)
    values = {"peak_process_rss_mib": peak_rss_mib(), "rss_high_water_after_cache_load_mib": after_caches,
              "torch": str(torch.__version__), "threads": torch.get_num_threads(), "system": platform.platform(),
              "warmups": WARMUPS, "repeats": REPEATS, "records": records}
    (output / "profile.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "cache-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        profile_arm(args.dataset_root, args.cache_dir, args.output_dir, args.worker)
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for arm in MODELS:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--dataset-root", str(args.dataset_root),
                        "--cache-dir", str(args.cache_dir), "--output-dir", str(args.output_dir / arm),
                        "--worker", arm], check=True)


if __name__ == "__main__":
    main()
