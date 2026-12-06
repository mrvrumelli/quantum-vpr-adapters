"""Compare a real signed block norm, a zero slot, and unadapted CosPlace-512."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev

import torch

from vpr_baseline.adapter_experiment import TRAINING, _write_csv, collect_split, load_run, summarize_scores
from vpr_baseline.adapters import AdapterConfig, MLPAdapter, feature_spec
from vpr_baseline.cache import load_split_cache
from vpr_baseline.data import load_manifests
from vpr_baseline.diagnostics import rank_changes
from vpr_baseline.model import CHECKPOINT_SHA256, DESCRIPTOR_DIM
from vpr_baseline.retrieval import RECALL_KS

SEEDS = (42, 123, 2026, 7, 31415)
CONFIGS = {arm: AdapterConfig("residual", transform=f"block_amplitude_{arm}") for arm in ("zero", "signed")}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_cache(dataset, cache_dir, split):
    manifest = load_manifests(dataset, splits=(split,))[split]
    cache = load_split_cache(cache_dir, split, manifest)
    if (cache.provenance["descriptor_dim"], cache.provenance.get("checkpoint_sha256")) != (DESCRIPTOR_DIM, CHECKPOINT_SHA256):
        raise ValueError(f"{split} requires the official native CosPlace-512 descriptors")
    return cache


def load_models(runs_dir, val):
    models, runs, checkpoints = {}, [], []
    for seed in SEEDS:
        orders = set()
        for arm, config in CONFIGS.items():
            folder = runs_dir / f"{arm}-s{seed}"
            model, epoch, history = load_run(folder, val, config, seed)
            orders.add(history["triplet_order_sha256"])
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                initial = MLPAdapter(config)
            if arm == "zero":
                reference_initial = initial.state_dict()
            else:
                for name, value in initial.state_dict().items():
                    torch.testing.assert_close(value, reference_initial[name], rtol=0, atol=0)

            traces = [entry["mixer_diagnostics"] for entry in history["history"]]
            layer_drift = (model.mixer.angles.detach() - initial.mixer.angles.detach()).flatten(1).norm(dim=1)
            slot_drift = (model.up.weight[:, -1].detach() - initial.up.weight[:, -1].detach()).norm().item()
            if arm == "zero" and slot_drift != 0:
                raise ValueError(f"weights connected to the zero slot changed: {folder}")
            checkpoint = folder / "best.pt"
            identity = {"model": arm, "seed": seed, "checkpoint": str(checkpoint.relative_to(runs_dir)),
                        "sha256": digest(checkpoint), "selected_epoch": epoch,
                        "triplet_order_sha256": history["triplet_order_sha256"]}
            checkpoints.append(identity)
            runs.append({**identity, "epochs_run": history["epochs_run"],
                         "classical_trainable": sum(p.numel() for p in model.up.parameters()),
                         "quantum_trainable": model.mixer.angles.numel(),
                         "epoch1_mean_pqc_gradient_norm": traces[0]["mixer_gradient_norm"],
                         "selected_pqc_angle_drift": layer_drift.norm().item(),
                         "min_selected_layer_angle_drift": layer_drift.min().item(), "selected_norm_slot_weight_drift": slot_drift,
                         "train_and_validation_seconds": sum(entry["epoch_seconds"] for entry in traces)})
            models[arm, seed] = (model, epoch)
        if len(orders) != 1:
            raise ValueError(f"the adapters received different sampled triplets for seed {seed}")
    return models, runs, checkpoints


def evaluate(output, dataset, cache, settings, models, name):
    scores, query_rows, ranks = collect_split(dataset, cache, settings, {("cosplace", None): (None, None), **models})
    for row in (*scores, *query_rows):
        row["split"] = name

    paired, queries = [], []
    for arm, control in (("signed", "zero"), ("zero", "cosplace"), ("signed", "cosplace")):
        seed_rows = []
        for seed in SEEDS:
            current, prior = ranks[arm, seed], ranks[control, None if control == "cosplace" else seed]
            reciprocal = current.double().reciprocal() - prior.double().reciprocal()
            identity = {"split": name, "model": arm, "control": control, "seed": seed}
            effects = {f"delta_recall_at_{k}_pp": 100 * (int((current <= k).sum()) - int((prior <= k).sum())) / len(current)
                       for k in RECALL_KS}
            effects["delta_mrr"] = reciprocal.mean().item()
            seed_rows.append({**identity, "queries": len(current), **effects, **rank_changes(prior, current)})
            for i, query in enumerate(cache.query.images):
                queries.append({**identity, "query_id": query.image_id, "rank": current[i].item(),
                                "control_rank": prior[i].item(), "rank_gain": (prior[i] - current[i]).item(),
                                "delta_reciprocal_rank": reciprocal[i].item()})
        paired.extend(seed_rows)
        summary = {"split": name, "model": arm, "control": control, "seed": "mean"}
        for metric in effects:
            values = [row[metric] for row in seed_rows]
            summary.update({metric: mean(values), f"{metric}_sample_sd": stdev(values)})
        for count in ("queries", "rank_improved", "rank_worsened", "rank_unchanged"):
            summary[count] = sum(row[count] for row in seed_rows)
        paired.append(summary)
    for kind, rows in (("scores", scores), ("summary", summarize_scores(scores, ("cosplace", *CONFIGS))),
                       ("ranks", query_rows), ("paired_summary", paired), ("paired_queries", queries)):
        _write_csv(output / f"{name}_{kind}.csv", rows)


def run(args):
    output = args.results_dir
    selection_path = output / "frozen_selection.json"
    if args.stage != "validation" and not selection_path.is_file():
        raise ValueError("freeze the Gardens Point validation selection before evaluation")
    if args.stage == "validation" and selection_path.exists():
        raise FileExistsError("write a new validation selection to a fresh results directory")
    val = read_cache(args.dataset_root, args.cache_dir, "val")
    settings = feature_spec(val)
    models, runs, checkpoints = load_models(args.runs_dir, val)
    selection = {"models": {arm: asdict(config) for arm, config in CONFIGS.items()},
                 "block_width": 32, "blocks": 16, "train_settings": asdict(TRAINING),
                 "seeds": list(SEEDS), "validation_cache_sha256": digest(args.cache_dir / "val.npz"),
                 "train_cache_sha256": digest(args.cache_dir / "train.npz"), "checkpoints": checkpoints}
    if args.stage == "validation":
        output.mkdir(parents=True, exist_ok=True)
        evaluate(output, args.dataset_root, val, settings, models, "val")
        _write_csv(output / "training_runs.csv", runs)
        with selection_path.open("x", encoding="utf-8") as stream:
            json.dump(selection, stream, indent=2)
            stream.write("\n")
        return

    if json.loads(selection_path.read_text(encoding="utf-8")) != selection:
        raise ValueError("the fixed validation selection changed before evaluation")
    if args.stage == "test":
        test = read_cache(args.dataset_root, args.cache_dir, "test")
        evaluate(output, args.dataset_root, test, settings, models, "test")
    else:
        corridor = read_cache(args.corridor_root, args.corridor_cache_dir, "val")
        if corridor.provenance.get("route_id") != "vprbench_corridor":
            raise ValueError("expected a prepared VPR-Bench Corridor cache")
        evaluate(output, args.corridor_root, corridor, settings, models, "corridor")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validation", "test", "corridor"), required=True)
    for name in ("dataset-root", "cache-dir", "runs-dir", "results-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--corridor-root", type=Path, default=Path("data/VPRBench-corridor"))
    parser.add_argument("--corridor-cache-dir", type=Path, default=Path("artifacts/vprbench-corridor"))
    torch.set_num_threads(1)
    run(parser.parse_args())
