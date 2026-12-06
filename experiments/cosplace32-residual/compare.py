"""Export the matched CosPlace-32 experiment and verify the selections before test."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev

import torch

from vpr_baseline.adapter_experiment import _write_csv
from vpr_baseline.adapters import AdapterConfig, MLPAdapter, feature_spec, load_adapter
from vpr_baseline.cache import load_split_cache
from vpr_baseline.data import load_manifests, load_positives, load_training_positives
from vpr_baseline.diagnostics import rank_changes
from vpr_baseline.model import CHECKPOINTS
from vpr_baseline.retrieval import RECALL_KS, first_positive_ranks, rank_cosine
from vpr_baseline.training import TrainConfig

SEEDS = (42, 123, 2026)
MODELS = {"classical": AdapterConfig("residual", 32, 32, descriptor_dim=32),
          "quantum": AdapterConfig("residual", 32, 32, descriptor_dim=32, transform="quantum32")}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_split(dataset, cache_dir, split):
    manifests = load_manifests(dataset, splits=(split,))[split]
    cache = load_split_cache(cache_dir, split, manifests)
    if (cache.provenance["descriptor_dim"], cache.provenance.get("checkpoint_sha256")) != (32, CHECKPOINTS[32][1]):
        raise ValueError(f"{split} must use the official native CosPlace-32 cache")
    return cache


def load_run(folder, cache, expected, seed):
    history = json.loads((folder / "history.json").read_text(encoding="utf-8"))
    model, epoch = load_adapter(folder / "best.pt", cache)
    if model.config != expected or history["training"] != asdict(TrainConfig(epochs=50, patience=50, seed=seed)):
        raise ValueError(f"unexpected model or training configuration: {folder}")
    score = max(history["history"], key=lambda row: tuple(row["val_recall"][f"Recall@{k}"] for k in RECALL_KS))
    if epoch != score["epoch"] or epoch != history["best_epoch"] or history["epochs_run"] != 50:
        raise ValueError(f"checkpoint does not match the fixed budget and validation selection: {folder}")
    return model, epoch, history


def fixed_models(runs, cache):
    entries, diagnostics, models = [], [], {}
    triplets, initial_heads = {}, {}
    for arm, expected in MODELS.items():
        for seed in SEEDS:
            folder = runs / f"{arm}-s{seed}"
            checkpoint = folder / "best.pt"
            model, epoch, history = load_run(folder, cache, expected, seed)
            order_hash = history["triplet_order_sha256"]
            if triplets.setdefault(seed, order_hash) != order_hash:
                raise ValueError(f"triplet order differed between models at seed {seed}")
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                initial = MLPAdapter(expected)
            if arm == "classical":
                initial_heads[seed] = initial.up.state_dict()
            else:
                for name, value in initial.up.state_dict().items():
                    torch.testing.assert_close(value, initial_heads[seed][name], rtol=0, atol=0)
            models[arm, seed] = (model, epoch)
            quantum = sum(p.numel() for p in model.mixer.parameters() if p.requires_grad) if model.mixer is not None else 0
            parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            entry = {"model": arm, "seed": seed, "checkpoint": str(checkpoint.relative_to(runs)),
                     "sha256": digest(checkpoint), "selected_epoch": epoch, "triplet_order_sha256": order_hash}
            entries.append(entry)
            row = {**entry, "classical_trainable": parameters - quantum, "quantum_trainable": quantum,
                   "epochs_run": history["epochs_run"]}
            if model.mixer is not None:
                traces = [item["mixer_diagnostics"] for item in history["history"]]
                drift = (model.mixer.angles.detach() - initial.mixer.angles.detach()).norm().item()
                first, last = traces[0], traces[-1]
                if first["mixer_gradient_norm"] <= 0 or drift <= 0 or last["mixer_parameter_drift"] <= 0:
                    raise ValueError(f"circuit gradients or trained angle updates are absent: {folder}")
                row.update({"epoch_1_mean_quantum_gradient_norm": first["mixer_gradient_norm"],
                            "selected_quantum_angle_drift": drift, "epoch_50_quantum_angle_drift": last["mixer_parameter_drift"],
                            "train_and_validation_seconds": sum(t["epoch_seconds"] for t in traces)})
            diagnostics.append(row)
    return entries, diagnostics, models


@torch.inference_mode()
def collect_split(dataset, cache, feature_settings, runs):
    split = cache.split
    if feature_spec(cache) != feature_settings:
        raise ValueError(f"{split} cache preprocessing or weights differ from validation")
    query, gallery = cache.query.descriptors, cache.gallery.descriptors
    if split == "train":
        positives = load_training_positives(dataset, cache.gallery.images, cache.query.images)
    else:
        positives = load_positives(dataset, split, cache.gallery.images, cache.query.images)
    ranks_by_run, rows, query_rows = {}, [], []
    for (arm, seed), (model, epoch) in runs.items():
        q, g = (query, gallery) if model is None else (model(query), model(gallery))
        ranking = rank_cosine(q, g, len(g))
        ranks = first_positive_ranks(ranking, positives)
        ranks_by_run[arm, seed] = ranks
        identity = {"split": split, "model": arm, "seed": seed, "selected_epoch": epoch}
        record = {**identity, "queries": len(q), "gallery": len(g), "MRR": ranks.double().reciprocal().mean().item()}
        for k in RECALL_KS:
            hits = int((ranks <= k).sum())
            record.update({f"hits_at_{k}": hits, f"recall_at_{k}_percent": 100 * hits / len(q)})
        rows.append(record)
        for qi, rank in enumerate(ranks.tolist()):
            first = cache.gallery.images[ranking[qi, rank - 1].item()]
            query_rows.append({**identity, "query_id": cache.query.images[qi].image_id,
                               "first_correct_gallery_id": first.image_id, "first_correct_rank": rank})

    return rows, query_rows, ranks_by_run


def summarize_scores(rows, arms):
    summaries = []
    for arm in arms:
        scores = [row for row in rows if row["model"] == arm]
        summary = {"split": scores[0]["split"], "model": arm, "runs": len(scores), "queries_per_run": scores[0]["queries"]}
        for key in ("MRR", *(f"recall_at_{k}_percent" for k in RECALL_KS), *(f"hits_at_{k}" for k in RECALL_KS)):
            values = [row[key] for row in scores]
            summary.update({f"{key}_mean": mean(values), f"{key}_sample_sd": stdev(values) if len(values) > 1 else None})
        summaries.append(summary)
    return summaries


def export_split(dataset, cache, feature_settings, models, output):
    split = cache.split
    rows, query_rows, ranks_by_run = collect_split(dataset, cache, feature_settings,
                                                   {("cosplace", None): (None, None), **models})
    summaries = summarize_scores(rows, ("cosplace", *MODELS))

    differences = []
    for arm, control in (("classical", "cosplace"), ("quantum", "cosplace"), ("quantum", "classical")):
        paired = []
        for seed in SEEDS:
            ranks = ranks_by_run[arm, seed]
            reference = ranks_by_run[control, None if control == "cosplace" else seed]
            metrics = {f"delta_recall_at_{k}_pp": 100 * (int((ranks <= k).sum()) - int((reference <= k).sum())) / len(ranks)
                       for k in RECALL_KS}
            metrics["delta_MRR"] = (ranks.double().reciprocal() - reference.double().reciprocal()).mean().item()
            paired.append({"split": split, "model": arm, "control": control, "seed": seed,
                           **metrics, **rank_changes(reference, ranks)})
        differences.extend(paired)
        summary = {"split": split, "model": arm, "control": control, "seed": "mean"}
        for key in (*metrics, "rank_improved", "rank_worsened", "rank_unchanged"):
            values = [row[key] for row in paired]
            summary.update({key: mean(values), f"{key}_sample_sd": stdev(values)})
        differences.append(summary)

    for name, contents in (("scores", rows), ("summary", summaries), ("differences", differences), ("ranks", query_rows)):
        _write_csv(output / f"{split}_{name}.csv", contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validation", "test"), required=True)
    for name in ("dataset-root", "cache-dir", "runs-dir", "results-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    selection = args.results_dir / "frozen_checkpoints.json"
    if args.stage == "test" and not selection.is_file():
        parser.error("run the validation stage and freeze the checkpoints before evaluating test")
    if args.stage == "validation" and selection.exists():
        parser.error("use a new results directory to create a fresh checkpoint selection")
    val = read_split(args.dataset_root, args.cache_dir, "val")
    feature_settings = feature_spec(val)
    entries, diagnostics, models = fixed_models(args.runs_dir, val)
    frozen = {"models": {arm: asdict(config) for arm, config in MODELS.items()}, "seeds": list(SEEDS),
              "feature_spec": feature_settings, "validation_cache_sha256": digest(args.cache_dir / "val.npz"),
              "checkpoints": entries}
    if args.stage == "validation":
        args.results_dir.mkdir(parents=True, exist_ok=True)
        export_split(args.dataset_root, val, feature_settings, models, args.results_dir)
        train = read_split(args.dataset_root, args.cache_dir, "train")
        export_split(args.dataset_root, train, feature_settings, models, args.results_dir)
        _write_csv(args.results_dir / "training_runs.csv", diagnostics)
        with selection.open("x", encoding="utf-8") as stream:
            json.dump(frozen, stream, indent=2)
            stream.write("\n")
    else:
        if json.loads(selection.read_text(encoding="utf-8")) != frozen:
            raise ValueError("the selected checkpoints or validation cache changed after they were frozen")
        test = read_split(args.dataset_root, args.cache_dir, "test")
        export_split(args.dataset_root, test, feature_settings, models, args.results_dir)


if __name__ == "__main__":
    main()
