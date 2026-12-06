"""Compare native CosPlace-32 angle and amplitude adapters on matched checkpoints."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev

import torch

from compare import MODELS, SEEDS, collect_split, digest, load_run, read_split, summarize_scores
from compare_amplitude import profile_mixer
from vpr_baseline.adapter_experiment import _write_csv
from vpr_baseline.adapters import AdapterConfig, MLPAdapter, feature_spec
from vpr_baseline.diagnostics import rank_changes
from vpr_baseline.retrieval import RECALL_KS

CONFIGS = {"quantum": MODELS["quantum"],
           "amplitude": AdapterConfig("residual", 32, 32, descriptor_dim=32, transform="amplitude32"),
           "angle5": AdapterConfig("residual", 32, 32, descriptor_dim=32, transform="angle32")}


def load_models(args, cache):
    angle_archive_path = args.angle_archive / "frozen_checkpoints.json"
    amplitude_archive_path = args.archive / "frozen_amplitude.json"
    old_angle, amplitude = (json.loads(path.read_text(encoding="utf-8"))
                            for path in (angle_archive_path, amplitude_archive_path))
    val_hash = digest(args.cache_dir / "val.npz")
    if (old_angle["validation_cache_sha256"] != val_hash or amplitude["validation_cache_sha256"] != val_hash
            or asdict(CONFIGS["quantum"]) != old_angle["models"]["quantum"]
            or amplitude["archived_selection_sha256"] != digest(angle_archive_path)
            or amplitude["selected_depth"] != CONFIGS["amplitude"].circuit_depth):
        raise ValueError("archived validation cache, configuration or selection differs from the matched protocol")
    archived = {
        "quantum": {row["seed"]: row for row in old_angle["checkpoints"] if row["model"] == "quantum"},
        "amplitude": {row["seed"]: row for row in amplitude["candidates"] if row["depth"] == amplitude["selected_depth"]},
    }
    roots = {"quantum": args.archived_angle_runs, "amplitude": args.amplitude_runs, "angle5": args.angle_runs}
    models, initial_states, triplet_orders = {}, {}, {}
    runs, checkpoints = [], []
    for arm, config in CONFIGS.items():
        for seed in SEEDS:
            folder = roots[arm] / (f"amplitude-d2-s{seed}" if arm == "amplitude" else f"{arm}-s{seed}")
            path = folder / "best.pt"
            model, epoch, history = load_run(folder, cache, config, seed)
            triplets = history["triplet_order_sha256"]
            checksum = digest(path)
            identity = {"model": arm, "seed": seed, "checkpoint": str(path.relative_to(roots[arm])),
                        "sha256": checksum, "selected_epoch": epoch, "triplet_order_sha256": triplets}
            checkpoints.append(identity)
            if arm in archived:
                for key in ("checkpoint", "sha256", "selected_epoch", "triplet_order_sha256"):
                    if identity[key] != archived[arm][seed][key]:
                        raise ValueError(f"archived {key} mismatch: {path}")
            if triplet_orders.setdefault(seed, triplets) != triplets:
                raise ValueError(f"training triplet order mismatch: {path}")

            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                initial = MLPAdapter(config)
            if arm != "quantum":
                head = initial_states["quantum", seed].up.state_dict()
                for key, value in initial.up.state_dict().items():
                    torch.testing.assert_close(value, head[key], atol=0, rtol=0)
            if arm == "angle5":
                torch.testing.assert_close(initial.mixer.angles, initial_states["amplitude", seed].mixer.angles,
                                           atol=0, rtol=0)
            initial_states[arm, seed] = initial
            angles = model.mixer.angles
            traces = [entry["mixer_diagnostics"] for entry in history["history"]]
            drift = (angles.detach() - initial.mixer.angles.detach()).flatten(1).norm(dim=1)
            if traces[0]["mixer_gradient_norm"] <= 0 or not (drift > 0).all():
                raise ValueError(f"missing circuit gradients or updates: {path}")
            runs.append({**identity, "epochs_run": history["epochs_run"],
                         "epoch_1_mean_quantum_gradient_norm": traces[0]["mixer_gradient_norm"],
                         "selected_mixer_angle_drift": drift.norm().item(),
                         "min_selected_layer_angle_drift": drift.min().item(),
                         "train_and_validation_seconds": sum(entry["epoch_seconds"] for entry in traces)})
            models[arm, seed] = model, epoch
    selection = {"models": {arm: asdict(config) for arm, config in CONFIGS.items()},
                 "angle_interleave_rz_radians": models["angle5", SEEDS[0]][0].mixer.interleave_rz,
                 "validation_cache_sha256": val_hash, "amplitude_archive_sha256": digest(amplitude_archive_path),
                 "angle_archive_sha256": digest(angle_archive_path),
                 "checkpoints": checkpoints}
    return models, runs, selection


def verify_archived_split(archive, split, kind, measured):
    with (archive / f"{split}_{kind}.csv").open(newline="", encoding="utf-8") as stream:
        previous = [row for row in csv.DictReader(stream) if row["model"] in ("quantum", "amplitude")]
    actual = [{key: str(value) for key, value in row.items()} for row in measured if row["model"] in ("quantum", "amplitude")]
    if actual != previous:
        raise ValueError(f"archived {split} {kind} differ from the verified checkpoints")


def evaluate(output, archive, dataset, cache, feature_settings, models, name):
    scores, query_rows, ranks = collect_split(dataset, cache, feature_settings, models)
    if name != "corridor":
        verify_archived_split(archive, name, "scores", scores)
        verify_archived_split(archive, name, "ranks", query_rows)
    for row in (*scores, *query_rows):
        row["split"] = name

    paired, queries = [], []
    for model, control in (("angle5", "quantum"), ("angle5", "amplitude"), ("amplitude", "quantum")):
        seed_rows = []
        for seed in SEEDS:
            current, prior = ranks[model, seed], ranks[control, seed]
            reciprocal = current.double().reciprocal() - prior.double().reciprocal()
            identity = {"split": name, "model": model, "control": control, "seed": seed}
            effects = {f"delta_recall_at_{k}_pp": 100 * (int((current <= k).sum()) - int((prior <= k).sum())) / len(current)
                       for k in RECALL_KS}
            effects["delta_mrr"] = reciprocal.mean().item()
            seed_rows.append({**identity, "queries": len(current), **effects, **rank_changes(prior, current)})
            for i, query in enumerate(cache.query.images):
                queries.append({**identity, "query_id": query.image_id, "rank": current[i].item(),
                                "control_rank": prior[i].item(), "rank_gain": (prior[i] - current[i]).item(),
                                "delta_reciprocal_rank": reciprocal[i].item()})
        paired.extend(seed_rows)
        summary = {"split": name, "model": model, "control": control, "seed": "mean"}
        for metric in effects:
            values = [row[metric] for row in seed_rows]
            summary.update({metric: mean(values), f"{metric}_sample_sd": stdev(values)})
        for count in ("queries", "rank_improved", "rank_worsened", "rank_unchanged"):
            summary[count] = sum(row[count] for row in seed_rows)
        paired.append(summary)
    for kind, rows in (("scores", scores), ("summary", summarize_scores(scores, CONFIGS)), ("ranks", query_rows),
                       ("paired_summary", paired), ("paired_queries", queries)):
        _write_csv(output / f"{name}_{kind}.csv", rows)


def circuit_resources(models):
    rows = []
    for arm in CONFIGS:
        model = models[arm, SEEDS[0]][0]
        wires = model.mixer.qubits
        trainable_layers = len(model.mixer.angles)
        if arm == "quantum":
            encoding_rounds = model.mixer.rounds
        elif arm == "angle5":
            encoding_rounds = (model.config.descriptor_dim + wires - 1) // wires
        else:
            encoding_rounds = 0
        fixed_layers = encoding_rounds - 1 if arm == "angle5" else 0
        cnots = (fixed_layers + trainable_layers) * (wires - 1)
        quantum = sum(p.numel() for p in model.mixer.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
        rows.append({"model": arm, "qubits": wires, "encoding_rounds": encoding_rounds,
                     "data_ry": 32 if encoding_rounds else 0, "fixed_rz": fixed_layers * wires,
                     "trainable_layers": trainable_layers, "classical_trainable": total - quantum,
                     "quantum_trainable": quantum, "two_qubit_cnots": cnots,
                     "block_scheduled_pre_readout_depth": encoding_rounds + fixed_layers + 2 * trainable_layers + cnots})
    return rows


def run(args):
    output = args.results_dir
    selection_path = output / "frozen_encoding_comparison.json"
    if args.stage != "validation" and not selection_path.is_file():
        raise ValueError("freeze the matched checkpoints on Gardens Point validation first")
    if args.stage == "validation" and selection_path.exists():
        raise FileExistsError("write a new validation selection to a fresh results directory")
    val = read_split(args.dataset_root, args.cache_dir, "val")
    settings = feature_spec(val)
    models, runs, selection = load_models(args, val)
    if args.stage == "validation":
        output.mkdir(parents=True, exist_ok=True)
        train = read_split(args.dataset_root, args.cache_dir, "train")
        for cache in (train, val):
            evaluate(output, args.archive, args.dataset_root, cache, settings, models, cache.split)
        _write_csv(output / "training_runs.csv", runs)
        _write_csv(output / "circuit_resources.csv", circuit_resources(models))
        _write_csv(output / "simulator_runtime.csv", [
            {"model": row["model"], "seed": row["seed"], "train_and_validation_seconds": row["train_and_validation_seconds"],
             "descriptors_per_batch": len(val.query.images),
             **profile_mixer(models[row["model"], row["seed"]][0], val.query.descriptors)} for row in runs])
        with selection_path.open("x", encoding="utf-8") as stream:
            json.dump(selection, stream, indent=2)
            stream.write("\n")
        return

    if json.loads(selection_path.read_text(encoding="utf-8")) != selection:
        raise ValueError("fixed validation selection changed before evaluation")
    if args.stage == "test":
        test = read_split(args.dataset_root, args.cache_dir, "test")
        evaluate(output, args.archive, args.dataset_root, test, settings, models, "test")
    else:
        corridor = read_split(args.corridor_root, args.corridor_cache_dir, "val")
        if corridor.provenance.get("route_id") != "vprbench_corridor":
            raise ValueError("expected a prepared VPR-Bench Corridor cache")
        evaluate(output, args.archive, args.corridor_root, corridor, settings, models, "corridor")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validation", "test", "corridor"), required=True)
    for name in ("dataset-root", "cache-dir", "archived-angle-runs", "amplitude-runs", "angle-runs", "results-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path(__file__).with_name("amplitude-results"))
    parser.add_argument("--angle-archive", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--corridor-root", type=Path, default=Path("data/VPRBench-corridor"))
    parser.add_argument("--corridor-cache-dir", type=Path, default=Path("artifacts/vprbench-corridor-cosplace32"))
    torch.set_num_threads(1)
    run(parser.parse_args())
