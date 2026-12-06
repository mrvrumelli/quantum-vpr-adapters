"""Select a five-qubit amplitude circuit on validation and compare it with archived arms."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

import torch

from compare import MODELS, SEEDS, collect_split, digest, fixed_models, load_run, read_split, summarize_scores
from vpr_baseline.adapter_experiment import _write_csv
from vpr_baseline.adapters import AdapterConfig, MLPAdapter, feature_spec
from vpr_baseline.diagnostics import rank_changes
from vpr_baseline.retrieval import RECALL_KS

DEPTHS = (2, 4)


def verify_archived_csv(path, rows):
    with path.open(newline="", encoding="utf-8") as stream:
        archived = list(csv.DictReader(stream))
    expected = [{key: "" if value is None else str(value) for key, value in row.items()} for row in rows]
    if archived != expected:
        raise ValueError(f"archived export does not match the cached split and checkpoints: {path}")


def load_amplitude_candidates(root, cache, legacy):
    models, diagnostics, manifests = {}, [], []
    reference_runs = {(r["model"], r["seed"]): r for r in legacy}
    for depth in DEPTHS:
        config = AdapterConfig("residual", 32, 32, descriptor_dim=32, transform="amplitude32", circuit_depth=depth)
        models[depth] = {}
        for seed in SEEDS:
            folder = root / f"amplitude-d{depth}-s{seed}"
            model, epoch, history = load_run(folder, cache, config, seed)
            triplets = history["triplet_order_sha256"]
            if any(triplets != reference_runs[arm, seed]["triplet_order_sha256"] for arm in MODELS):
                raise ValueError(f"sampled triplets differ for {folder}")
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                original_head = MLPAdapter(MODELS["classical"]).up.state_dict()
                torch.manual_seed(seed)
                initial = MLPAdapter(config)
            for key, value in initial.up.state_dict().items():
                torch.testing.assert_close(value, original_head[key], atol=0, rtol=0)

            quantum = model.mixer.angles.numel()
            total = sum(p.numel() for p in model.parameters() if p.requires_grad)
            traces = [item["mixer_diagnostics"] for item in history["history"]]
            difference = model.mixer.angles.detach() - initial.mixer.angles.detach()
            layer_drifts = difference.flatten(1).norm(dim=1)
            first_gradient = traces[0]["mixer_gradient_norm"]
            if first_gradient <= 0 or not (layer_drifts > 0).all() or traces[-1]["mixer_parameter_drift"] <= 0:
                raise ValueError(f"missing circuit gradients or angle updates: {folder}")
            entry = {"depth": depth, "seed": seed, "checkpoint": str((folder / "best.pt").relative_to(root)),
                     "sha256": digest(folder / "best.pt"), "selected_epoch": epoch, "triplet_order_sha256": triplets}
            diagnostics.append({**entry, "classical_trainable": total - quantum, "quantum_trainable": quantum,
                                "epochs_run": history["epochs_run"], "epoch_1_mean_quantum_gradient_norm": first_gradient,
                                "selected_quantum_angle_drift": difference.norm().item(),
                                "min_selected_layer_angle_drift": layer_drifts.min().item(),
                                "epoch_50_quantum_angle_drift": traces[-1]["mixer_parameter_drift"],
                                "train_and_validation_seconds": sum(t["epoch_seconds"] for t in traces)})
            models[depth]["amplitude", seed] = (model, epoch)
            manifests.append(entry)
    return models, diagnostics, manifests


@torch.inference_mode()
def profile_mixer(model, descriptors):
    for _ in range(10):
        model.mixer(descriptors)
    timings = []
    for _ in range(51):
        started = perf_counter_ns()
        model.mixer(descriptors)
        timings.append((perf_counter_ns() - started) / 1e6)
    return {"forward_batch_median_ms": median(timings),
            "forward_batch_p95_ms": quantiles(timings, n=100, method="inclusive")[94]}


def record_split(output, archive, dataset, cache, features, controls, amplitude, depth):
    split = cache.split
    scores, query_rows, ranks = collect_split(dataset, cache, features, {("cosplace", None): (None, None), **controls})
    verify_archived_csv(archive / f"{split}_scores.csv", scores)
    verify_archived_csv(archive / f"{split}_ranks.csv", query_rows)
    archive_rows = len(query_rows)
    new_scores, new_queries, new_ranks = collect_split(dataset, cache, features, amplitude)
    scores.extend(new_scores)
    query_rows.extend(new_queries)
    ranks.update(new_ranks)
    summaries = summarize_scores(scores, ("cosplace", *MODELS, "amplitude"))

    paired, paired_queries = [], []
    for control in ("classical", "quantum"):
        for seed in SEEDS:
            current, prior = ranks["amplitude", seed], ranks[control, seed]
            changes = prior - current
            reciprocal = current.double().reciprocal() - prior.double().reciprocal()
            identity = {"split": split, "control": control, "seed": seed, "amplitude_depth": depth}
            paired.append({**identity, "queries": len(changes), **rank_changes(prior, current),
                           "delta_mrr": reciprocal.mean().item(),
                           **{f"delta_recall_at_{k}_pp": 100 * (int((current <= k).sum()) - int((prior <= k).sum())) / len(changes)
                              for k in RECALL_KS}})
            for i, query in enumerate(cache.query.images):
                paired_queries.append({**identity, "query_id": query.image_id,
                                       "control_rank": prior[i].item(), "amplitude_rank": current[i].item(),
                                       "rank_gain": changes[i].item(), "delta_reciprocal_rank": reciprocal[i].item()})
    tables = {"scores": scores, "ranks": query_rows, "summary": summaries, "paired_summary": paired,
              "paired_queries": paired_queries}
    for name, rows in tables.items():
        _write_csv(output / f"{split}_{name}.csv", rows)
    return {"split": split, "archived_rows_verified": archive_rows, "queries_per_model_seed": len(cache.query.images),
            "gallery": len(cache.gallery.images)}


def run(args):
    selection = args.results_dir / "frozen_amplitude.json"
    if args.stage == "test" and not selection.is_file():
        raise ValueError("freeze the amplitude selection on validation before the test follow-up")
    if args.stage == "validation" and selection.exists():
        raise FileExistsError("use a new results directory for a new selection")
    val = read_split(args.dataset_root, args.cache_dir, "val")
    features = feature_spec(val)
    val_hash = digest(args.cache_dir / "val.npz")
    legacy_entries, legacy_diagnostics, controls = fixed_models(args.archived_runs, val)
    archived_file = args.archive / "frozen_checkpoints.json"
    legacy = {"models": {arm: asdict(config) for arm, config in MODELS.items()}, "seeds": list(SEEDS),
              "feature_spec": features, "validation_cache_sha256": val_hash, "checkpoints": legacy_entries}
    if json.loads(archived_file.read_text(encoding="utf-8")) != legacy:
        raise ValueError("archived models or validation cache differ from the original frozen selection")

    candidates, diagnostics, entries = load_amplitude_candidates(args.amplitude_runs, val, legacy_entries)
    candidate_scores = []
    for depth, models in candidates.items():
        scores, _, _ = collect_split(args.dataset_root, val, features, models)
        candidate_scores.extend({**row, "depth": depth} for row in scores)
    hits = {depth: tuple(sum(row[f"hits_at_{k}"] for row in candidate_scores if row["depth"] == depth)
                         for k in RECALL_KS) for depth in DEPTHS}
    selected = max(DEPTHS, key=lambda depth: (*hits[depth], -depth))
    frozen = {"transform": "amplitude32", "qubits": 5, "selected_depth": selected, "seeds": list(SEEDS),
              "depth_selection_rule": "highest summed validation hits at 1, then 5, then 10, then shallowest depth",
              "validation_hits_by_depth": {str(depth): list(values) for depth, values in hits.items()},
              "validation_cache_sha256": val_hash, "archived_selection_sha256": digest(archived_file),
              "candidates": entries}
    destination = args.results_dir
    if args.stage == "test":
        if json.loads(selection.read_text(encoding="utf-8")) != frozen:
            raise ValueError("validation selection or checkpoints changed before test evaluation")
        test = read_split(args.dataset_root, args.cache_dir, "test")
        audit = record_split(destination, args.archive, args.dataset_root, test, features, controls,
                             candidates[selected], selected)
        _write_csv(destination / "test_archive_audit.csv", [audit])
        return

    destination.mkdir(parents=True, exist_ok=True)
    audit = [record_split(destination, args.archive, args.dataset_root, cache, features, controls,
                          candidates[selected], selected) for cache in (val, read_split(args.dataset_root, args.cache_dir, "train"))]
    _write_csv(destination / "archive_audit.csv", audit)
    _write_csv(destination / "amplitude_training.csv", diagnostics)
    _write_csv(destination / "candidate_val_scores.csv", candidate_scores)
    _write_csv(destination / "candidate_val_summary.csv", [
        {**summarize_scores([row for row in candidate_scores if row["depth"] == depth], ("amplitude",))[0],
         "depth": depth, "selected": depth == selected} for depth in DEPTHS])
    runtimes = []
    for row in (*[row for row in legacy_diagnostics if row["model"] == "quantum"], *diagnostics):
        seed = row["seed"]
        depth = row.get("depth", 4)
        old = row.get("model") == "quantum"
        model = controls["quantum", seed][0] if old else candidates[depth]["amplitude", seed][0]
        runtimes.append({"model": "quantum" if old else "amplitude", "seed": seed, "qubits": model.mixer.qubits,
                         "depth": depth, "descriptors_per_batch": len(val.query.images),
                         "train_and_validation_seconds": row["train_and_validation_seconds"],
                         **profile_mixer(model, val.query.descriptors)})
    _write_csv(destination / "simulator_runtime.csv", runtimes)
    with selection.open("x", encoding="utf-8") as stream:
        json.dump(frozen, stream, indent=2)
        stream.write("\n")
    print(f"Validation selected depth {selected}. Summed hits at 1/5/10 by depth: {hits}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validation", "test"), required=True)
    for name in ("dataset-root", "cache-dir", "archived-runs", "amplitude-runs", "results-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path(__file__).with_name("results"))
    torch.set_num_threads(1)
    run(parser.parse_args())
