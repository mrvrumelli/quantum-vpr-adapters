"""Compare frozen checkpoint representations, retrieval and cross-route transfer."""

import argparse
import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn

from protocol import CORRIDOR_LABEL_SHA256, CORRIDOR_REVISION, MODELS, SEEDS, STAGE32_ARMS, TRAINING, frame, read_gardens
from vpr_baseline.adapter_experiment import _write_csv
from vpr_baseline.adapters import feature_spec, load_adapter
from vpr_baseline.cache import load_split_cache
from vpr_baseline.data import load_manifests, load_positives
from vpr_baseline.diagnostics import rank_changes
from vpr_baseline.representation import input_jacobians, linear_cka, perturbation_gain, residual_geometry
from vpr_baseline.residual_study import (
    RETRIEVAL_METRICS, distribution, feature_covariance, measure_snapshot, paired_block_bootstrap, retrieval_values,
)
from vpr_baseline.retrieval import evaluate_retrieval, l2_normalize
from vpr_baseline.training import build_triplet_pool


@torch.no_grad()
def layers(model, cache):
    raw = torch.cat((cache.query.descriptors, cache.gallery.descriptors))
    if model is None:
        return None, None, torch.zeros_like(raw), raw
    query, gallery = (model.components(group.descriptors) for group in (cache.query, cache.gallery))
    projected, readout, delta, residual = (torch.cat((one, two)) for one, two in zip(query, gallery, strict=True))
    return projected, readout, model.config.alpha * delta, l2_normalize(residual)


def feature_stats(readout, identity, tables):
    covariance, rank = feature_covariance(readout)
    trace = covariance.trace().item()
    for i, values in enumerate(readout.T):
        tables["readout_wires"].append({**identity, "wire": i, **distribution(values, "output"),
                                       **{f"cov_to_{j}": v for j, v in enumerate(covariance[i].tolist())}})
    return {"readout_variance": trace, "readout_effective_rank": rank,
            "readout_top_pc_fraction": torch.linalg.eigvalsh(covariance)[-1].item() / trace if trace else None}


def local_mapping(mixer, projected, identity, tables):
    points = projected.double()
    jac = input_jacobians(mixer, points)
    spectrum = torch.linalg.svdvals(jac)
    energy = jac.square().sum(dim=(1, 2))
    diagonal = jac.diagonal(dim1=1, dim2=2).square().sum(dim=1)
    off_diagonal = torch.where(energy > 0, (energy - diagonal).clamp_min(0) / energy, 0)
    tables["jacobians"].append({**identity,
        **{key: val for i, column in enumerate(spectrum.T, 1) for key, val in distribution(column, f"sigma_{i}").items()},
        **distribution(off_diagonal, "off_diagonal_energy_fraction"),
        **distribution(perturbation_gain(mixer, points, 0.01), "axis_gain_001"),
        **distribution(perturbation_gain(mixer, points, 0.1), "axis_gain_010")})


def record_effects(cache, labels, negatives, model, original, identity, tables, ranks, observed):
    snapshot = measure_snapshot(cache, labels, model) if model is not None else original
    vectors = torch.cat((cache.query.descriptors, cache.gallery.descriptors))
    _, _, correction, descriptors = observed
    key = identity["dataset"], identity["arm"], identity["seed"]
    ranks[key] = snapshot.ranks
    shifts = snapshot.scores - original.scores
    record = {**identity, **snapshot.metrics, **residual_geometry(vectors, descriptors, correction),
              **rank_changes(original.ranks, snapshot.ranks)}
    for label, pairs in (("positive", labels), ("negative", negatives)):
        changes = torch.cat([shifts[i, sorted(refs)] for i, refs in enumerate(pairs)])
        record.update({**distribution(changes, f"{label}_shift"),
                       f"{label}_increased": int((changes > 0).sum()), f"{label}_decreased": int((changes < 0).sum())})
    tables["runs"].append(record)
    for i, query in enumerate(cache.query.images):
        current, prior = map(int, (snapshot.ranks[i], original.ranks[i]))
        pos, neg = sorted(labels[i]), sorted(negatives[i])
        pos_shift, neg_shift = shifts[i, pos].mean().item(), shifts[i, neg].mean().item()
        margin = snapshot.scores[i, pos].max() - snapshot.scores[i, neg].max()
        margin_before = original.scores[i, pos].max() - original.scores[i, neg].max()
        tables["queries"].append({**identity, "query_id": query.image_id, "frame": frame(query),
                                 "rank": current, "cosplace_rank": prior, "rr_change": 1 / current - 1 / prior,
                                 "positive_cosine_shift": pos_shift, "negative_cosine_shift": neg_shift,
                                 "best_positive_minus_hardest_negative_shift": (margin - margin_before).item()})
    return record


def centered_probe(training_mean, readout, num_queries, labels):
    queries, gallery = (readout - training_mean).split((num_queries, len(readout) - num_queries))
    zero = sum(int((group.norm(dim=1) == 0).sum()) for group in (queries, gallery))
    return {"readout_probe_zero_rows": zero, **({f"readout_probe_{key}": val for key, val in
            evaluate_retrieval(queries, gallery, labels).items()} if zero == 0 else {})}


def verify_previous(models, epochs, paths, seed, stage32):
    sources = [(arm, stage32 / "runs" / f"{prior}-s{seed}" / "best.pt") for arm, prior in STAGE32_ARMS.items()] if stage32 else []
    legacy = paths / "classical-bottleneck" / "runs" / f"residual-i64-b4-s{seed}" / "best.pt"
    if seed in (42, 123, 2026) and legacy.is_file():
        sources.append(("residual_mlp", legacy))
    audits = []
    for arm, path in sources:
        archived = torch.load(path, weights_only=True, map_location="cpu")
        model = models[arm]
        if epochs[arm] != archived["epoch"]:
            raise ValueError(f"selected epoch changed for {path}")
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, archived["state_dict"][key], rtol=0, atol=0)
        audits.append({"arm": arm, "seed": seed, "epoch": epochs[arm], "archive": str(path), "bitwise_state_match": True})
    return audits


def pairwise(tables, ranks, datasets):
    pairs = [(arm, "cosplace") for arm in MODELS if arm != "cosplace"]
    pairs += [("pqc_trainable", arm) for arm in MODELS if arm not in ("pqc_trainable", "cosplace")]
    for dataset, cache in datasets.items():
        frames = tuple(frame(row) for row in cache.query.images)
        blocks = (5, 10)
        for arm, control in pairs:
            deltas = defaultdict(list)
            for seed in SEEDS:
                current = ranks[dataset, arm, seed]
                reference = ranks[dataset, control, None if control == "cosplace" else seed]
                values, baseline = retrieval_values(current), retrieval_values(reference)
                differences = {k: (v - baseline[k]).numpy() for k, v in values.items()}
                identity = {"dataset": dataset, "arm": arm, "control": control, "seed": seed}
                tables["paired_seeds"].append({**identity, **rank_changes(reference, current),
                                         **{k: float(v.mean()) for k, v in differences.items()}})
                for k, values in differences.items():
                    deltas[k].append(values)
                if arm == "pqc_trainable":
                    for i, row in enumerate(cache.query.images):
                        tables["pqc_paired_queries"].append({**identity, "query_id": row.image_id, "frame": frames[i],
                            "rank": int(current[i]), "control_rank": int(reference[i]),
                            **{k: v[i] for k, v in differences.items()}})
            for metric, values in deltas.items():
                matrix = np.stack(values)
                entry = {"dataset": dataset, "arm": arm, "control": control, "metric": metric,
                         "mean_delta": float(matrix.mean()), "sample_sd_seed_delta": float(matrix.mean(axis=1).std(ddof=1))}
                for size in blocks:
                    low, high = paired_block_bootstrap(matrix, frames, block_length=size, partial_block=True)
                    entry.update({f"ci95_low_{size}": low, f"ci95_high_{size}": high})
                tables["paired_effects"].append(entry)


def summarize(tables):
    measures = (*RETRIEVAL_METRICS, "readout_probe_MRR", "effective_rank", "readout_variance", "readout_effective_rank",
                "readout_top_pc_fraction", "scaled_correction_mean", "relative_correction_mean", "cosine_to_original_mean",
                "displacement_mean", "correction_cosine_to_original_mean", "correction_direction_coherence",
                "orthogonal_correction_mean", "parallel_correction_mean", "descriptor_cka", "pairwise_similarity_pearson",
                "pairwise_similarity_rmse", "positive_shift_mean", "negative_shift_mean", "rank_improved", "rank_worsened",
                "rank_unchanged", "native_readout_vs_pqc_cka", "shared_readout_vs_pqc_cka", "native_readout_vs_input_cka",
                "correction_vs_pqc_cka", "correction_vs_pqc_cosine", "descriptor_vs_pqc_cka")
    groups = defaultdict(list)
    for row in tables["runs"]:
        groups[row["dataset"], row["arm"]].append(row)
    for (dataset, arm), rows in groups.items():
        summary = {"dataset": dataset, "arm": arm, "evaluations": len(rows)}
        for key in measures:
            values = [row[key] for row in rows if row.get(key) is not None]
            if values:
                summary[f"{key}_mean"] = mean(values)
                summary[f"{key}_sample_sd"] = stdev(values) if len(values) > 1 else None
        tables["summary"].append(summary)

    scores = {(row["dataset"], row["arm"], row["seed"]): row for row in tables["runs"]}
    for arm in MODELS:
        if arm == "cosplace":
            continue
        for seed in SEEDS:
            train, val, route = [scores[dataset, arm, seed] for dataset in ("gardens_train", "gardens_val", "corridor")]
            entry = {"arm": arm, "seed": seed, "selected_epoch": train["selected_epoch"]}
            for metric in RETRIEVAL_METRICS:
                lifts = [row[metric] - scores[row["dataset"], "cosplace", None][metric] for row in (train, val, route)]
                entry.update({f"{metric}_train_minus_val": train[metric] - val[metric],
                              f"{metric}_lift_train_minus_val": lifts[0] - lifts[1],
                              f"{metric}_lift_corridor_minus_val": lifts[2] - lifts[1]})
            tables["split_gaps"].append(entry)


def run(dataset, cache_dir, corridor_root, corridor_cache, profiled, results, stage32, archives):
    caches, positives = read_gardens(dataset, cache_dir)
    corridor_manifest = load_manifests(corridor_root, splits=("val",))["val"]
    corridor = load_split_cache(corridor_cache, "val", corridor_manifest)
    if (corridor.provenance.get("route_id"), corridor.provenance.get("label_sha256"),
            corridor.provenance.get("source_revision")) != ("vprbench_corridor", CORRIDOR_LABEL_SHA256, CORRIDOR_REVISION):
        raise ValueError("prepare the official pinned Corridor cache before evaluation")
    if feature_spec(corridor) != feature_spec(caches["val"]):
        raise ValueError("Corridor and Gardens Point must use identical frozen descriptor extraction settings")
    pos_corridor = load_positives(corridor_root, "val", corridor.gallery.images, corridor.query.images)
    datasets = {"gardens_train": caches["train"], "gardens_val": caches["val"], "corridor": corridor}
    labels = {"gardens_train": positives["train"], "gardens_val": positives["val"], "corridor": pos_corridor}
    negatives = {name: build_triplet_pool(cache.gallery.images, cache.query.images, labels[name],
                                          TRAINING.negative_window).negatives for name, cache in datasets.items()}
    baseline = {name: measure_snapshot(cache, labels[name], None) for name, cache in datasets.items()}
    results.mkdir(parents=True, exist_ok=False)
    tables, ranks = defaultdict(list), {}
    for arm in MODELS:
        profile = json.loads((profiled / arm / "profile.json").read_text(encoding="utf-8"))
        for row in profile.pop("records"):
            tables["efficiency"].append({**row, **profile})
    for name, cache in datasets.items():
        identity = {"dataset": name, "arm": "cosplace", "seed": None}
        record_effects(cache, labels[name], negatives[name], None, baseline[name], identity, tables, ranks, layers(None, cache))

    for seed in SEEDS:
        models, epochs, centers = {}, {}, {}
        for arm, config in MODELS.items():
            if config is None:
                continue
            folder = profiled / arm / f"s{seed}"
            model, epoch = load_adapter(folder / "best.pt", caches["val"])
            if model.config != config:
                raise ValueError(f"unexpected adapter configuration: {folder}")
            models[arm], epochs[arm] = model, epoch
            centers[arm] = layers(model, caches["train"])[1].double().mean(dim=0)
            history = json.loads((folder / "history.json").read_text(encoding="utf-8"))
            for step in history["history"]:
                tables["learning_curves"].append({"arm": arm, "seed": seed, "epoch": step["epoch"],
                    "selected": step["epoch"] == epoch, "train_loss": step["train_loss"], "val_loss": step["val_loss"],
                    **step["val_recall"]})
        tables["archived_checks"].extend(verify_previous(models, epochs, archives, seed, stage32))
        mixers = {arm: (deepcopy(model.mixer).double().requires_grad_(False) if model.mixer is not None else nn.Identity())
                  for arm, model in models.items()}
        for name, cache in datasets.items():
            views = {arm: layers(model, cache) for arm, model in models.items()}
            common, pqc_readout, pqc_delta, pqc_output = views["pqc_trainable"]
            common = common.double()
            with torch.no_grad():
                reference = mixers["pqc_trainable"](common)
            for arm, model in models.items():
                projected, readout, correction, output = views[arm]
                identity = {"dataset": name, "arm": arm, "seed": seed, "selected_epoch": epochs[arm]}
                record = record_effects(cache, labels[name], negatives[name], model, baseline[name], identity, tables, ranks, views[arm])
                with torch.no_grad():
                    shared = mixers[arm](common)
                parallel = torch.nn.functional.cosine_similarity(correction.double(), pqc_delta.double(), dim=1)
                nonzero = (correction.norm(dim=1) > 0) & (pqc_delta.norm(dim=1) > 0)
                record.update({**feature_stats(readout, identity, tables),
                    **centered_probe(centers[arm], readout.double(), len(cache.query.images), labels[name]),
                    "native_readout_vs_input_cka": linear_cka(readout, projected),
                    "native_readout_vs_pqc_cka": linear_cka(readout, pqc_readout),
                    "shared_readout_vs_pqc_cka": linear_cka(shared, reference),
                    "correction_vs_pqc_cka": linear_cka(correction, pqc_delta),
                    "correction_vs_pqc_cosine": parallel[nonzero].mean().item() if nonzero.any() else None,
                    "descriptor_vs_pqc_cka": linear_cka(output, pqc_output)})
                local_mapping(mixers[arm], projected, {**identity, "inputs": "native"}, tables)
                local_mapping(mixers[arm], common, {**identity, "inputs": "shared_pqc"}, tables)
        print(f"Analyzed train, validation and Corridor checkpoint results for seed {seed}", flush=True)

    pairwise(tables, ranks, datasets)
    summarize(tables)
    for name, rows in tables.items():
        if rows:
            _write_csv(results / f"{name}.csv", rows)
    cache_paths = {"gardens_train": cache_dir / "train.npz", "gardens_val": cache_dir / "val.npz",
                   "corridor": corridor_cache / "val.npz"}
    hashes = {}
    for name, path in cache_paths.items():
        with path.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    inventory = {"gardens_route_count": 1, "independent_evaluation_routes": 1,
        "train_route": "gardens_point_campus", "validation_route": "gardens_point_campus",
        "external_route": "vprbench_corridor", "held_out_gardens_test_read": False,
        "corridor_source_revision": CORRIDOR_REVISION, "corridor_label_sha256": CORRIDOR_LABEL_SHA256,
        "cache_sha256": hashes,
        "subsets": {name: {"queries": len(cache.query.images), "gallery": len(cache.gallery.images),
            "labeled_pairs": sum(map(len, labels[name])), "query_first_frame": min(map(frame, cache.query.images)),
            "query_last_frame": max(map(frame, cache.query.images))} for name, cache in datasets.items()},
        "settings": {"seeds": SEEDS, "training": asdict(TRAINING), "models": {k: asdict(v) if v else None for k, v in MODELS.items()},
                     "bootstrap_draws": 20000, "bootstrap_seed": 3202, "bootstrap_block_lengths": [5, 10]}}
    (results / "route_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "cache-dir", "corridor-root", "corridor-cache", "profile-dir", "results-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--stage-32-dir", type=Path)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.dataset_root, args.cache_dir, args.corridor_root, args.corridor_cache, args.profile_dir,
        args.results_dir, args.stage_32_dir, args.artifacts_dir)
