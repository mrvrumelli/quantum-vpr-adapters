# CosPlace-512 block amplitude and signed-norm comparison

**The signed-norm slot did not improve mean MRR over the zero slot on any of the three evaluations.** Mean signed-minus-zero MRR was −0.00151 on Gardens Point validation, −0.00194 on its test follow-up, and −0.00150 on Corridor. Both adapters increased mean Recall@1 and MRR over frozen CosPlace-512 on validation and Corridor and decreased both on Gardens Point test.

## Block adapter and matched control

The frozen descriptor is split into **16 contiguous blocks of 32**, keeping its original order. In each nonzero block `b`, the largest absolute component sets the sign, with the first index winning ties. The model computes `m = sign(b[j]) × ||b||₂` and `u = b / m`. The implementation rescales by the signed pivot before taking the norm to avoid underflow for tiny blocks. It reconstructs the original block as `m × u`. Each nonzero block starts a fresh, directly initialized five-qubit statevector from the 32 canonical amplitudes. Wire 0 is the least significant basis bit. The simulator batches independent block states, then scatters their readouts to the original block positions. An all-zero block skips state preparation and its correction is set to zero even with a nonzero head bias.

The shared PQC reuses the two-layer signed-amplitude circuit. Each layer applies trainable `RZ → RY` on each wire, then the sequential chain `CNOT(0,1), CNOT(1,2), CNOT(2,3), CNOT(3,4)`. It reads 16 Z-type and 16 X-type expectations. Each axis uses five single wires, all ten pairs in lexicographic order, and the five-wire parity. Direct amplitude preparation is a simulator operation. Hardware would need a separate state preparation circuit. [Original PQC and observable ordering](../cosplace32-residual/AMPLITUDE.md#matched-designs)

Both models append a 33rd input to the 32 measurements and share a single bias-enabled `Linear(33,32)` readout across all blocks. `block_amplitude_zero` supplies zero and `block_amplitude_signed` supplies `m`. The descriptors and canonical amplitudes passed to the PQCs are identical. The output is `L2Normalize(concat(b + 0.1 × Δ(b)))`, adding the correction to the original block before concatenation. There is no learned input projection. The reconstruction, zero-mask behavior, 512-dimensional output, and independent block readouts are covered by the tests. [Adapter implementation](../../src/vpr_baseline/adapters.py)

Both adapters have **1,088 classical and 20 quantum trainable parameters**, or **1,108 total**. They start from identical PQC angles and readout weights within each seed. The zero-slot model includes the same 32 weights connected to that slot, which receive zero gradients under this optimizer because their input is always zero. The selected checkpoints verified zero drift for that column in the control and nonzero drift for the signed variant in all five pairs. The ablation tests the combined signed norm, which carries both the block magnitude and its overall sign.

## Protocol and completion

The five paired seeds were **42, 123, 2026, 7, and 31415**, as in the earlier CosPlace-512 cross-route study. Each of the **ten runs completed 50 epochs** using batch size 16, Adam at `0.001`, cosine triplet margin `0.2`, and a five-frame negative exclusion window. Both runs for each seed matched their sampled triplet hash. The fixed scale was `λ=0.1`. The earliest best Gardens Point validation tuple `(Recall@1, Recall@5, Recall@10)` selected the checkpoint. The evaluation commands check the checkpoint and train/validation cache hashes against the saved selection before loading Gardens Point test or Corridor.

We used the original frozen CosPlace-512 caches. Gardens Point training uses 80 queries. Validation and test each use 50 queries and 50 references with same-frame positives. Corridor is a distinct evaluation route with 111 queries and 111 references and the published clipped ±2-frame positives. The labels and backbone preprocessing are the same as in the existing pipeline. All three evaluation splits were scored separately using full-gallery cosine ranking. MRR uses the reciprocal rank of the first positive. [Corridor protocol and source](../quantum-stage-3-3/README.md#route-audit-and-fixed-protocol) · [Frozen choices](results/frozen_selection.json)

The normal `train-adapter` entry point produced nonzero epoch-one mean PQC gradient norms in all ten real runs, ranging from `7.01e-5` to `1.82e-4`. Every layer in every selected checkpoint moved from its initialization. Runs took about 5.1–5.9 seconds each for the 50 training and validation epochs on one ARM64 CPU thread. [Parameters, checkpoints, and gradient logs](results/training_runs.csv)

All 66 tests passed with both real CosPlace checkpoints enabled. A fresh replay matched all ten checkpoint hashes, 2,321 first-positive ranks, and 3,165 paired query changes. The CosPlace-32 experiment still reproduced its archived validation ranks and selection manifest.

## Results by seed

Recall@1 is a percentage. Means and sample standard deviations across the five seeds are shown for both adapters. The frozen backbone is evaluated once per split. Recall@5/10, integer counts, and all first-positive ranks are included in the CSV exports.

### Gardens Point validation

| Model | Seed | Recall@1 | MRR |
| --- | ---: | ---: | ---: |
| Frozen CosPlace-512 | — | 30.00% (15/50) | 0.55626 |
| Zero slot | 42 | 34.00% (17/50) | 0.57602 |
| Zero slot | 123 | 34.00% (17/50) | 0.57470 |
| Zero slot | 2026 | 36.00% (18/50) | 0.59082 |
| Zero slot | 7 | 34.00% (17/50) | 0.57817 |
| Zero slot | 31415 | 34.00% (17/50) | 0.58129 |
| **Zero slot** | **Mean ± SD** | **34.40 ± 0.89%** | **0.58020 ± 0.00644** |
| Signed norm | 42 | 36.00% (18/50) | 0.58294 |
| Signed norm | 123 | 34.00% (17/50) | 0.57470 |
| Signed norm | 2026 | 36.00% (18/50) | 0.58689 |
| Signed norm | 7 | 34.00% (17/50) | 0.56765 |
| Signed norm | 31415 | 34.00% (17/50) | 0.58127 |
| **Signed norm** | **Mean ± SD** | **34.80 ± 1.10%** | **0.57869 ± 0.00758** |

[Scores and counts](results/val_scores.csv) · [Rank export](results/val_ranks.csv) · [Paired scores](results/val_paired_summary.csv) · [Paired queries](results/val_paired_queries.csv)

### Gardens Point test follow-up

| Model | Seed | Recall@1 | MRR |
| --- | ---: | ---: | ---: |
| Frozen CosPlace-512 | — | 38.00% (19/50) | 0.60021 |
| Zero slot | 42 | 36.00% (18/50) | 0.59291 |
| Zero slot | 123 | 36.00% (18/50) | 0.58584 |
| Zero slot | 2026 | 36.00% (18/50) | 0.59291 |
| Zero slot | 7 | 38.00% (19/50) | 0.60291 |
| Zero slot | 31415 | 36.00% (18/50) | 0.59606 |
| **Zero slot** | **Mean ± SD** | **36.40 ± 0.89%** | **0.59413 ± 0.00618** |
| Signed norm | 42 | 36.00% (18/50) | 0.59291 |
| Signed norm | 123 | 36.00% (18/50) | 0.58602 |
| Signed norm | 2026 | 36.00% (18/50) | 0.59291 |
| Signed norm | 7 | 36.00% (18/50) | 0.59301 |
| Signed norm | 31415 | 36.00% (18/50) | 0.59606 |
| **Signed norm** | **Mean ± SD** | **36.00 ± 0.00%** | **0.59218 ± 0.00370** |

[Scores and counts](results/test_scores.csv) · [Rank export](results/test_ranks.csv) · [Paired scores](results/test_paired_summary.csv) · [Paired queries](results/test_paired_queries.csv)

### Corridor evaluation

| Model | Seed | Recall@1 | MRR |
| --- | ---: | ---: | ---: |
| Frozen CosPlace-512 | — | 59.46% (66/111) | 0.71570 |
| Zero slot | 42 | 58.56% (65/111) | 0.71063 |
| Zero slot | 123 | 62.16% (69/111) | 0.73087 |
| Zero slot | 2026 | 60.36% (67/111) | 0.72231 |
| Zero slot | 7 | 60.36% (67/111) | 0.72290 |
| Zero slot | 31415 | 60.36% (67/111) | 0.72311 |
| **Zero slot** | **Mean ± SD** | **60.36 ± 1.27%** | **0.72197 ± 0.00725** |
| Signed norm | 42 | 59.46% (66/111) | 0.71597 |
| Signed norm | 123 | 61.26% (68/111) | 0.72336 |
| Signed norm | 2026 | 59.46% (66/111) | 0.71475 |
| Signed norm | 7 | 60.36% (67/111) | 0.72122 |
| Signed norm | 31415 | 61.26% (68/111) | 0.72702 |
| **Signed norm** | **Mean ± SD** | **60.36 ± 0.90%** | **0.72047 ± 0.00512** |

[Scores and counts](results/corridor_scores.csv) · [Rank export](results/corridor_ranks.csv) · [Paired scores](results/corridor_paired_summary.csv) · [Paired queries](results/corridor_paired_queries.csv)

## Signed norm compared with zero slot

Deltas subtract zero-slot scores from signed-norm scores. Each cell gives Recall@1 percentage points and MRR.

| Seed | Gardens val Δ R@1 / Δ MRR | Gardens test Δ R@1 / Δ MRR | Corridor Δ R@1 / Δ MRR |
| ---: | ---: | ---: | ---: |
| 42 | +2.00 / +0.00692 | +0.00 / +0.00000 | +0.90 / +0.00534 |
| 123 | +0.00 / +0.00000 | +0.00 / +0.00018 | -0.90 / -0.00751 |
| 2026 | +0.00 / -0.00393 | +0.00 / +0.00000 | -0.90 / -0.00756 |
| 7 | +0.00 / -0.01052 | -2.00 / -0.00990 | +0.00 / -0.00168 |
| 31415 | +0.00 / -0.00002 | +0.00 / +0.00000 | +0.90 / +0.00390 |
| Mean | +0.40 / -0.00151 | -0.40 / -0.00194 | +0.00 / -0.00150 |

Against the zero slot, signed norm improved 5 and worsened 9 first-positive ranks on validation, improved 2 and worsened 2 on Gardens test, and improved 12 and worsened 24 on Corridor. These counts pool the same queries across training seeds. The +0.40-point validation Recall@1 change amounts to one additional hit over 250 query–seed observations. The signed norm's lower mean MRR on each split and its mixed Recall@1 changes give no evidence of a retrieval benefit in this experiment.

### Compared with frozen CosPlace-512

| Split | Zero slot Δ R@1 (pp) / Δ MRR | Signed norm Δ R@1 (pp) / Δ MRR |
| --- | ---: | ---: |
| Gardens validation | +4.40 / +0.02394 | +4.80 / +0.02243 |
| Gardens test | −1.60 / −0.00609 | −2.00 / −0.00803 |
| Corridor | +0.90 / +0.00627 | +0.90 / +0.00477 |

Corridor MRR increased while Recall@5 and Recall@10 declined for both adapters. The data cover one independent transfer route, and the Gardens test segment is reused from earlier studies. These comparisons describe the measured splits and the paired seeds.

## Reproduction

Run from the repository root with the prepared datasets and the existing 512-wide caches in `artifacts/gardens-point` and `artifacts/vprbench-corridor`. The earlier reports document asset acquisition, checkpoint hashes, and cache preparation. [Gardens Point cache commands](../../README.md#extract-and-evaluate) · [Corridor cache commands](../quantum-stage-3-3/README.md#reproduction)

```bash
python -m pip install -e .
export OMP_NUM_THREADS=1
block_dataset=data/GardensPointWalking
block_cache=artifacts/gardens-point
block_runs=artifacts/cosplace512-block-reproduction/runs
block_results=artifacts/cosplace512-block-reproduction/results

for block_seed in 42 123 2026 7 31415; do
  for block_variant in zero signed; do
    vpr-baseline train-adapter --dataset-root "$block_dataset" --cache-dir "$block_cache" \
      --adapter residual --transform "block_amplitude_$block_variant" --circuit-depth 2 \
      --alpha 0.1 --epochs 50 --patience 50 --learning-rate 0.001 --margin 0.2 \
      --batch-size 16 --negative-window 5 --seed "$block_seed" \
      --output-dir "$block_runs/$block_variant-s$block_seed"
  done
done

for block_stage in validation test corridor; do
  python experiments/cosplace512-block-amplitude/compare.py --stage "$block_stage" \
    --dataset-root "$block_dataset" --cache-dir "$block_cache" \
    --runs-dir "$block_runs" --results-dir "$block_results"
done

COSPLACE_CHECKPOINT=checkpoints/resnet18_512_cosplace.pth \
  COSPLACE32_CHECKPOINT=checkpoints/resnet18_32_cosplace.pth python -m unittest discover -s tests -v
```
