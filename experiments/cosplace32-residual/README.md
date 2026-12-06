# CosPlace-32 residual adapter comparison

**The quantum residual adapter did not improve held-out retrieval over the classical residual adapter.** It gained 0.67 percentage points in mean validation Recall@1 and Recall@5, then lost 1.33 points in held-out Recall@1 and tied at Recall@5 and Recall@10. On test, both the classical adapter and unadapted CosPlace-32 scored 20% / 60% / 68%. The quantum adapter scored 18.67% / 60% / 68%.

## Descriptor and adapter settings

The frozen ResNet-18 uses the official 32-dimensional CosPlace v1.0 checkpoint, `resnet18_32_cosplace.pth` (44,848,011 bytes). The checkpoint's native projection is `[32, 512]`. Its SHA-256 is `35222876f311283ae4c9ef3a1d32e5ba748524dd4549db692bf90d4ffea3ce4e`. Extraction uses the repository's 384×512 resize, RGB normalization, and L2-normalized `float32` output. The cache is separate from the existing 512-dimensional cache. The existing model and cache format continue to support the 512-dimensional checkpoint. [Official CosPlace release assets](https://github.com/gmberton/CosPlace/releases/expanded_assets/v1.0) · [Gardens Point source](https://zenodo.org/records/4590133)

| Model | Correction branch | Trainable classical | Trainable quantum | Total |
| --- | --- | ---: | ---: | ---: |
| CosPlace-32 | — | 0 | 0 | 0 |
| Classical residual | `Linear(32,32) → ReLU → Linear(32,32)` | 2,112 | 0 | 2,112 |
| Quantum residual | `8-qubit circuit → 32 expectations → Linear(32,32)` | 1,056 | 64 | 1,120 |

Both residuals return `L2Normalize(z + 0.1 × Δ(z))`. The final linear layer includes a bias in both models. It starts with identical weights and bias within each seed, scaled by 0.05 from the seeded linear initialization. The classical branch's hidden linear layer also includes a bias. The quantum branch has 992 fewer trainable parameters in total. The comparison matches the descriptor, output head, and training procedure. Parameter counts and operations differ by design.

The quantum circuit starts in `|00000000⟩`. It repeats the following gates for each of **four rounds**, using zero-based round index `r` and wire index `i`.

1. Apply `RY(π × z[8r+i])` on wire `i` for wires 0 through 7. The circuit uses all 32 input components in their original order.
2. Apply trainable `RZ(φ[r,i])` followed by trainable `RY(β[r,i])` on every wire. Initialize `φ` uniformly within `[-0.1, 0.1]` and `β` within `π/4 + [-0.1, 0.1]`.
3. Apply the CNOT chain `0→1, 1→2, …, 6→7` in that order.

The existing PyTorch statevector operations simulate 256 complex amplitudes per image. Readout concatenates the eight exact single-wire `⟨Zᵢ⟩` values, then the 24 exact `⟨ZᵢZⱼ⟩` values for `i < j` in lexicographic order, omitting the four pairs with `j − i = 4`. This gives six pair observables per wire and 32 classical values in total. The eight-qubit workflow has four fixed encoding rounds. The [amplitude follow-up](AMPLITUDE.md) compares this design with a five-qubit circuit.

## Training and checkpoint selection

The gallery is `day_right` and the queries are `night_right`, with the same-frame gallery image as the positive. The 80 training pairs use frames 000–079, validation uses frames 090–139, and test uses frames 150–199. Validation and test each use the complete 50-image gallery.

Each adapter was trained for 50 epochs using Adam at `0.001`, batch size 16, cosine triplet margin `0.2`, and one sampled positive and eligible negative per training query per epoch. The negative must be more than five frames from the positive. Each model uses the same adapter weights across the three triplet roles. Seeds `42`, `123`, and `2026` generated identical triplet-sequence hashes across the two adapter arms. The earliest best validation `(Recall@1, Recall@5, Recall@10)` tuple selects the checkpoint. Patience was set to 50 to give every run the full 50-epoch budget. [Training records and triplet hashes](results/training_runs.csv)

The adapter-free baseline ran on validation before training either adapter. Both architectures and all six selected checkpoints were fixed before the test cache was extracted or ranked. The test command verifies the selected checkpoint hashes and validation cache hash against the saved selection. [Frozen selection](results/frozen_checkpoints.json)

Every quantum run had a finite, nonzero epoch-one mean circuit gradient norm (`2.04e-4` to `3.07e-4`). The selected circuit angles moved by an L2 norm of `0.0193`, `0.0225`, and `0.4163` radians for seeds 42, 123, and 2026 respectively. Each quantum run took about 8.3–8.4 seconds for its 50 training and validation epochs on one CPU thread. The tests also check the mapping of all 32 input components, finite-difference gradients, checkpoint round trips, and real-weight extraction for both descriptor dimensions. [Circuit and training diagnostics](results/training_runs.csv)

A second training and evaluation pass from the same caches reproduced all six selected checkpoints tensor-for-tensor and all 1,260 first-positive ranks across the three splits. All 58 tests passed with both real CosPlace checkpoints enabled.

## Validation results

Each parenthesized fraction gives hits out of 50 queries. Adapter means are reported with **sample SD** in percentage points and mean hits per run.

| Model | Seed | Selected epoch | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CosPlace-32 | — | — | 22% (11/50) | 64% (32/50) | 84% (42/50) |
| Classical residual | 42 | 1 | 22% (11/50) | 64% (32/50) | 84% (42/50) |
| Classical residual | 123 | 1 | 22% (11/50) | 64% (32/50) | 84% (42/50) |
| Classical residual | 2026 | 1 | 22% (11/50) | 62% (31/50) | 84% (42/50) |
| **Classical residual** | **Mean ± SD** | — | **22.00 ± 0.00% (11/50)** | **63.33 ± 1.15% (31.67/50)** | **84.00 ± 0.00% (42/50)** |
| Quantum residual | 42 | 1 | 22% (11/50) | 64% (32/50) | 84% (42/50) |
| Quantum residual | 123 | 1 | 22% (11/50) | 64% (32/50) | 84% (42/50) |
| Quantum residual | 2026 | 27 | 24% (12/50) | 64% (32/50) | 84% (42/50) |
| **Quantum residual** | **Mean ± SD** | — | **22.67 ± 1.15% (11.33/50)** | **64.00 ± 0.00% (32/50)** | **84.00 ± 0.00% (42/50)** |

## Held-out test results

| Model | Seed | Frozen epoch | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CosPlace-32 | — | — | 20% (10/50) | 60% (30/50) | 68% (34/50) |
| Classical residual | 42 | 1 | 20% (10/50) | 60% (30/50) | 68% (34/50) |
| Classical residual | 123 | 1 | 20% (10/50) | 60% (30/50) | 68% (34/50) |
| Classical residual | 2026 | 1 | 20% (10/50) | 60% (30/50) | 68% (34/50) |
| **Classical residual** | **Mean ± SD** | — | **20.00 ± 0.00% (10/50)** | **60.00 ± 0.00% (30/50)** | **68.00 ± 0.00% (34/50)** |
| Quantum residual | 42 | 1 | 20% (10/50) | 60% (30/50) | 68% (34/50) |
| Quantum residual | 123 | 1 | 18% (9/50) | 60% (30/50) | 68% (34/50) |
| Quantum residual | 2026 | 27 | 18% (9/50) | 60% (30/50) | 68% (34/50) |
| **Quantum residual** | **Mean ± SD** | — | **18.67 ± 1.15% (9.33/50)** | **60.00 ± 0.00% (30/50)** | **68.00 ± 0.00% (34/50)** |

## Recall differences and first-positive ranks

Differences are mean paired changes in percentage points. The CSVs include the three individual differences and sample SDs.

| Split | Comparison | Δ Recall@1 (pp) | Δ Recall@5 (pp) | Δ Recall@10 (pp) |
| --- | --- | ---: | ---: | ---: |
| Val | Classical − CosPlace-32 | 0.00 | −0.67 | 0.00 |
| Val | Quantum − CosPlace-32 | +0.67 | 0.00 | 0.00 |
| Val | Quantum − classical | +0.67 | +0.67 | 0.00 |
| Test | Classical − CosPlace-32 | 0.00 | 0.00 | 0.00 |
| Test | Quantum − CosPlace-32 | −1.33 | 0.00 | 0.00 |
| Test | Quantum − classical | −1.33 | 0.00 | 0.00 |

Against the classical adapter, the quantum adapter improved 11, worsened 6, and tied 133 first-positive ranks on validation. On test it improved 7, worsened 7, and tied 136 ranks. Those counts pool the same queries across the three training seeds. Mean test reciprocal rank was **0.36033** for quantum and **0.36627** for classical. One query changes a single seed's Recall@K by 2 percentage points. These results describe one held-out segment of the Gardens Point route. [Validation differences](results/val_differences.csv) · [Test differences](results/test_differences.csv)

## Reproduction

Run from the repository root with the prepared Gardens Point dataset. Outputs in the example use fresh experiment directories. Keep the official weights and descriptor caches in the ignored `checkpoints/` and `artifacts/` directories.

```bash
python -m pip install -e .
export OMP_NUM_THREADS=1
mkdir -p checkpoints
curl -fLSs 'https://github.com/gmberton/CosPlace/releases/download/v1.0/resnet18_32_cosplace.pth' \
  -o checkpoints/resnet18_32_cosplace.pth
shasum -a 256 checkpoints/resnet18_32_cosplace.pth

vpr-baseline prepare-gardens-point --dataset-root data/GardensPointWalking
experiment_dataset=data/GardensPointWalking
experiment_cache=artifacts/gardens-point-cosplace32
experiment_runs=artifacts/cosplace32-reproduction/runs
experiment_results=artifacts/cosplace32-reproduction/results

extract_split() {
  vpr-baseline extract --dataset-root "$experiment_dataset" --cache-dir "$experiment_cache" \
    --descriptor-dim 32 --checkpoint checkpoints/resnet18_32_cosplace.pth --split "$1"
}
extract_split val
vpr-baseline evaluate --dataset-root "$experiment_dataset" --cache-dir "$experiment_cache" --split val
extract_split train

for experiment_arm in classical quantum; do
  case $experiment_arm in
    classical) experiment_transform=mlp ;;
    quantum) experiment_transform=quantum32 ;;
  esac
  for experiment_seed in 42 123 2026; do
    vpr-baseline train-adapter --dataset-root "$experiment_dataset" --cache-dir "$experiment_cache" \
      --adapter residual --transform "$experiment_transform" --seed "$experiment_seed" \
      --alpha 0.1 --epochs 50 --patience 50 --learning-rate 0.001 --margin 0.2 \
      --batch-size 16 --negative-window 5 --output-dir "$experiment_runs/$experiment_arm-s$experiment_seed"
  done
done

compare_stage() {
  python experiments/cosplace32-residual/compare.py --stage "$1" --dataset-root "$experiment_dataset" \
    --cache-dir "$experiment_cache" --runs-dir "$experiment_runs" --results-dir "$experiment_results"
}
compare_stage validation
extract_split test
compare_stage test

COSPLACE_CHECKPOINT=checkpoints/resnet18_512_cosplace.pth \
  COSPLACE32_CHECKPOINT=checkpoints/resnet18_32_cosplace.pth python -m unittest discover -s tests -v
```

The score exports include integer query counts, percentages, and full-gallery MRR. The rank exports include each query ID, first correct gallery ID, and one-based rank. Train ranks are included for completeness. [Validation scores](results/val_scores.csv) · [Validation summary](results/val_summary.csv) · [Test scores](results/test_scores.csv) · [Test summary](results/test_summary.csv) · [Train ranks](results/train_ranks.csv) · [Validation ranks](results/val_ranks.csv) · [Test ranks](results/test_ranks.csv)
