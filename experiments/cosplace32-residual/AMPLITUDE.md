# Five-qubit amplitude residual follow-up

The five-qubit adapter had higher validation MRR than both residual controls. On the previously evaluated Gardens Point test split, it had higher MRR than the eight-qubit adapter by **0.00431** and lower MRR than the classical residual by **0.00162**. Its test Recall@1 matched the classical adapter, its Recall@5 was two percentage points lower, and all four arms tied at Recall@10. These are small paired differences on a single route.

## Matched designs

All four arms use the same frozen, native 32-dimensional CosPlace cache, the existing Gardens Point frame split, and night queries with same-frame day references. The 80 training pairs span frames 000–079. Validation uses frames 090–139 and the test follow-up uses frames 150–199, each with 50 queries and 50 references. Retrieval ranks the full gallery by cosine similarity. MRR is the mean reciprocal rank of the first correct match.

| Arm | Circuit and readout | Trainable classical | Trainable quantum | Total |
| --- | --- | ---: | ---: | ---: |
| CosPlace-32 | Cached descriptor | 0 | 0 | 0 |
| Classical residual | `Linear(32,32) → ReLU → Linear(32,32)` | 2,112 | 0 | 2,112 |
| Eight-qubit angle residual | Four rounds, 8 Z and 24 ZZ | 1,056 | 64 | 1,120 |
| Five-qubit amplitude residual, selected | Two layers, 16 Z-type and 16 X-type | 1,056 | 20 | 1,076 |
| Five-qubit amplitude residual, validation candidate | Four layers, same readout | 1,056 | 40 | 1,096 |

The archived quantum checkpoints use `quantum32`. The circuit starts in `|00000000⟩`. Round `r` applies `RY(πz[8r+i])` on wire `i`, then each wire receives trainable `RZ → RY`, followed by the sequential CNOT chain `0→1, 1→2, …, 6→7`. There are four rounds. Its 32 outputs are the eight `⟨Zᵢ⟩` and the 24 `⟨ZᵢZⱼ⟩` with `i < j` and `j − i ≠ 4`, ordered lexicographically after the singles. The eight-qubit configuration has fixed depth. [Original run and checkpoint provenance](README.md)

For `amplitude32`, direct statevector initialization provides the input state in simulation. The real signed component `z[i] / ||z||₂` initializes the amplitude of basis state `|i⟩`. Wire 0 is the least significant bit, so index 1 is `|00001⟩` in wire order 4 through 0. The simulator retains all 32 complex amplitudes with zero imaginary part at initialization. Hardware state preparation would require its own circuit and cost, which are outside the measured simulation runtime.

Each amplitude circuit layer applies trainable `RZ → RY` on each wire, then the sequential `CNOT(0,1)`, `CNOT(1,2)`, `CNOT(2,3)`, and `CNOT(3,4)`. Initial `RZ` angles are uniform on `[-0.1, 0.1]` and `RY` angles are uniform on `π/4 + [-0.1, 0.1]`, as in the angle arm. The feature vector starts with `Z` on each wire, then all ten lexicographic `ZZ` pairs, then `ZZZZZ`. The last 16 values use the same supports with `X`. The X operators measure interference between amplitudes. The sign test changes the relative sign of `|00000⟩` and `|10000⟩` and changes the `X` expectation on wire 4 from +1 to −1. A global sign flip leaves the readout invariant, including at nonzero trainable angles. The residual skip still receives the original signed vector.

Both quantum readouts feed the same architecture for the correction head, a trainable `Linear(32,32)` with bias. Within each seed, all three residual arms start from identical head weights and bias, scaled by 0.05 as in the prior experiment. Each outputs `L2Normalize(z + 0.1 × Δ(z))`. The five-qubit design has no trainable input projection or dimensionality reduction. The comparison changes encoding, qubit count, depth, parameter count, and readout together. It compares the complete adapters.

## Training and validation selection

The three historical arms were reused. Their checkpoint hashes and validation cache hash matched the archived selection, and their first-positive ranks and score rows were recounted and verified on all three splits. The six new amplitude runs share seeds 42, 123, and 2026 at both depths. Each used 50 epochs, Adam with learning rate 0.001, batch size 16, cosine triplet margin 0.2, and the original five-frame exclusion window for negatives. The triplet-sequence hashes matched both archived residuals for each seed.

Each checkpoint is the earliest epoch at the best lexicographic validation Recall@1, Recall@5, and Recall@10 tuple. The depth selection uses the same metric order across the three seeds, then favors fewer layers on an exact tie. Both depths gave `(36, *, 126)` hits out of 150 query–seed observations at ranks 1 and 10. Two layers won the Recall@5 tiebreaker **95/150 to 94/150**. Its checkpoints were fixed at epochs 7, 9, and 3. Only this amplitude depth entered the test follow-up. [Depth candidates](amplitude-results/candidate_val_scores.csv) · [Frozen selection](amplitude-results/frozen_amplitude.json)

All six amplitude runs showed finite, nonzero circuit gradients and angle updates in every selected layer. For the selected depth, epoch-one mean gradient norms were `1.78e-4`, `2.44e-4`, and `2.24e-4` for seeds 42, 123, and 2026. The corresponding selected checkpoint angle changes were `0.0692`, `0.0841`, and `0.0384` radians in L2 norm. All runs completed the budget. [Training diagnostics and triplet hashes](amplitude-results/amplitude_training.csv) · [Archive checks](amplitude-results/archive_audit.csv) · [Test archive check](amplitude-results/test_archive_audit.csv)

All 60 tests passed with both real CosPlace checkpoints enabled. An independent dense-matrix check agreed on all 32 Pauli expectations within `5.56e-16`. The six-run replay reproduced the candidate checkpoint hashes, all 1,800 exported ranks, and all 1,080 paired query changes. Re-exporting the original experiment reproduced its archived files byte-for-byte.

## Validation

Recall values are percentages. Counts in parentheses are successes out of 50 queries for an individual run. Mean rows give mean ± sample SD across the three seeds.

| Model | Seed | Recall@1 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| CosPlace-32 | — | 22 (11) | 64 (32) | 84 (42) | 0.41109 |
| Classical residual | 42 | 22 (11) | 64 (32) | 84 (42) | 0.41109 |
| Classical residual | 123 | 22 (11) | 64 (32) | 84 (42) | 0.41109 |
| Classical residual | 2026 | 22 (11) | 62 (31) | 84 (42) | 0.40995 |
| **Classical residual** | **Mean ± SD** | **22.00 ± 0.00** | **63.33 ± 1.15** | **84.00 ± 0.00** | **0.41071 ± 0.00066** |
| Eight-qubit angle | 42 | 22 (11) | 64 (32) | 84 (42) | 0.41116 |
| Eight-qubit angle | 123 | 22 (11) | 64 (32) | 84 (42) | 0.40776 |
| Eight-qubit angle | 2026 | 24 (12) | 64 (32) | 84 (42) | 0.41253 |
| **Eight-qubit angle** | **Mean ± SD** | **22.67 ± 1.15** | **64.00 ± 0.00** | **84.00 ± 0.00** | **0.41048 ± 0.00245** |
| Five-qubit amplitude | 42 | 24 (12) | 64 (32) | 84 (42) | 0.41937 |
| Five-qubit amplitude | 123 | 24 (12) | 64 (32) | 84 (42) | 0.41937 |
| Five-qubit amplitude | 2026 | 24 (12) | 62 (31) | 84 (42) | 0.42081 |
| **Five-qubit amplitude** | **Mean ± SD** | **24.00 ± 0.00** | **63.33 ± 1.15** | **84.00 ± 0.00** | **0.41985 ± 0.00083** |

## Test follow-up on the same split

This is a follow-up on the same 50 queries evaluated in the original CosPlace-32 experiment. The prior test ranks are reused and the new depth and checkpoint selection came from validation.

| Model | Seed | Recall@1 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| CosPlace-32 | — | 20 (10) | 60 (30) | 68 (34) | 0.36635 |
| Classical residual | 42 | 20 (10) | 60 (30) | 68 (34) | 0.36622 |
| Classical residual | 123 | 20 (10) | 60 (30) | 68 (34) | 0.36622 |
| Classical residual | 2026 | 20 (10) | 60 (30) | 68 (34) | 0.36635 |
| **Classical residual** | **Mean ± SD** | **20.00 ± 0.00** | **60.00 ± 0.00** | **68.00 ± 0.00** | **0.36627 ± 0.00008** |
| Eight-qubit angle | 42 | 20 (10) | 60 (30) | 68 (34) | 0.36628 |
| Eight-qubit angle | 123 | 18 (9) | 60 (30) | 68 (34) | 0.35629 |
| Eight-qubit angle | 2026 | 18 (9) | 60 (30) | 68 (34) | 0.35844 |
| **Eight-qubit angle** | **Mean ± SD** | **18.67 ± 1.15** | **60.00 ± 0.00** | **68.00 ± 0.00** | **0.36033 ± 0.00526** |
| Five-qubit amplitude | 42 | 20 (10) | 58 (29) | 68 (34) | 0.36353 |
| Five-qubit amplitude | 123 | 20 (10) | 58 (29) | 68 (34) | 0.36550 |
| Five-qubit amplitude | 2026 | 20 (10) | 58 (29) | 68 (34) | 0.36491 |
| **Five-qubit amplitude** | **Mean ± SD** | **20.00 ± 0.00** | **58.00 ± 0.00** | **68.00 ± 0.00** | **0.36465 ± 0.00101** |

## Paired ranking effects

Positive MRR or recall differences favor the amplitude adapter. Rank counts pool 150 observations across the same 50 queries and three seeds. One query changes a single seed's Recall@K by two percentage points.

| Split | Amplitude compared with | Improved / worsened / tied | Δ R@1 / R@5 / R@10 (pp) | Δ MRR |
| --- | --- | ---: | ---: | ---: |
| Validation | Classical residual | 13 / 6 / 131 | +2.00 / 0.00 / 0.00 | +0.00914 |
| Validation | Eight-qubit angle | 16 / 10 / 124 | +1.33 / −0.67 / 0.00 | +0.00937 |
| Test follow-up | Classical residual | 6 / 10 / 134 | 0.00 / −2.00 / 0.00 | −0.00162 |
| Test follow-up | Eight-qubit angle | 11 / 13 / 126 | +1.33 / −2.00 / 0.00 | +0.00431 |

The test gain in MRR over the angle arm came with fewer top-five hits and more worsened than improved ranks. MRR weights changes near rank one more heavily. The amplitude arm lost one top-five hit per seed relative to the classical adapter and reached the same top-one count. These results establish a useful simulation cost difference and mixed retrieval effects. The same-route follow-up cannot establish an encoding advantage or independent-route transfer. [Validation paired query ranks](amplitude-results/val_paired_queries.csv) · [Test paired query ranks](amplitude-results/test_paired_queries.csv)

## Simulator cost

Times are on one ARM64 CPU thread with PyTorch 2.11.0 and exact expectations. Each inference measurement is a 50-descriptor mixer forward, including encoding and readout, after 10 warmups and over 51 timed repeats. The table gives the median of the three per-seed medians. Training time is the median summed epoch time across seeds and includes backward, optimizer, and validation. Eight-qubit training times come from the original run logs. Mixer forward times for both architectures were measured in the follow-up.

| Circuit | State size | Median 50-descriptor mixer forward | Median 50-epoch training and validation |
| --- | ---: | ---: | ---: |
| Eight-qubit angle, four rounds | 256 amplitudes | 8.433 ms | 8.359 s |
| Five-qubit amplitude, two layers | 32 amplitudes | 0.676 ms | 1.441 s |
| Five-qubit amplitude, four layers | 32 amplitudes | 1.177 ms | 2.510 s |

The selected amplitude mixer was about **12.5× faster** at batch forward simulation. This ratio reflects the smaller state, fewer trainable layers, different gates, and direct simulator state initialization. It excludes hardware state preparation and measurement shots. [Raw timing runs](amplitude-results/simulator_runtime.csv)

## Reproduction

Use the existing CosPlace-32 train, validation, and test caches. If the historical `best.pt` and `history.json` files are missing, recreate them with the original report commands and set `amp_archive` to that runs directory. If those commands produce different file hashes on your platform, pass `--archive` with the matching original-experiment export directory for a fresh local replication. Use a fresh output directory for the new run. [Original cache and checkpoint commands](README.md#reproduction)

```bash
python -m pip install -e .
export OMP_NUM_THREADS=1
amp_dataset=data/GardensPointWalking
amp_cache=artifacts/gardens-point-cosplace32
amp_archive=artifacts/cosplace32-comparison
amp_runs=artifacts/cosplace32-amplitude-reproduction/runs
amp_results=artifacts/cosplace32-amplitude-reproduction/results

for amp_depth in 2 4; do
  for amp_seed in 42 123 2026; do
    vpr-baseline train-adapter --dataset-root "$amp_dataset" --cache-dir "$amp_cache" \
      --adapter residual --transform amplitude32 --circuit-depth "$amp_depth" \
      --seed "$amp_seed" --alpha 0.1 --epochs 50 --patience 50 --batch-size 16 \
      --learning-rate 0.001 --margin 0.2 --negative-window 5 \
      --output-dir "$amp_runs/amplitude-d$amp_depth-s$amp_seed"
  done
done

for amp_stage in validation test; do
  python experiments/cosplace32-residual/compare_amplitude.py --stage "$amp_stage" \
    --dataset-root "$amp_dataset" --cache-dir "$amp_cache" --archived-runs "$amp_archive" \
    --amplitude-runs "$amp_runs" --results-dir "$amp_results"
done

COSPLACE_CHECKPOINT=checkpoints/resnet18_512_cosplace.pth \
  COSPLACE32_CHECKPOINT=checkpoints/resnet18_32_cosplace.pth python -m unittest discover -s tests -v
```

[Train ranks](amplitude-results/train_ranks.csv) · [Validation ranks](amplitude-results/val_ranks.csv) · [Test ranks](amplitude-results/test_ranks.csv) · [Validation summary CSV](amplitude-results/val_summary.csv) · [Test summary CSV](amplitude-results/test_summary.csv)
