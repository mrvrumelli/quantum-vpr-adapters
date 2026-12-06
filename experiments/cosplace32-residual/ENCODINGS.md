# Matched five-qubit Angle and Amplitude comparison

**The seven-round Angle design improved Recall@1 and MRR over eight-qubit Angle on Gardens Point validation and Corridor. Both metrics declined on the Gardens Point test follow-up.** Compared with Amplitude, the new Angle design had higher MRR on Corridor and lower MRR on both Gardens Point splits. The archived eight-qubit Angle arm already encodes all 32 components. This comparison tests complete designs with different loading schedules and circuit costs.

## Fixed input and circuits

All three arms receive the same frozen, L2-normalized native CosPlace-32 vector in descriptor order. All use `L2Normalize(z + 0.1 × Linear(readout))` with the same bias-enabled `Linear(32,32)` head. The head initialization matches bit-for-bit by seed for all three models. Five-qubit Angle and Amplitude also share the same initial trainable angles by seed. The circuit uses little-endian wire order, with wire 0 in the least significant basis bit.

- **Eight-qubit Angle (`quantum32`).** The archived branch starts at `|0⟩⁸` and uses four rounds. Round `r` applies data `RY(πz[8r+i])` on wire `i`, then trainable `RZ → RY` on each wire, then the sequential chain `0→1, 1→2, …, 6→7`. It reads 8 Z singles and 24 lexicographic ZZ pairs, omitting pairs separated by four wires. [Original circuit report](README.md)
- **Five-qubit Amplitude (`amplitude32`).** The archived selected branch has two trainable layers. In simulation it directly initializes statevector index `i` with `z[i]/||z||₂`, keeping its sign. Each trainable layer applies `RZ → RY` per wire and the chain `0→1, 1→2, 2→3, 3→4`. The readout is 16 Z-type and 16 X-type expectations. For each axis it gives the five singles, ten lexicographic pairs, and the five-wire parity. Hardware input preparation would require a separate circuit and cost. [Amplitude selection and preparation](AMPLITUDE.md)
- **Five-qubit Angle (`angle32`).** Starting at `|0⟩⁵`, the first six rounds each apply data `RY(πz[5r+i])` to the five wires. Between consecutive rounds, each wire receives fixed `RZ(π/4)`, followed by the same four-CNOT chain. The state carries forward through all seven rounds. Round seven applies `RY(πz[30])` and `RY(πz[31])` to wires 0 and 1, corresponding to components 31 and 32. The two shared trainable layers follow the seventh round. Measurement occurs after both layers, using exactly the Amplitude readout. The scaling is the archived fixed factor π, so the encoder uses no fitted statistics.

The gate-trace test checks all 32 data rotations and their ordered wires, the two gates in the final partial round, all 30 fixed RZ rotations, and six input interleavers. A second test compares inputs with identical summed angles per wire and finds different prepared states. The archived Amplitude checkpoint still evaluates through `vpr-baseline evaluate --adapter-checkpoint` and reproduced its previous ranks and metrics.

All 62 tests passed with both real CosPlace checkpoints enabled. A fresh training and evaluation pass reproduced the three new checkpoint hashes, all 2,619 exported first-positive ranks, and all 2,619 paired query changes. The test and Corridor commands reject changes to the frozen validation selection.

## Training and evaluation protocol

We reused the two archived arms and trained the three new five-qubit Angle runs at seeds `42`, `123`, and `2026`. Each run used 50 epochs, Adam at `0.001`, batch size 16, cosine triplet margin `0.2`, fixed λ of `0.1`, and the same five-frame exclusion for negatives. Sampled triplet hashes match all three arms within each seed. The earliest best Gardens Point validation tuple `(Recall@1, Recall@5, Recall@10)` selects each checkpoint. Five-qubit Angle used the Amplitude-matched two-layer budget and fixed interleaver throughout. Its selected epochs were **5, 47, and 49**, with nonzero angle changes in both layers for each seed.

Gardens Point training uses 80 night queries and 80 day references at frames 000–079. Validation uses frames 090–139 and the previously evaluated test segment uses frames 150–199, each with 50 queries and 50 references. Positives are same-frame matches. Corridor is a distinct indoor route with **111 queries and 111 references** and the published **549 positive pairs** using the clipped ±2-frame tolerance. It uses a separate native CosPlace-32 cache with the same checkpoint and preprocessing. Both the Gardens Point test follow-up and Corridor evaluations use the frozen validation choices. Retrieval sorts the full gallery by cosine similarity, and MRR is the mean reciprocal rank of the first positive. [Corridor source protocol](../quantum-stage-3-3/README.md#route-audit-and-fixed-protocol) · [Frozen choices](encoding-results/frozen_encoding_comparison.json) · [Training records](encoding-results/training_runs.csv)

## Retrieval results

Each seed row reports percent recall and full-gallery MRR. Mean rows give mean ± sample standard deviation over the three seeds. The CSVs include integer hit counts and first-positive ranks.

### Gardens Point validation

| Model | Seed | Recall@1 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight-qubit Angle | 42 | 22.00 | 64.00 | 84.00 | 0.41116 |
| Eight-qubit Angle | 123 | 22.00 | 64.00 | 84.00 | 0.40776 |
| Eight-qubit Angle | 2026 | 24.00 | 64.00 | 84.00 | 0.41253 |
| **Eight-qubit Angle** | **Mean ± SD** | **22.67 ± 1.15** | **64.00 ± 0.00** | **84.00 ± 0.00** | **0.41048 ± 0.00245** |
| Five-qubit Angle | 42 | 24.00 | 62.00 | 84.00 | 0.41587 |
| Five-qubit Angle | 123 | 26.00 | 62.00 | 82.00 | 0.42425 |
| Five-qubit Angle | 2026 | 24.00 | 64.00 | 82.00 | 0.41273 |
| **Five-qubit Angle** | **Mean ± SD** | **24.67 ± 1.15** | **62.67 ± 1.15** | **82.67 ± 1.15** | **0.41762 ± 0.00596** |
| Five-qubit Amplitude | 42 | 24.00 | 64.00 | 84.00 | 0.41937 |
| Five-qubit Amplitude | 123 | 24.00 | 64.00 | 84.00 | 0.41937 |
| Five-qubit Amplitude | 2026 | 24.00 | 62.00 | 84.00 | 0.42081 |
| **Five-qubit Amplitude** | **Mean ± SD** | **24.00 ± 0.00** | **63.33 ± 1.15** | **84.00 ± 0.00** | **0.41985 ± 0.00083** |

[Scores and counts](encoding-results/val_scores.csv) · [Ranks for every query](encoding-results/val_ranks.csv) · [Paired per-seed effects](encoding-results/val_paired_summary.csv) · [Paired per-query effects](encoding-results/val_paired_queries.csv)

### Gardens Point test follow-up

| Model | Seed | Recall@1 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight-qubit Angle | 42 | 20.00 | 60.00 | 68.00 | 0.36628 |
| Eight-qubit Angle | 123 | 18.00 | 60.00 | 68.00 | 0.35629 |
| Eight-qubit Angle | 2026 | 18.00 | 60.00 | 68.00 | 0.35844 |
| **Eight-qubit Angle** | **Mean ± SD** | **18.67 ± 1.15** | **60.00 ± 0.00** | **68.00 ± 0.00** | **0.36033 ± 0.00526** |
| Five-qubit Angle | 42 | 18.00 | 60.00 | 68.00 | 0.35632 |
| Five-qubit Angle | 123 | 18.00 | 58.00 | 68.00 | 0.35258 |
| Five-qubit Angle | 2026 | 18.00 | 58.00 | 68.00 | 0.35065 |
| **Five-qubit Angle** | **Mean ± SD** | **18.00 ± 0.00** | **58.67 ± 1.15** | **68.00 ± 0.00** | **0.35318 ± 0.00288** |
| Five-qubit Amplitude | 42 | 20.00 | 58.00 | 68.00 | 0.36353 |
| Five-qubit Amplitude | 123 | 20.00 | 58.00 | 68.00 | 0.36550 |
| Five-qubit Amplitude | 2026 | 20.00 | 58.00 | 68.00 | 0.36491 |
| **Five-qubit Amplitude** | **Mean ± SD** | **20.00 ± 0.00** | **58.00 ± 0.00** | **68.00 ± 0.00** | **0.36465 ± 0.00101** |

[Scores and counts](encoding-results/test_scores.csv) · [Ranks for every query](encoding-results/test_ranks.csv) · [Paired per-seed effects](encoding-results/test_paired_summary.csv) · [Paired per-query effects](encoding-results/test_paired_queries.csv)

### Corridor held-out route

| Model | Seed | Recall@1 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight-qubit Angle | 42 | 37.84 | 68.47 | 81.08 | 0.52117 |
| Eight-qubit Angle | 123 | 38.74 | 68.47 | 81.08 | 0.52656 |
| Eight-qubit Angle | 2026 | 37.84 | 68.47 | 81.08 | 0.51851 |
| **Eight-qubit Angle** | **Mean ± SD** | **38.14 ± 0.52** | **68.47 ± 0.00** | **81.08 ± 0.00** | **0.52208 ± 0.00410** |
| Five-qubit Angle | 42 | 39.64 | 68.47 | 81.08 | 0.53040 |
| Five-qubit Angle | 123 | 39.64 | 69.37 | 81.08 | 0.53124 |
| Five-qubit Angle | 2026 | 42.34 | 71.17 | 81.98 | 0.54560 |
| **Five-qubit Angle** | **Mean ± SD** | **40.54 ± 1.56** | **69.67 ± 1.38** | **81.38 ± 0.52** | **0.53575 ± 0.00855** |
| Five-qubit Amplitude | 42 | 37.84 | 68.47 | 81.08 | 0.51983 |
| Five-qubit Amplitude | 123 | 37.84 | 68.47 | 81.08 | 0.52001 |
| Five-qubit Amplitude | 2026 | 37.84 | 68.47 | 81.08 | 0.51989 |
| **Five-qubit Amplitude** | **Mean ± SD** | **37.84 ± 0.00** | **68.47 ± 0.00** | **81.08 ± 0.00** | **0.51991 ± 0.00009** |

[Scores and counts](encoding-results/corridor_scores.csv) · [Ranks for every query](encoding-results/corridor_ranks.csv) · [Paired per-seed effects](encoding-results/corridor_paired_summary.csv) · [Paired per-query effects](encoding-results/corridor_paired_queries.csv)

## Paired differences

Deltas subtract the control score from the first model. Rank counts pool the same queries across seeds.

| Split | Model − control | Δ R@1 / R@5 / R@10 (pp) | Δ MRR | Improved / worsened / tied |
| --- | --- | ---: | ---: | ---: |
| Gardens val | Five-qubit Angle − Eight-qubit Angle | +2.00 / -1.33 / -1.33 | +0.00713 | 13 / 21 / 116 |
| Gardens val | Five-qubit Angle − Five-qubit Amplitude | +0.67 / -0.67 / -1.33 | -0.00223 | 7 / 19 / 124 |
| Gardens val | Five-qubit Amplitude − Eight-qubit Angle | +1.33 / -0.67 / +0.00 | +0.00937 | 16 / 10 / 124 |
| Gardens test | Five-qubit Angle − Eight-qubit Angle | -0.67 / -1.33 / +0.00 | -0.00715 | 16 / 27 / 107 |
| Gardens test | Five-qubit Angle − Five-qubit Amplitude | -2.00 / +0.67 / +0.00 | -0.01146 | 18 / 31 / 101 |
| Gardens test | Five-qubit Amplitude − Eight-qubit Angle | +1.33 / -2.00 / +0.00 | +0.00431 | 11 / 13 / 126 |
| Corridor | Five-qubit Angle − Eight-qubit Angle | +2.40 / +1.20 / +0.30 | +0.01367 | 55 / 32 / 246 |
| Corridor | Five-qubit Angle − Five-qubit Amplitude | +2.70 / +1.20 / +0.30 | +0.01584 | 54 / 35 / 244 |
| Corridor | Five-qubit Amplitude − Eight-qubit Angle | -0.30 / +0.00 / +0.00 | -0.00217 | 36 / 29 / 268 |

Relative to archived Angle, five-qubit Angle gained **2.00 points Recall@1 and 0.00713 MRR** on Gardens Point validation. On the Gardens Point test follow-up it lost **0.67 points and 0.00715 MRR**. On Corridor it gained **2.40 points and 0.01367 MRR**. With both Angle designs already loading all 32 components, these outcomes cannot be attributed to an increase in input coverage.

Against Amplitude, five-qubit Angle gained **0.67 points Recall@1** on Gardens Point validation while losing **0.00223 MRR**, and lost **2.00 points Recall@1 and 0.01146 MRR** on the test follow-up. On Corridor it gained **2.70 points Recall@1 and 0.01584 MRR**. The different route, gallery size, and label tolerance support within-route comparisons. These measurements cover one independent transfer route. [Training ranks and scores](encoding-results/train_scores.csv)

## Circuit and simulator cost

All circuits ran on the same eager PyTorch 2.11 statevector backend, on one ARM64 CPU thread with exact expectations. No compiler or hardware transpilation was applied. Depth below is **block-scheduled logical depth before readout**. Single-wire rotations in a scheduled block count in parallel, and the sequential CNOT chain counts one layer per gate. For the Amplitude arm, direct simulator state initialization supplies the input state. Its depth and runtime exclude hardware state preparation and measurement.

| Model | Qubits | Data rounds | Trainable layers | Classical / quantum trainable | Two-qubit gates | Logical depth | 50-descriptor forward | 50 training + val epochs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight-qubit Angle | 8 | 4 | 4 | 1,056 / 64 | 28 | 40 | 7.995 ms | 8.359 s |
| Five-qubit Angle | 5 | 7 | 2 | 1,056 / 20 | 32 | 49 | 2.138 ms | 2.320 s |
| Five-qubit Amplitude | 5 | Direct initialization | 2 | 1,056 / 20 | 8 | 12 | 0.686 ms | 1.441 s |

Forward times are medians of the three per-seed medians, measured together using 50 validation descriptors, 10 warmups, and 51 timed forwards. Epoch times are summed per run and then summarized by median across seeds. The historical arms' training times come from their original one-thread logs. Five-qubit Angle uses 24 more CNOTs and about **3.1×** the measured mixer time of matched Amplitude. It runs faster in this simulator than archived Angle despite a greater logical depth. It evolves 32 amplitudes per image, compared with 256 for the archived circuit. [Gate and parameter counts](encoding-results/circuit_resources.csv) · [Raw timings](encoding-results/simulator_runtime.csv)

## Reproduction

Use the prepared Gardens Point and Corridor datasets and the existing CosPlace-32 Gardens Point cache. Reuse the archived Angle and Amplitude runs. Their original reports include commands to rebuild the caches and checkpoints. If you recreate their exports, provide the matching directories with `--angle-archive` and `--archive`. [Archived Angle commands](README.md#reproduction) · [Archived Amplitude commands](AMPLITUDE.md#reproduction) · [Corridor asset commands](../quantum-stage-3-3/README.md#reproduction)

```bash
python -m pip install -e .
export OMP_NUM_THREADS=1
encoding_dataset=data/GardensPointWalking
encoding_cache=artifacts/gardens-point-cosplace32
encoding_runs=artifacts/cosplace32-encoding-reproduction/runs
encoding_results=artifacts/cosplace32-encoding-reproduction/results

python experiments/quantum-stage-3-3/prepare_corridor.py \
  --dataset-root data/VPRBench-corridor --cache-dir artifacts/vprbench-corridor-cosplace32 \
  --checkpoint checkpoints/resnet18_32_cosplace.pth --descriptor-dim 32

for encoding_seed in 42 123 2026; do
  vpr-baseline train-adapter --dataset-root "$encoding_dataset" --cache-dir "$encoding_cache" \
    --adapter residual --transform angle32 --circuit-depth 2 --seed "$encoding_seed" \
    --alpha 0.1 --epochs 50 --patience 50 --batch-size 16 --learning-rate 0.001 \
    --margin 0.2 --negative-window 5 --output-dir "$encoding_runs/angle5-s$encoding_seed"
done

for encoding_stage in validation test corridor; do
  python experiments/cosplace32-residual/compare_encodings.py --stage "$encoding_stage" \
    --dataset-root "$encoding_dataset" --cache-dir "$encoding_cache" \
    --archived-angle-runs artifacts/cosplace32-comparison --amplitude-runs artifacts/cosplace32-amplitude \
    --angle-runs "$encoding_runs" --results-dir "$encoding_results"
done

COSPLACE_CHECKPOINT=checkpoints/resnet18_512_cosplace.pth \
  COSPLACE32_CHECKPOINT=checkpoints/resnet18_32_cosplace.pth python -m unittest discover -s tests -v
```
