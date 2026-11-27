# Stage 3.3 · Cross-route transfer and quantum representations

**The Gardens Point gain for the trainable PQC did not transfer to Corridor.** Its mean MRR difference from frozen CosPlace changed from **+0.02685** on Gardens Point validation to **−0.00360** on the independent route, with a Corridor 95% interval of **[−0.01893, +0.00989]**. Learned and frozen circuits produced almost the same four-dimensional geometry on shared inputs. The results give no basis for increasing circuit depth or qubit count to improve validation metrics.

## Route audit and fixed protocol

Gardens Point Walking was the only local route at intake. The local day-right and night-right traversals cover the same campus route. The existing train and validation subsets use frames 000–079 and 090–139, respectively. The other Gardens Point traverse in the public release covers the same campus route. The separate South Bank Bicycle archive was checked against the publisher's MD5. It contained 400 numbered JPGs in each traversal and no correspondence file. That audit supplied no verified South Bank relevance labels. [QUT route descriptions](https://open.qcr.ai/dataset/day-night-lateral/) · [QUT dataset archive](https://zenodo.org/records/4590133)

The independent evaluation used **VPR-Bench Corridor**, a low-resolution indoor route with lateral viewpoint change. We used its complete 111-query, 111-reference set and the publisher's 549 positive pairs. The pinned label payload was inspected without executing pickle objects. All 111 query lists matched the published rule of ±2 frames, clipped at the route boundaries. All 224 downloaded files matched their Git blob hashes at the pinned revision. Gardens Point uses one same-frame positive per query, so raw scores across datasets have different label tolerances and gallery sizes. [Pinned Corridor files and attribution](https://github.com/MubarizZaffar/VPR-Bench/tree/77ad30f3684476717188c67d7f3f66be19f832af/datasets/corridor) · [VPR-Bench protocol](https://doi.org/10.1007/s11263-021-01469-5) · [Original Corridor study](https://doi.org/10.1177/0278364913490323)

| Dataset and role | Route | Queries | Gallery | Labeled pairs |
| --- | --- | ---: | ---: | ---: |
| Gardens Point training | Campus, night queries and day gallery | 80 | 80 | 80 |
| Gardens Point validation | Same campus route and traversals | 50 | 50 | 50 |
| Corridor transfer | Indoor lateral traverse | 111 | 111 | 549 |

The two-layer, four-qubit architecture and all controls were fixed before Corridor retrieval. The five Stage 3.2 arms used λ=0.50, the strongest observed trainable-PQC setting from that stage. The legacy 64→4 Residual MLP kept its established ReLU, output bias, and λ=0.10. All six learned models used seeds 42, 123, 2026, 7, and 31415, with the same 50 epochs, Adam at 0.001, batch size 16, margin 0.2, and five-frame exclusion. The earliest lexicographic best Gardens Point validation Recall@1/5/10 selected the checkpoint. For comparable timing, all 30 runs replayed training in isolated CPU processes with mixer logging disabled. The selected tensors and epochs matched all 25 Stage 3.2 reference checkpoints and the three archived legacy checkpoints exactly. The Corridor cache used the same frozen CosPlace weights and preprocessing. The held-out Gardens Point test manifests, labels, and cache were never opened by the stage scripts.

## Retrieval and transfer

MRR is the mean reciprocal rank of the first positive in the complete gallery. Values for adapted models are mean ± sample SD over five seeds. Recall entries below are percentage means. The baseline is deterministic.

| Model | Train MRR | Gardens val MRR | Gardens val R@1 / 5 / 10 | Corridor MRR | Corridor R@1 / 5 / 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen CosPlace | 0.61242 | 0.55626 | 30.0 / 92.0 / 94.0 | 0.71570 | 59.46 / 90.09 / 95.50 |
| Residual MLP | 0.64904 ± 0.01784 | 0.56456 ± 0.01533 | 32.0 / 88.0 / 94.4 | 0.72237 ± 0.00988 | 60.36 / 90.09 / 94.59 |
| Trainable PQC | 0.64347 ± 0.01530 | 0.58311 ± 0.00669 | 35.2 / 91.2 / 94.0 | 0.71209 ± 0.00822 | 58.56 / 89.91 / 94.95 |
| Frozen PQC | 0.64699 ± 0.02223 | 0.58323 ± 0.00672 | 35.2 / 91.2 / 94.0 | 0.70681 ± 0.01186 | 57.30 / 90.09 / 95.32 |
| PQC without CNOTs | 0.64920 ± 0.01657 | 0.57757 ± 0.00953 | 35.2 / 90.8 / 96.0 | 0.71468 ± 0.00941 | 58.74 / 90.27 / 95.32 |
| Matched classical | 0.67090 ± 0.01843 | 0.58158 ± 0.00792 | 34.4 / 91.6 / 94.4 | 0.71940 ± 0.00585 | 59.28 / 90.45 / 95.50 |
| Identity mixer | 0.67026 ± 0.01997 | 0.58119 ± 0.01529 | 34.4 / 91.6 / 94.8 | 0.70584 ± 0.00860 | 57.12 / 90.99 / 95.14 |

| Trainable PQC minus | Gardens val Δ MRR [95% interval] | Corridor Δ MRR [95% interval] |
| --- | ---: | ---: |
| CosPlace | +0.02685 [+0.00206, +0.05389] | −0.00360 [−0.01893, +0.00989] |
| Residual MLP | +0.01855 [−0.01040, +0.05268] | −0.01028 [−0.03067, +0.00695] |
| Frozen PQC | −0.00012 [−0.01598, +0.01322] | +0.00528 [−0.00761, +0.01811] |
| PQC without CNOTs | +0.00554 [−0.01821, +0.02227] | −0.00259 [−0.02297, +0.01595] |
| Matched classical | +0.00153 [−0.01738, +0.01989] | −0.00731 [−0.02291, +0.00766] |
| Identity mixer | +0.00193 [−0.02544, +0.02628] | +0.00625 [−0.01044, +0.02241] |

The paired intervals use 20,000 draws for each fixed route. Each draw resamples matched seed rows and contiguous five-frame query blocks. Query blocks are shared among the sampled seeds within a draw and weighted by query count when the last block is shorter. The exported ten-frame intervals give the same interpretation for these comparisons. The intervals are descriptive, unadjusted, and conditional on the fixed galleries and checkpoints. Every Corridor MRR interval against CosPlace included zero, including the legacy MLP's `+0.00668 [−0.01150, +0.02379]` and the matched surrogate's `+0.00370 [−0.00842, +0.01456]`. [Transfer figure](results/transfer.svg) · [Paired intervals](results/paired_effects.csv)

On the training frames, the PQC and matched classical gains over CosPlace were +0.03105 and +0.05848. Their raw train-minus-Gardens-validation MRR gaps were 0.06036 and 0.08932. The CosPlace baseline already had a 0.05616 gap. Subtracting that baseline gap leaves 0.00419 for the PQC and 0.03316 for the surrogate. Train-to-validation gaps therefore reflect both the underlying segment difficulty and possible model fitting. The PQC's baseline-relative lift fell by 0.03046 on Corridor compared with Gardens validation. All six adapters had lower mean baseline-relative lifts on Corridor. One transfer route allows a test of transfer to that environment. It cannot estimate variability across independent routes or distinguish a general domain shift from overfitting to Gardens Point. [Split and training curves](results/split_gaps.csv) · [Loss histories](results/learning_curves.csv)

## Four-dimensional mixer representation

Readout statistics pool the query and gallery on each split, then summarize across the five fitted seeds. Effective rank is the exponentiated entropy of the centered covariance eigenvalues. Linear centered kernel alignment (CKA) compares matched images using centered Gram matrices. Native CKA includes each model's own input projection. Shared-input CKA evaluates every mixer at exactly the projected inputs to the trainable PQC for that seed. Thus the shared-input comparison isolates the mixer function from differences in projection or training dynamics. [Linear CKA reference](https://proceedings.mlr.press/v97/kornblith19a.html)

| Mixer | Gardens readout rank | Corridor readout rank | Gardens native / shared CKA with PQC | Corridor native / shared CKA with PQC |
| --- | ---: | ---: | ---: | ---: |
| Trainable PQC | 1.392 | 1.235 | 1.000 / 1.00000 | 1.000 / 1.00000 |
| Frozen PQC | 1.453 | 1.322 | 0.722 / 0.99932 | 0.749 / 0.99962 |
| PQC without CNOTs | 1.676 | 1.919 | 0.512 / 0.95236 | 0.380 / 0.95156 |
| Matched classical | 1.453 | 1.329 | 0.426 / 0.94587 | 0.176 / 0.96468 |
| Identity mixer | 1.645 | 1.750 | 0.392 / 0.94982 | 0.214 / 0.96488 |
| Legacy MLP bottleneck | 1.672 | 1.818 | 0.288 / 0.94982 | 0.214 / 0.96488 |

Native four-dimensional outputs differ among models. On identical input features, the learned and frozen PQC geometries nearly coincide and the classical geometries are strongly aligned with them. Linear CKA describes geometry and can remain high when individual feature values or local derivatives differ.

The four trainable PQC output coordinates had mean within-run SDs of **0.126, 0.080, 0.090, 0.094** on Gardens validation and **0.060, 0.044, 0.046, 0.051** on Corridor. The first principal component carried **85.6%** and **92.7%** of variance, with total covariance trace **0.04759** and **0.01347** respectively. These outputs vary across images and the observed variation is concentrated near one axis. A readout-only probe subtracts the four-dimensional training mean and applies existing cosine retrieval with no fitting. Its trainable PQC MRR was **0.1483** on Gardens validation and **0.1723** on Corridor, compared with **0.1510** and **0.1788** for the surrogate. The alternative transformations preserve at least comparable standalone retrieval signal in this probe, which measures one fixed cosine decoder. [Output distributions and covariance](results/readout_wires.csv) · [Probe and CKA by seed](results/runs.csv)

| Mixer, shared Gardens inputs | Jacobian singular values, mean of within-seed medians | Off-diagonal squared energy | RMS gain for ±0.1 probes |
| --- | --- | ---: | ---: |
| Trainable PQC | 4.174 / 2.198 / 0.761 / 0.251 | 53.7% | 2.335 |
| Frozen PQC | 4.205 / 2.165 / 0.740 / 0.238 | 53.8% | 2.339 |
| PQC without CNOTs | 3.126 / 3.113 / 3.060 / 2.942 | 0.0% | 2.988 |
| Matched classical | 1.049 / 0.619 / 0.301 / 0.120 | 80.0% | 0.635 |
| Identity mixer | 1.000 / 1.000 / 1.000 / 1.000 | 0.0% | 1.000 |

Jacobians differentiate the four outputs with respect to the four projected inputs, excluding the learned projections and the residual skip. The ±0.01 and ±0.1 sensitivity probes perturb each input coordinate in both directions and divide RMS output displacement by the step. The CNOTs change cross-coordinate coupling and the singular spectrum. The matched classical matrix also couples coordinates and offers similar shared-input geometry with a different gain. On Corridor the trainable PQC's shared-input median spectrum averaged **3.910 / 2.098 / 0.828 / 0.344**. Local sensitivity and low sample covariance rank can coexist because the Jacobian probes directions the fitted projections may rarely visit. The observed coupling did not yield a reliable retrieval gain. [Native and shared Jacobian distributions](results/jacobians.csv)

## 512-dimensional residual geometry

The scaled correction is `λΔ(x)`. We measured the cosine of its direction with the original descriptor, its orthogonal component, and the displacement of the normalized output. Pairwise Pearson correlation uses the off-diagonal cosine similarities among distinct image rows. CKA compares the adapted descriptors with the original CosPlace outputs. Correction coherence is the norm of the mean unit correction direction, with one indicating identical directions.

| Model on Corridor | Scaled correction norm | Correction cosine to original | Direction coherence | Descriptor displacement | Output-to-CosPlace CKA | Pairwise cosine Pearson |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual MLP | 0.6125 | −0.0218 | 0.9980 | 0.5479 | 0.99934 | 0.99731 |
| Trainable PQC | 0.2483 | −0.0886 | 0.9982 | 0.2446 | 0.99924 | 0.99653 |
| Frozen PQC | 0.2167 | −0.1055 | 0.9953 | 0.2161 | 0.99943 | 0.99825 |
| PQC without CNOTs | 0.2366 | −0.0954 | 0.9923 | 0.2347 | 0.99857 | 0.99676 |
| Matched classical | 0.1384 | −0.0978 | 0.9571 | 0.1385 | 0.99913 | 0.99845 |
| Identity mixer | 0.2221 | −0.1368 | 0.9909 | 0.2223 | 0.99892 | 0.99757 |

For the PQC, mean effective rank of the adapted 512-dimensional descriptor was **34.63** on Gardens validation and **44.65** on Corridor, close to **34.84** and **44.71** for CosPlace. Its mean scaled correction was 0.2103 on Gardens validation and 0.2483 on Corridor, with orthogonal norms 0.2094 and 0.2468. Direction coherence was 0.9926 and 0.9982. The corrections move individual descriptors substantially while preserving most pairwise geometry. Much of that correction points in a common direction.

The trainable PQC raised mean positive and eligible-negative cosine by +0.01109 and +0.01415 on Gardens validation, and +0.00632 and +0.00828 on Corridor. Its positive-minus-negative mean gap thus declined slightly on both, even though some top ranks improved. Across the five seeds it improved **36** and worsened **31** first-positive ranks on Gardens validation. On Corridor it improved **45** and worsened **58**. Counts are repeated query–seed observations. The paired query exports include changes in reciprocal rank and best-positive minus hardest-eligible-negative score. Small ranking changes within a largely preserved descriptor geometry can explain the mixed scores. The data provide no evidence of more transferable discrimination from the PQC. [Relative correction and descriptor metrics](results/runs.csv) · [Per-query effects](results/queries.csv) · [PQC versus each control](results/pqc_paired_queries.csv)

## Computational efficiency

The profile used macOS ARM64, PyTorch 2.11.0, CPU float32, and one PyTorch thread. Training wall time includes the 50 epochs, validation, and checkpoint/history writing. Each inference measurement used 20 warmups and 101 repeats. The table gives the median across per-seed medians, in milliseconds. Full retrieval transforms the 50 queries and 50 gallery descriptors and sorts each complete cosine ranking. Timings start from cached CosPlace descriptors. RSS is the high-water mark of one fresh process per arm over its full workload, including the runtime and caches. The CSV includes per-seed latency p95 and initial process RSS.

| Model | Trainable classical / quantum | Train (s) | Single adapter (ms) | 50-image mixer (ms) | 50×50 retrieval (ms) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CosPlace cache | 0 / 0 | — | — | — | 0.101 | 278.6 |
| Residual MLP | 35,652 / 0 | 0.252 | 0.047 | — | 0.297 | 294.0 |
| Trainable PQC | 35,140 / 16 | 1.323 | 0.408 | 0.447 | 1.174 | 300.8 |
| Frozen PQC | 35,140 / 0 | 0.823 | 0.430 | 0.443 | 1.181 | 299.2 |
| PQC without CNOTs | 35,140 / 16 | 1.280 | 0.419 | 0.421 | 1.161 | 302.4 |
| Matched classical | 35,156 / 0 | 0.280 | 0.063 | 0.016 | 0.314 | 294.7 |
| Identity mixer | 35,140 / 0 | 0.242 | 0.049 | 0.002 | 0.279 | 288.1 |

The parameter-matched PQC took about **4.7×** the training time, **3.7×** the full retrieval time, and **28×** the isolated mixer time of the surrogate. The frozen arm retains all 16 fixed rotation parameters and the simulation forward cost. These costs apply to ideal local statevector simulation and the measured pipeline. [Raw profiling runs](results/efficiency.csv)

## Scientific decision

1. **Transfer:** The Quantum Residual adapter was below CosPlace, the matched surrogate, and the legacy MLP on the independent Corridor route. All corresponding paired intervals span zero. Better generalization remains unproven.
2. **Representation:** The PQC has a nontrivial and anisotropic local map. Training the angles changed little of its shared-input feature geometry relative to a frozen circuit. The native outputs depend substantially on the learned projections.
3. **Entanglement:** Removing the CNOT chain removes cross-coordinate derivatives in this four-wire circuit. The retrieval difference reverses sign between Gardens and Corridor and is unresolved within both intervals.
4. **Information:** Readouts vary and contain some retrieval signal. Their dominant covariance direction, modest readout-only MRR, and high alignment with controls indicate substantial redundancy for this task.
5. **Next architecture decision:** Keep four qubits and two layers. Replicate frozen configurations on more independent routes before attributing retrieval gains to PQC expressivity. Increasing qubit count or depth solely to improve Gardens Point validation metrics is unsupported by these results.

## Reproduction

Run from the repository root with the existing Gardens Point train and validation caches and the official CosPlace checkpoint. Fetch the pinned, approximately 2 MB Corridor subset. Keep images in the ignored `data/` directory and retain the upstream dataset attribution.

```bash
python -m pip install -e '.[diagnostics]'
export OMP_NUM_THREADS=1
COSPLACE_CHECKPOINT=checkpoints/resnet18_512_cosplace.pth python -m unittest discover -s tests -v

corridor_url=https://raw.githubusercontent.com/MubarizZaffar/VPR-Bench/77ad30f3684476717188c67d7f3f66be19f832af/datasets/corridor
mkdir -p data/VPRBench-corridor/{query,ref}
for role in query ref; do
  curl -fsSL --parallel --parallel-max 8 \
    "$corridor_url/$role/[0000000-0000110].jpg" -o "data/VPRBench-corridor/$role/#1.jpg"
done
curl -fsSL "$corridor_url/ground_truth_new.npy" -o data/VPRBench-corridor/ground_truth_new.npy
curl -fsSL "$corridor_url/ReadMe.txt" -o data/VPRBench-corridor/ReadMe.txt

python experiments/quantum-stage-3-3/prepare_corridor.py \
  --dataset-root data/VPRBench-corridor --cache-dir artifacts/vprbench-corridor \
  --checkpoint checkpoints/resnet18_512_cosplace.pth
python experiments/quantum-stage-3-3/profile_study.py \
  --dataset-root data/GardensPointWalking --cache-dir artifacts/gardens-point \
  --output-dir artifacts/quantum-stage-3-3-replay
python experiments/quantum-stage-3-3/analyze.py \
  --dataset-root data/GardensPointWalking --cache-dir artifacts/gardens-point \
  --corridor-root data/VPRBench-corridor --corridor-cache artifacts/vprbench-corridor \
  --profile-dir artifacts/quantum-stage-3-3-replay --results-dir artifacts/quantum-stage-3-3-replay-results \
  --stage-32-dir artifacts/quantum-stage-3-2-full
python experiments/quantum-stage-3-3/plot_transfer.py \
  artifacts/quantum-stage-3-3-replay-results/paired_effects.csv \
  artifacts/quantum-stage-3-3-replay-results/transfer.svg
```

Omit `--stage-32-dir` if the earlier source checkpoints are unavailable. The stage still evaluates the fixed rereuns. The [route inventory](results/route_inventory.json) records cache hashes, label provenance, and settings. The [summary](results/summary.csv) gives sample SDs across seeds, and [archive checks](results/archived_checks.csv) records the exact checkpoint comparisons.
