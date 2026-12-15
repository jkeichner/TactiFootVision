Model: claude-opus-5-5

# Approach C (`joint`): learned per-class line evidence and one joint fit

## Result first

- On quality, the declared configuration `J-joint` beats B0 by the rule in `METRICS.md` (rule a). All four quality headline numbers improve, with the 95% paired intervals excluding 0, and every quality guardrail holds.
  - AUC5: 0.883 vs 0.819.
  - p90: 1.16 m vs 2.43 m.
  - Line accuracy@5: 0.665 vs 0.473.
  - D1b p95: 0.082 m vs 0.258 m (on the shared triples).
- **Cost is pending.** Following the orchestrator's rule of 2026-11-14, no timed cost run was made on the overloaded machine (1-minute load 9 to 70). The cost run commands are ready (see "Reproduce").
- The win is therefore conditional on two cost checks:
  - G1 `gpu` p50 at most 1.25 x B0 (120 ms) for rule (a), and the `gpu` guardrail at most 96.4 ms.
  - The `cpu` guardrail: at most 1.25 x B0's 277 ms = 346 ms.
- The `cpu` guardrail is the real risk. The line network is a ResNet-34 at 960 x 544, and on 4 CPU threads it may well take 150 to 250 ms on top of the keypoint network's 192 ms. If it fails, the next step is a smaller line network (see "Next").
- **Evaluator note, reported and not fixed:** `hbench/compare.py:259` counts a missing cost file as passing (`cost_ok = not (cost_b and cost_c) or ...`). The cost guardrails are only checked when the file exists. So the printed `beats_baseline: True` is provisional until `cost_gpu.json` and `cost_cpu.json` exist for `J-joint`.

## Branch, commits, reproduce

- Branch `research/homography-joint` (the GPU workstation), on `research/homography-bench` (0411d78). Not pushed.
- Commits: c0418b2 (solver, network, training, oracle methods), 839e3d6 (candidate and ablation methods, light cached scoring, faster LM), f5d61d8 (format), and the commit carrying this report.
- Code:
  - `experiments/homography_joint/hjoint/` (`classes`, `solver`, `evidence`, `net`, `linedata`, `infer`, `points`, `gpu`, `paths`, `synthetic`);
  - scripts beside it (`build_dataset.py`, `train.py`, `gpu_job.py`, `cache_lines.py`, `cost_joint.py`, `ablation.py`);
  - tests in `tests/test_solver.py`;
  - the adapter `experiments/homography_bench/hbench/methods/joint.py`.
- Nothing under `src/` and no frozen file was changed.

Reproduce the declared configuration (from the repo root; GPU steps under the lock via `gpu_job.py`):

```bash
uv run python experiments/homography_joint/build_dataset.py --workers 4           # training index (GSR train + SN-Calib train)
uv run python experiments/homography_joint/gpu_job.py "train r34a" -- \
  .venv/bin/python experiments/homography_joint/train.py --name r34a --epochs 20 --batch 12 --workers 4
cp /mnt/storage/tactifoot_research/homography_bench/joint/runs/r34a/final.pt \
   /mnt/storage/tactifoot_research/homography_bench/joint/weights/r34a.pt
for s in calib-valid valid; do
  uv run python experiments/homography_joint/gpu_job.py "cache $s" -- .venv/bin/python \
    experiments/homography_joint/cache_lines.py --weights /mnt/storage/tactifoot_research/homography_bench/joint/weights/r34a.pt --tag r34a --split $s
done
for s in valid calib-valid; do
  uv run python experiments/homography_bench/run.py --method J-joint --split $s --workers 4
  uv run python experiments/homography_bench/score.py --method J-joint --split $s --workers 4
done
uv run python experiments/homography_bench/compare.py B0 J-joint
# cost, pending a quiet machine (load < 3), GPU lock taken first:
uv run python experiments/homography_joint/cost_joint.py --method J-joint --device gpu
uv run python experiments/homography_joint/cost_joint.py --method J-joint --device cpu
```

`cost_joint.py` runs `cost.py` unchanged and adds two stages to its breakdown: `line_net` (the line network and its decoding) and `solver`.

**Weights:**
- File: `/mnt/storage/tactifoot_research/homography_bench/joint/weights/r34a.pt` (sha256 `f4f6a7b0aedb...`, 89 MB).
- Manifest: `r34a.json` beside it, with the training index path and its sha256 `91a692b9...`, the counts, the config, every epoch's loss and wall time, the GPU seconds and the commit.
- Training index: `/mnt/storage/tactifoot_research/homography_bench/joint/data/index.jsonl` (+ `manifest.json`).
- Cached line points: `joint/cache/r34a/{valid,calib-valid}`.

## The method in 10 lines

1. **Network:** a second small network beside the existing keypoint model.
   - ResNet-34 (ImageNet init) with an FPN decoder back to stride 2.
   - Input: the frame at 960 x 540, padded to 960 x 544.
   - Output: 20 heatmaps (17 straight SoccerNet line classes and 3 circles) at 480 x 272.
   - 22.1 M parameters.
2. **Why a second network rather than one with both heads:** it can be trained and judged without touching the frozen keypoint model or B0's inputs. A merged network is the cost lever for later.
3. **Training:**
   - Data: GSR train (8,550 frames, every 5th on disk; 1,007 key frames at weight 1, interpolated frames at weight 0.5) and SN-Calib train (10,537 images that pitch-keypoints 01's label rule kept: a consistent line fit and a main-side view).
   - Targets: Gaussian ridges rendered from the annotated line points.
   - Loss and schedule: focal loss, 20 epochs, 1.60 GPU-hours.
4. **Decoding:** on the GPU. Ridge pixels above 0.2, the best one per 3 x 3 block, refined to sub-cell precision. The solver keeps probability >= 0.3 and at most 24 points per class.
5. **Solver residuals** (`hjoint/solver.py`), all image distances in 960-px pixels:
   - keypoint reprojection;
   - line-point distance to `H^T L`;
   - circle-point Sampson distance to `H^T C H`.
6. **Solver fit:** Hartley-normalised, multiplicative update. Levenberg-Marquardt by IRLS on a soft-L1 loss (2 px), with a batched forward-difference Jacobian.
7. **Starts:** keypoint RANSAC (as B0); a direct linear solve with every line point on its line plus the keypoints; the previous frame's matrix. The 2 starts with the lowest cost are refined.
8. **Robustness:**
   - Leave-one-class-out linear starts when fewer than 70% of line points fit.
   - A bank of 1,440 main-camera templates when no start is valid.
   - Gating: drop evidence more than 8 px off, then refit.
9. **No keypoints:** four lines, two in each direction (or any line and point mix that fixes 8 degrees of freedom), solve the frame from lines alone. A circle with one or two lines goes through the template start.
10. **Too little evidence:**
    - The fit is rejected when it is singular or mirrored (the orientation test), or when more than 5% of the evidence is beyond its horizon.
    - It is also rejected when its uncertainty is above 2 m. The uncertainty is the fit's covariance propagated to pitch positions over the lower frame.
    - The method then holds the last matrix for up to 50 frames, flagged not fresh, as B0 does.
    - The confidence is `exp(-uncertainty_m)`. `final` is B0's smoother (`hbench/smooth.py`), so `final` equals the shared track.

## De-risking: the oracle (human line labels as evidence)

GSR valid uses every frame's labels (key frames and interpolated ones); SN-Calib valid uses the image's labels. The GSR line accuracy is circular (evidence = truth); `feet` is not.

| row | AUC5 | p90 m | GSR acc@5 | D1b p95 m | SN-Calib acc@5 (views 4 / 5-6 / 7+) |
|---|---|---|---|---|---|
| B0 | 0.819 | 2.428 | 0.661 | 0.264 | 0.285 (0.030 / 0.188 / 0.636) |
| oracle, lines only (`J-oracle-lines`) | 0.873 | 1.447 | 0.877 | 0.068 | 0.587 (0.314 / 0.619 / 0.828) |
| oracle lines + keypoints, kp weight 0.3 (`J-oracle-joint-kpw03`) | 0.870 | 1.367 | 0.821 | 0.123 | 0.433 (0.130 / 0.427 / 0.740) |

- **The ceiling is high.** Even with perfect line evidence, SN-Calib stops near 0.59. The rest of SN-Calib is:
  - behind-the-goal and reverse views no start reaches;
  - label errors (a "right" class among left-box lines, as in images 00032 and 00077);
  - lens distortion against the 5-px threshold.
- **On SN-Calib the keypoints hurt the exact oracle lines,** because the keypoint model is weak there (B0-kp's median line distance is 61 px). That set the keypoint weight to 0.3.
- **PnLCalib reference: not run.** It was optional, and integrating their HRNet would have taken over an hour.

## `compare.py B0 J-joint` (GSR valid + SN-Calib valid, `final`)

| Headline | B0 | J-joint | difference [95% paired] | min effect | verdict |
|---|---|---|---|---|---|
| 1 AUC5 ↑ | 0.819 [0.793, 0.843] | 0.883 [0.867, 0.897] | +0.064 [+0.043, +0.086] | 0.02 | improves |
| 2 p90, failed = 10 m ↓ | 2.428 [1.645, 3.438] | 1.163 [0.954, 1.414] | −1.266 [−2.330, −0.509] | 0.243 | improves |
| 3 line acc@5, mean of GSR and SN-Calib ↑ | 0.473 | 0.665 | +0.192 [+0.168, +0.218] | 0.02 | improves |
| 3a GSR key frames | 0.661 [0.611, 0.710] | 0.866 [0.841, 0.893] | | | |
| 3b SN-Calib, mean of views | 0.285 [0.275, 0.295] | 0.463 [0.445, 0.481] | | | |
| 4 D1b p95 (shared triples) ↓ | 0.258 [0.200, 0.316] | 0.082 [0.059, 0.122] | −0.176 [−0.234, −0.119] | 0.052 | improves |
| 5 ms per frame `gpu`, p50 ↓ | 96.4 | **pending** | | | not measured |

| Guardrail | B0 | J-joint | holds |
|---|---|---|---|
| C1 availability / C1c valid share | 0.995 / 0.986 | 1.000 / 1.000 | yes |
| D1 coverage / F1b speed coverage | 0.987 / 0.985 | 1.000 / 1.000 | yes |
| C2 gross > 10 m | 0.012 | 0.002 | yes |
| C3 beyond horizon (≤ 0.5%) | 0.33% | 0.02% | yes |
| D3 motion lag p90 | 3.92 m | 1.13 m | yes |
| A6 penalty / far third p90 | 2.46 / 5.15 m | 1.03 / 1.55 m | yes |
| A9 visible area IoU | 0.938 | 0.965 | yes |
| H1 worst view, acc@10 | 0.046 | 0.198 | yes |
| F1 speed MAE / F3 > 12 m/s | 1.70 m/s / 0.021 | 1.00 m/s / 0.007 | yes |
| C5 cut recovery, `final` (median / worst) | 0.16 / 9.8 s | 0.16 / 7.24 s | yes |
| C5 cut recovery, `causal` | 0.00 / 9.8 s | 0.00 / 7.16 s | yes |
| `causal` track: AUC5 / p90 / D3 | 0.818 / 2.45 m / 3.81 m | 0.883 / 1.16 m / 1.11 m | yes |
| cost `cpu` ≤ 346 ms; `gpu` ≤ 96.4 ms and VRAM ≤ 6 GB | 277 ms; 96.4 ms, 0.42 GB | **pending** | – |
| seeds (AUC5 spread over 3) | not measured | not measured | – |

- **Both tracks.**
  - `causal`: AUC5 0.883, p90 1.159 m, D1b p95 0.311 m (B0 causal: 0.818, 2.454 m, 1.102 m).
  - The shared track (causal + B0's smoother) is the `final` track here.
- **Per game** (GSR valid has 3 games), AUC5 B0 → J-joint:
  - game 2: 0.843 → 0.865;
  - game 3: 0.812 → 0.893;
  - game 5: 0.803 → 0.889.
- **Per clip:** J-joint is better on 51 of 58 clips and worse by more than 0.005 AUC5 on 2.

**Cost by stage:**

| stage | B0 `gpu` | B0 `cpu` | J-joint |
|---|---|---|---|
| keypoint network | 12.9 ms | 192.4 ms | same network |
| line masks / line network | 20.8 ms (CPU) | 21.4 ms | pending |
| chamfer fit / joint solver | 76.7 ms (CPU) | 77.6 ms | pending |
| total p50 | 96.4 ms | 277.2 ms | pending |

Indicative numbers only, not G1 (taken on the loaded machine):
- Caching the line network over GSR valid took 263 s for 43,500 frames at batch 8, JPEG decoding included: under 6 ms per frame.
- The scoring run of `J-joint` on GSR valid spent 172 s for 60,500 frames on 4 single-threaded, niced workers: about 11 ms of solver per frame.

## SN-Calib valid by view (line accuracy, `final`)

| view (annotated classes) | images | B0 acc@5 | J-joint acc@5 | B0 acc@10 | J-joint acc@10 |
|---|---|---|---|---|---|
| 4 | 334 | 0.030 [0.018, 0.043] | 0.176 [0.141, 0.211] | 0.046 | 0.198 |
| 5 to 6 | 578 | 0.188 [0.165, 0.214] | 0.440 [0.404, 0.477] | 0.246 | 0.478 |
| 7 or more | 1,850 | 0.636 [0.622, 0.650] | 0.775 [0.763, 0.788] | 0.778 | 0.869 |
| mean of views | 2,762 | 0.285 | 0.463 | 0.357 | 0.515 |
| summed (SoccerNet's way) | | 0.488 | 0.671 | 0.601 | 0.751 |

## Ablation (GSR valid and SN-Calib valid, `final`; `python3 experiments/homography_joint/ablation.py ...`)

| row | AUC5 | p90 m | GSR acc@5 | D1b p95 m | C1c | C2 | SN acc@5 | view 4 | view 5-6 | view 7+ | worst @10 | SN avail. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 0.819 | 2.428 | 0.661 | 0.264 | 0.986 | 0.012 | 0.285 | 0.030 | 0.188 | 0.636 | 0.046 | 0.842 |
| B0-kp | 0.675 | 4.695 | 0.339 | 0.622 | 0.938 | 0.008 | 0.122 | 0.005 | 0.046 | 0.317 | 0.015 | 0.842 |
| keypoints only, our solver (`J-kp`) | 0.681 | 4.046 | 0.333 | 0.349 | 0.975 | 0.010 | 0.119 | 0.001 | 0.038 | 0.317 | 0.010 | 0.772 |
| lines only (`J-lines`) | 0.880 | 1.186 | 0.867 | 0.094 | 0.998 | 0.002 | 0.443 | 0.151 | 0.400 | 0.779 | 0.168 | 0.774 |
| **joint (`J-joint`, declared)** | **0.883** | **1.163** | **0.866** | **0.096** | 1.000 | 0.002 | **0.463** | 0.176 | 0.440 | 0.775 | 0.198 | 0.780 |
| joint, keypoint weight 1.0 | 0.880 | 1.177 | 0.842 | 0.113 | 1.000 | 0.003 | 0.451 | 0.164 | 0.427 | 0.760 | 0.186 | 0.781 |
| without gating | 0.879 | 1.187 | 0.846 | 0.146 | 1.000 | 0.003 | 0.434 | 0.145 | 0.402 | 0.755 | 0.184 | 0.785 |
| without leave-one-class-out starts | 0.883 | 1.161 | 0.867 | 0.093 | 1.000 | 0.002 | 0.463 | 0.177 | 0.436 | 0.775 | 0.200 | 0.781 |
| without template start | 0.883 | 1.163 | 0.866 | 0.094 | 1.000 | 0.002 | 0.461 | 0.171 | 0.439 | 0.775 | 0.192 | 0.777 |
| without orientation test | 0.883 | 1.162 | 0.867 | 0.094 | 1.000 | 0.001 | 0.461 | 0.172 | 0.437 | 0.775 | 0.194 | 0.783 |
| without uncertainty rejection | 0.883 | 1.163 | 0.867 | 0.141 | 1.000 | 0.002 | 0.469 | 0.192 | 0.440 | 0.775 | 0.217 | 0.814 |
| without previous-frame start | 0.879 | 1.312 | 0.860 | 0.151 | 1.000 | 0.003 | 0.463 | 0.176 | 0.440 | 0.775 | 0.198 | 0.780 |

**What the ablation shows:**
- **The line network carries the gain.** Lines alone already beat B0 on every headline number. Keypoints add a little: +0.003 AUC5 and +0.020 SN-Calib at weight 0.3. At weight 1.0 they cost line accuracy.
- **Fixes that matter:**
  - Gating: D1b 0.146 → 0.096 m; SN-Calib +0.029.
  - The previous-frame start: p90 1.31 → 1.16 m; D1b 0.151 → 0.096 m.
  - Uncertainty rejection: D1b 0.141 → 0.096 m, by holding instead of emitting a weak fit. It costs 0.006 on SN-Calib, where every emitted image can only gain.
- **Fixes that are neutral on valid:** leave-one-class-out, the template start and the orientation test, all within ±0.002. They stay in the declared configuration, which was fixed before the ablation. They are candidates for removal (fewer tunables).

## GPU-hour ledger (`joint/gpu_ledger.jsonl`)

| run | wall s |
|---|---|
| smoke test (480 images, 1 epoch) | 54 |
| training r34a, 20 epochs (4 segments: yielded 3 times to `GPU_YIELD`, resumed from the epoch checkpoint) | 5,768 |
| line points after epoch 4, SN-Calib valid (development check, while my own training held the lock) | 74 |
| line points r34a, SN-Calib valid + GSR valid | 286 |
| **total** | **6,182 s = 1.72 GPU-hours** (budget 30) |

No timed cost run was made.

## Where it loses to B0, and failure cases

- **GSR valid**, 2 of 58 clips worse by more than 0.005 AUC5:
  - SNGS-036: AUC5 0.879 → 0.844, p90 0.88 → 1.13 m, while its line accuracy rises 0.59 → 0.71. The lines fit better and the `feet` truth (GSR's smoothed `bbox_pitch`) agrees less. Not investigated further.
  - SNGS-056: 0.919 → 0.911.
- **SN-Calib availability** is 0.780 against B0's 0.842: the method refuses more images than B0, though a refused image scores 0 and B0's emitted ones there score close to 0 too. Of the 2,762 truth images:
  - 485 are rejected with evidence beyond the horizon;
  - 94 are undetermined;
  - 28 have no valid fit.
- **What those refused images are:** mostly views along the pitch from behind a goal, and close-ups. Examples: 00002, 00004, 00010, 00025 and 00035 (behind a goal), and 00013 (a close-up near the penalty arc). On these the network mixes left and right classes, because training kept only main-side views. SoccerNet names lines in pitch coordinates, so such a view looks the same as its 180°-rotated twin.
- **Bad emitted fits:** 56 emitted SN-Calib images score 0, e.g. 00050, 00077, 00081, 00083.
- **Cost on the CPU:** see "Result first". It is the open risk.

## Tunables and how each was chosen

| tunable | value | how |
|---|---|---|
| network: ResNet-34 + FPN, stride 2, 960 x 544 input | – | a priori: the cheapest backbone with the receptive field to tell the classes apart; one run |
| epochs 20, batch 12, lr 6e-4, AdamW, cosine | – | a priori, one run (loss flat over the last 3 epochs) |
| target sigma 1 cell; interpolated GSR frames weight 0.5 | – | a priori (the brief's warning on interpolated labels) |
| decode threshold 0.2, 3 x 3 block, min probability 0.3 | – | a priori |
| 24 points per class | – | for speed (the solver took 1.7 s per frame on all points); no accuracy check |
| keypoint weight 0.3 | 0.3 | oracle on SN-Calib valid (0.3 against 1.0); confirmed by `J-joint-kpw1` on both splits |
| loss soft-L1, 2 px | – | a priori; Cauchy gave the same on the oracle |
| gating 8 px; uncertainty 2 m (sigma 1.5 px); front share 0.95 | – | a priori; each ablated on/off, not swept |
| leave-one-out below 0.7; 2 starts refined | – | a priori / speed |
| keypoint thresholds 0.1 / 0.3, RANSAC 2 m, `max_age` 50, B0's smoother | – | as B0 |

## Next, with more time

1. **The cost runs** (`cost_joint.py`, gpu and cpu) on a quiet machine. If `cpu` exceeds 346 ms: a ResNet-18 line network, or a 640-wide input. On the GPU the expected total is about 13 + 5 + 10 ms, i.e. it would also improve cost by rule (b).
2. **Views along the pitch** (the largest remaining SN-Calib gap; the oracle is at 0.587 against 0.463):
   - train on them too;
   - in the solver, also try the class map rotated by 180° (left↔right and top↔bottom swapped) and keep the better fit.
3. **One network with both heads** (keypoints and lines) to drop the YOLO pose model's 13 ms and its square-canvas pass.
4. **Drop the neutral fixes** (leave-one-out, template, orientation) after a re-check, and sweep gate and uncertainty on valid.
5. **Combine with approach A or B:** fit pan, tilt and zoom to the same residuals across frames instead of smoothing matrices. The per-frame jitter is already low (D1b 0.082 m).
6. **The seeds guardrail.** The method's only randomness is the RANSAC start; three `cv2.setRNGSeed` runs would settle it.
