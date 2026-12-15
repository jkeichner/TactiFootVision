Model: claude-opus-5-5

# Approach C (`joint`), round 3: lines only, one small network, one fit

Round 1's report is `REPORT_round1.md` and round 2's is `REPORT_round2.md`. This file is the current report.

## Result first

**Declared candidate: `E-r18s2w640`**, run and scored from the clean commit 187a901 (`run.json` and `seeds.json` carry it without `-dirty`).
- **Network:** round 2's r18s2w640, unchanged (ResNet-18, output stride 2, input 640 × 360, 20.5 GMAC). No keypoint network.
- **Solver, two additions.** Both act only on frames without a previous matrix (a single image, the first frame of a view):
  - the three best distinct template cameras are refined, instead of one;
  - a symmetric fit handles views along the pitch.
- **The method's own BLAS work runs on one thread** (8 × 8 systems).

**The `feet` numbers lead** (GSR valid, `final`, against B0). Their truth, GSR's `bbox_pitch`, is independent of the line annotations the network trains on, while line accuracy is scored on that same kind of annotation.

| headline | B0 | E-r18s2w640 | paired difference [95%] | verdict |
|---|---|---|---|---|
| **1 AUC5 (`feet`)** | 0.819 [0.793, 0.843] | **0.885** [0.869, 0.898] | +0.066 [+0.045, +0.088] | improves |
| **2 p90, failed = 10 m (`feet`)** | 2.43 m [1.65, 3.44] | **1.14 m** [0.93, 1.39] | −1.29 m [−2.36, −0.51] | improves |
| 3 line accuracy@5, mean of GSR and SN-Calib | 0.473 | 0.680 (GSR 0.869, SN-Calib 0.491) | +0.207 [+0.182, +0.234] | improves |
| 4 D1b jitter p95 (shared triples) | 0.256 m | 0.068 m | −0.187 m [−0.248, −0.126] | improves |
| 5 ms per frame `gpu`, p50 | 96.4 (lowest p50 of 5 runs 96.1) | **6.8** (highest p50 of 5 runs 6.8) | −89.6 | improves (14×) |

- **`cpu` (guardrail):** 104.4 ms p50 against B0's 407.2 ms under the same protocol (`cpu-v2`): 0.26× B0.
- Also on `feet`: success@1 m 0.900, success@2 m 0.969, conditional median 0.435 m.
- **Every guardrail holds:** cost, VRAM, seeds (spread 0.000) and the `causal` track (AUC5 0.884, p90 1.14 m, D3 1.05 m).
- **Verdict (`compare.py`, harness 33b6411): `beats_baseline = True`, by rule (a) and by rule (b).**
  - Rule (a): every quality number improves and cost is at most 1.25 × B0.
  - Rule (b): cost improves and no quality number is worse.
- **Cost** was measured by the orchestrator on an idle machine (`cost_window_r3a.log`), one measurement at a time, at c178691:
  - `gpu` (`gpu-v1`): 6.78 ms p50, background load 0.52.
  - `cpu` (`cpu-v2`): 104.4 ms p50, background load 0.77.
  - Section 4 has the stages. Steady video is what the cost run sees. First frames of a view and every SN-Calib image cost more in the solver (section 7).

## Council round-2 findings: what was done

| # | finding | status | where |
|---|---|---|---|
| 1 | live check of r18s2w640 through the D adapter with its state; live uncached runs on GPU and CPU | **done** | section 9 |
| 2 | evidence files hidden by `.gitignore` | **done** (`git add -f`, b48beba and this commit) | `results/` |
| 3 | cache reader checks only the weights' hash | **done**: also threshold, bin, decoder version, batch, dtype; test | `hbench/methods/joint.py`, `hjoint/infer.py` |
| 4 | label rule read from another worktree | **done**: the two tables frozen under `joint/data/label_rule` with hashes; the index rebuilt from them has the same sha256 (`68a3ed8a…`) | `build_dataset.py --freeze-rule` |
| 5 | `startup_s` timed the unused keypoint model; wrong comment | **done**: start-up loads and times what the method uses (the line network only); comment corrected | `cost_joint.py` |
| 6 | the template path's cost is invisible | **done**: counted and timed | section 7 |
| 7 | r34a not from a clean commit on v2 | **done**: said so | section 10 |
| 8 | previous start can be pushed out; `sigma_px`; `every` path never ages | **done**: `previous` always refined; held matrix ages and is dropped after `max_age` in the skip path (two tests that fail on the old code); the uncertainty stays called a score (E AUROC 0.693, not calibrated) | `hjoint/solver.py`, `joint.py` |
| 9 | `check_cache.py` counted a double failure as a match | **done**: counted apart | section 9 |
| 10 | declared runs from a clean commit | **done**: 187a901 | section 2 |
| 11 | per-camera table as a result file | **done**: `results/by_camera_r3.{md,json}` | section 3 |
| 12 | lead with `feet` | **done** | above |
| – | cost-run readiness (harness e1f6b29) | **done**: merged; `cost_joint.py` writes records under `cost.py`'s own protocol (`cpu-v2` / `gpu-v1`). Smoke-tested on 20 frames through the GPU lock, output deleted | section 2 |

## 1. Method (declared configuration)

1. **Line network r18s2w640.**
   - ResNet-18 with an FPN decoder to stride 2.
   - Input: the frame at 640 × 360, padded to 640 × 368.
   - Output: 20 heatmaps (17 straight SoccerNet classes, 3 circles) at 320 × 184.
   - Size: 20.5 GMAC, 12.0 M parameters.
   - Trained on the v2 index (GSR train; SN-Calib train main-side and along-the-pitch; xG held-out games out), 20 epochs, 0.53 GPU-hours, at clean commit 8997897.
2. **Decoding (decoder version 1):** ridge pixels above 0.2, the best of 3 × 3 cells, sub-cell parabola. The fit keeps probability ≥ 0.3 and at most 24 points per class.
3. **The fit:** one robust Levenberg–Marquardt fit (IRLS, soft-L1 2 px), on line points to `H^T L` and circle points by Sampson distance to `H^T C H`.
   - Starts: the linear solve and its mirror images, and the previous matrix (always refined).
   - Without a previous matrix, also the three lowest-cost templates whose views differ by more than 10 m over the lower frame, out of 1,440 main-camera templates.
   - Then gating at 8 px, and a refit.
4. **Symmetric fallback, only without a previous matrix:** when no fit is valid, each point is fitted to the nearer of its class and its twin under the pitch turned by 180°. The turn is then chosen (section 3).
5. **Rejection and hold:** a fit is rejected when it is singular or mirrored, has more than 5% of its evidence beyond the horizon, or its uncertainty score is above 2 m. The last matrix is then held for up to 50 frames. `final` is B0's smoother.

## 2. Reproduce and measure

```bash
J=/mnt/storage/tactifoot_research/homography_bench/joint
# index (from the frozen label rule) and training (round 2, unchanged):
uv run python experiments/homography_joint/build_dataset.py --workers 4
uv run python experiments/homography_joint/gpu_job.py "train r18s2w640" -- .venv/bin/python \
  experiments/homography_joint/train.py --name r18s2w640 --backbone resnet18 --stride 2 --width 640 --index v2 --epochs 20 --batch 12 --workers 4
# cache (exists; do not rebuild: ptz-J and flowJ5 read it), scoring, seeds, comparison:
for s in valid calib-valid; do
  uv run python experiments/homography_bench/run.py --method E-r18s2w640 --split $s --workers 4
  uv run python experiments/homography_bench/score.py --method E-r18s2w640 --split $s --workers 4; done
uv run python experiments/homography_bench/seeds.py --method E-r18s2w640 --workers 4
uv run python experiments/homography_bench/compare.py B0 E-r18s2w640
```

**The cost runs** (measured by the orchestrator at c178691; results in section 4), from the repo root on this branch:
- `gpu` takes the GPU lock first.
- Each writes `results/E-r18s2w640/cost_{gpu,cpu}.json` under `cost.py`'s protocol (`gpu-v1`, `cpu-v2`), with this method's `line_net` and `solver` stages added.

```bash
uv run python experiments/homography_joint/cost_joint.py --method E-r18s2w640 --device gpu
uv run python experiments/homography_joint/cost_joint.py --method E-r18s2w640 --device cpu
```

Smoke test, 20 frames, one run, on a busy machine (load about 5), output deleted; not a measurement:
- `gpu`: protocol `gpu-v1`, own CPU 1.0 thread, p50 9.6 ms.
- `cpu`: protocol `cpu-v2` (torch 4 / inter-op 1, OpenCV 4, BLAS 1), own CPU 3.2 threads.

Before the method set its own BLAS to one thread, the same `gpu` smoke test kept 11 CPU threads busy and took 57 ms, of which the solver took 53 ms. The fix is the reason for `single_thread_blas`.

## 3. (a) Views along the pitch and from the opposite side

- **The problem (round 2):** behind a goal, the network splits its points about 50/50 between a class and its 180° twin, because the two goals look alike. No consistent fit exists.
- **The symmetric fit** (`_SymmetricProblem`):
  - Each point's residual is the smaller of its distance to its own class's marking and to its twin's.
  - The cost is then equal for H and for `TURN @ H`, so the fit recovers the camera up to the turn.
  - It starts from templates that include cameras behind a goal; one goal suffices, by the symmetry.
  - Tests: synthetic cameras behind a goal, with 30% and 50% of the names swapped.
- **The tie-break between H and its turn:**
  1. **On video, the previous matrix.** A camera cannot turn by 180° between frames.
     - The declared configuration runs the symmetric fit only without a previous matrix: run on every failed frame (`symalways`), it raised GSR D1b from 0.067 to 0.076 m for no other gain.
     - In a held clip, the fit started this way is then carried on by the previous-matrix start, so it stays consistent in time.
  2. **Without one, the evidence votes.** Each point votes, with its probability, for the turn under which its own class is nearer than its twin. It picks the right turn on 72 of the 120 along-the-pitch images where one turn is right and the other is not (60%).
  3. **A tie keeps the fit as found.** The evidence cannot tell; nothing else in the frame is read.
- **Opposite-side views stay unsolved, by design.** A reverse-angle view of one half looks like the main view of the other half, and the network names it consistently as such. The standard fit succeeds with the main-side camera, so neither the symmetric fit nor the turn runs. The prior (main views are far more common) keeps the main-side answer.
  - Turning would have been right on 16 of those 49 images. Telling them apart takes context the method does not read.

**SN-Calib valid line accuracy@5 by camera position** (`results/by_camera_r3.md`; camera position from the oracle fit to the labels):

| camera | view | images | oracle | B0 | J-joint (r34a + keypoints) | D-r18s2w640 (round 2) | **E-r18s2w640** |
|---|---|---|---|---|---|---|---|
| along | 4 | 17 | 0.735 | 0.000 | 0.000 | 0.000 | 0.063 |
| along | 5-6 | 79 | 0.734 | 0.020 | 0.023 | 0.013 | 0.113 |
| along | 7+ | 103 | 0.715 | 0.000 | 0.000 | 0.000 | 0.178 |
| main | 4 | 110 | 0.781 | 0.085 | 0.448 | 0.462 | **0.518** |
| main | 5-6 | 342 | 0.809 | 0.301 | 0.691 | 0.667 | **0.693** |
| main | 7+ | 1,695 | 0.858 | 0.688 | 0.839 | 0.833 | 0.836 |
| opposite | 4 / 5-6 / 7+ | 10 / 31 / 8 | 0.64 to 0.76 | 0 | 0 | 0 | 0.002 to 0.017 |
| unsolved by the labels | 4 / 5-6 / 7+ | 197 / 126 / 44 | 0 | 0.004 / 0.033 / 0.249 | 0.049 / 0.123 / 0.290 | 0.021 / 0.108 / 0.291 | 0.073 / 0.228 / 0.424 |

- **Along-the-pitch views** go from 0 to 0.06–0.18.
- **Where the rest is lost:** with the better of the two turns, they would reach 0.230. The remaining gap to the oracle's 0.72 is the symmetric fit's precision on these noisy, half-contradictory points, not the turn.

## 4. Cost (`compare.py B0 E-r18s2w640`)

- **Measurement:** the orchestrator ran `cost_joint.py` at c178691 on an idle machine, one measurement at a time (`cost_window_r3a.log`).
- **Frames:** 500 from SNGS-027, -049 and -079 after 50 warm-up frames, batch 1, 5 runs. Each figure comes from the median run; "p50 range" is the lowest to highest p50 of the 5 runs.
- **B0:**
  - `cpu`: remeasured in the same window under the same protocol (`cpu-v2`).
  - `gpu`: its `gpu-v1` record of 2026-11-14, accepted by hand by the harness thread.

| | B0 `gpu` (`gpu-v1`) | **E `gpu` (`gpu-v1`)** | B0 `cpu` (`cpu-v2`) | **E `cpu` (`cpu-v2`)** |
|---|---|---|---|---|
| p50 per frame | 96.4 ms | **6.8 ms** | 407.2 ms | **104.4 ms** |
| p95 per frame | 205.9 ms | 10.0 ms | 513.8 ms | 111.6 ms |
| mean per frame | 110.8 ms | 7.7 ms | 419.5 ms | 104.9 ms |
| p50 range over 5 runs | 96.1 to 97.1 | 6.7 to 6.8 | 405.8 to 415.7 | 103.6 to 119.2 |
| stage means: keypoint network | 12.9 | 0 (not loaded) | 332.8 | 0 |
| line masks / **line network** (upload, resize, network, decoding) | 20.8 (CPU) | **3.0** | 10.4 | **99.5** |
| chamfer fit / **joint solver** | 76.8 (CPU) | **4.5** | 76.0 | **5.1** |
| RANSAC / smoothing / other | 0.19 / 0.03 / 0.08 | 0 / 0.03 / 0.17 | 0.21 / 0.03 / 0.07 | 0 / 0.03 / 0.25 |
| peak VRAM reserved | 0.42 GB | 0.23 GB | – | – |
| own CPU threads (process CPU / wall) | – | 1.0 | – | 3.5 |
| background load (max) | accepted by hand | 0.52 | – | 0.77 |
| start-up (loading what the method uses) | 0.65 s | 0.84 s | – | 0.75 s |
| weights | 129 MB | 48 MB | 129 MB | 48 MB |

| cost guardrail | limit | E | holds |
|---|---|---|---|
| `gpu` p50 | ≤ 96.4 ms (B0) | 6.8 ms | yes |
| `cpu` p50 | ≤ 1.25 × B0 = 509 ms | 104.4 ms | yes |
| VRAM | ≤ 6 GB | 0.23 GB | yes |
| headline 5: `gpu` improves | highest candidate p50 below B0's lowest, and ≤ 0.8 × B0 | 6.8 < 96.1 | improves |

**Verdict: `beats_baseline = True`** (`guardrails_hold`, `rule_a` and `rule_b` all true; nothing failed, nothing missing).

## 5. (b) Frames with few lines

- **Cheapest first: more points per class or a lower threshold.** Screened on SN-Calib valid:
  - 48 points per class: 0.471 vs 0.469, no gain.
  - Probability down to 0.2: 0.442, a loss.
- **SNGS-035, round 2's worst clip** (AUC5 0.839 against B0's 0.894):
  - The failures were its first 29 frames. They show only the centre circle, the halfway line and the far touchline, and there is no previous matrix yet.
  - That set determines the camera (unit test), and from frame 29 on the fit holds it starting from the previous matrix.
  - The failing step was the start: the best single template led to a wrong minimum.
- **Fix: refine the three best templates whose views differ.**
  - SNGS-035 is solved from frame 0: AUC5 0.912, valid share 1.00.
  - On SN-Calib main-side views with 4 classes: 0.462 → 0.518. With 5 to 6 classes: 0.667 → 0.693.
  - Both are now **at or above J-joint with its keypoint model** (0.448 / 0.691): the keypoint network is no longer needed for weak views.
  - Five templates instead of three: +0.004 on SN-Calib, not taken.
- **Not done: point classes in the same network.** Line crossings are functions of the lines the fit already uses, penalty spots are not annotated in SoccerNet's data, and the weak-view gap that motivated them is closed.

## 6. (c) The solver's time

- **Profile of steady video** (900 frames of the three cost clips, cProfile):
  - About 2.5 refinements per frame: the previous matrix, the best of the linear starts, and the gating refit.
  - Each refinement runs about 6 LM iterations. Each iteration is one batched forward-difference Jacobian (9 matrices) and one trial step.
  - Residual evaluation is about 70% of the time, mostly `einsum`.
  - The template path runs only without a previous matrix (0.5% of GSR frames).
- **Tried:** skip the other starts when the previous matrix's fit has ≥ 90% inliers. Refinements fell from 2.47 to only 2.23 per frame, because the network's noise rarely leaves 90% of points within 3 px. Reverted: not cheap enough to keep.
- **Not done:** an analytic Jacobian (it would halve the residual evaluations) and fewer iterations (needs a check of accuracy).

## 7. Cost of the template and symmetric paths (finding 6)

`template_calls.py E-r18s2w640` (`results/template_calls_E-r18s2w640.json`, at 8945abf, the declared configuration before the one-thread BLAS setting). It runs the method as a scoring run does. Counts are exact; times are single-threaded at a 1-minute load of about 5, so indicative only.

| | GSR valid (43,500 frames) | SN-Calib valid (3,212 images) |
|---|---|---|
| frames where the template start ran | 206 (0.47%): frame 0 of each clip, and stretches after a held matrix was dropped in SNGS-029, -037, -080, -084 | every image (3,212) |
| frames where the symmetric fallback ran | 141 (0.32%) | 943 (29%) |
| `solve` per frame / image: p50 / p95 / p99 / max | 3.4 / 6.9 / 10.5 / 170 ms | 39 / 191 / 227 / 307 ms |
| one template search (cost of the 1,440 templates, choice of 3; refinements not included): p50 / p95 / p99 | 5.7 / 39 / 102 ms | 28 / 83 / 100 ms |
| one symmetric fit (search, refinement, checks): p50 / p95 / p99 | 7.9 / 52 / 125 ms | 98 / 144 / 164 ms |

- **At cuts** (the 20 C5 pairs), the held matrix of the first clip is a start, so a template ran after the cut in only 3 pairs.
- **The cost run (500 frames of steady video) sees none of this beyond frame 0 of each clip.**
  - Its p95 will hide it.
  - On single images the solver is the larger cost: about 40 ms median, about 200 ms p95 on one thread, against the network's 3 ms (GPU).

## 8. Ablations

GSR valid and SN-Calib valid, `final`. Each row turns one thing off in the declared configuration. The ablation rows ran at 8945abf; the declared row ran at 187a901 and has the same numbers.

| row | AUC5 | p90 m | GSR acc@5 | D1b p95 m | valid | gross | SN acc@5 | view 4 | view 5-6 | view 7+ | worst @10 | SN avail. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 0.819 | 2.428 | 0.661 | 0.264 | 0.986 | 0.012 | 0.285 | 0.030 | 0.188 | 0.636 | 0.046 | 0.842 |
| J-joint (round 1: r34a + keypoints) | 0.883 | 1.162 | 0.866 | 0.094 | 1.000 | 0.002 | 0.463 | 0.176 | 0.439 | 0.776 | 0.197 | 0.780 |
| D-r18s2w640 (round 2 declared) | 0.883 | 1.147 | 0.869 | 0.067 | 0.997 | 0.001 | 0.451 | 0.163 | 0.420 | 0.770 | 0.186 | 0.764 |
| **E-r18s2w640 (declared)** | **0.885** | **1.143** | **0.869** | **0.067** | 0.999 | 0.001 | **0.491** | 0.217 | 0.471 | 0.785 | 0.243 | 0.893 |
| symmetric fallback also with a previous matrix (`symalways`) | 0.885 | 1.143 | 0.869 | 0.076 | 1.000 | 0.001 | 0.491 | 0.217 | 0.471 | 0.785 | 0.243 | 0.893 |
| no symmetric fallback (`nosym`) | 0.885 | 1.143 | 0.869 | 0.067 | 0.999 | 0.001 | 0.467 | 0.195 | 0.435 | 0.770 | 0.220 | 0.770 |
| one template (`t1`) | 0.883 | 1.147 | 0.869 | 0.067 | 0.997 | 0.001 | 0.469 | 0.180 | 0.446 | 0.782 | 0.205 | 0.870 |
| no gating | 0.883 | 1.151 | 0.866 | 0.095 | 1.000 | 0.001 | 0.481 | 0.212 | 0.458 | 0.772 | 0.242 | 0.879 |
| no previous-matrix start | 0.838 | 1.900 | 0.804 | 1.010 | 0.999 | 0.010 | 0.491 | 0.217 | 0.471 | 0.785 | 0.243 | 0.893 |
| no template start | 0.884 | 1.144 | 0.868 | 0.068 | 0.999 | 0.001 | 0.482 | 0.206 | 0.456 | 0.783 | 0.230 | 0.890 |
| no uncertainty rejection | 0.885 | 1.143 | 0.869 | 0.068 | 0.999 | 0.001 | 0.493 | 0.226 | 0.470 | 0.785 | 0.253 | 0.932 |
| no orientation test | 0.884 | 1.144 | 0.868 | 0.068 | 0.999 | 0.001 | 0.493 | 0.224 | 0.471 | 0.785 | 0.252 | 0.898 |

- **The two round-3 changes give +0.040 on SN-Calib together:**
  - symmetric fallback +0.024;
  - three templates +0.022;
  - both also lift the worst view @10 from 0.186 to 0.243.
- **On GSR they leave everything equal** except AUC5 +0.002 and p90 −0.004 m.
- **Gating and the previous-matrix start remain essential.**
- **Uncertainty rejection and the orientation test are within ±0.002 on SN-Calib.** Without the rejection, availability rises (0.932) and D1b rises by 0.001 m. Both are kept, for the reasons in round 2.
- **SN-Calib accuracy summed as SoccerNet reports it falls to 0.644** (D: 0.665), while the mean of views rises. The symmetric fallback now emits a matrix on along-the-pitch images, many of them partly wrong, and the summed count weighs those false positives more.

## 9. Checks (findings 1, 9, 10)

**Live, uncached runs** (`check_live.py`, `results/live_check_E-r18s2w640.json`, at 8945abf):
- Setup: the adapter with its state, `runner.run_frames` as in a scoring run, on 5 GSR valid clips (SNGS-035 and four seeded: 025, 031, 034, 083). The line network ran live on the decoded frames.

| clip | AUC5 cached / GPU live / CPU live | p90 m cached / GPU / CPU | GPU live = cached | CPU live vs cached: pitch gap median / p99 / max | frames failed (one side / both) |
|---|---|---|---|---|---|
| SNGS-035 | 0.9120 / 0.9120 / 0.9120 | 0.761 / 0.761 / 0.759 | 750 / 750 identical | 0.006 / 0.149 / 0.254 m | 0 / 0 |
| SNGS-025 | 0.8805 / 0.8805 / 0.8806 | 0.958 / 0.958 / 0.958 | 750 / 750 | 0.002 / 0.085 / 0.190 m | 0 / 0 |
| SNGS-031 | 0.8688 / 0.8688 / 0.8688 | 1.060 / 1.060 / 1.057 | 750 / 750 | 0.002 / 0.111 / 0.723 m | 0 / 0 |
| SNGS-034 | 0.8765 / 0.8765 / 0.8766 | 0.896 / 0.896 / 0.897 | 750 / 750 | 0.003 / 0.093 / 0.215 m | 0 / 0 |
| SNGS-083 | 0.9261 / 0.9261 / 0.9261 | 0.624 / 0.624 / 0.624 | 750 / 750 | 0.002 / 0.092 / 0.144 m | 0 / 0 |

- **Single frames** (`check_cache.py --tag r18s2w640 --method E-r18s2w640`, 50 frames, the method's settings, no state; `results/check_cache_r18s2w640_E-r18s2w640.json`):
  - GPU live = cache: identical points and matrices.
  - CPU (float32 instead of fp16): the kept point sets differ near the 0.3 threshold, by at most 0.136 in probability. The matrices differ by median 0.003 m, max 0.36 m.
  - 4 frames fail on both sides; they are counted as such, not as matches.
- **Stated tolerance:** the GPU path is exact. The CPU path changes clip AUC5 by at most 0.0001 and p90 by at most 0.003 m; single matrices move by up to 0.72 m on a rare frame (p99 at most 0.15 m).
- **Clean commit:** the declared runs carry 187a901 without `-dirty`. The first rerun at 8945abf was stamped `-dirty` on `valid`, because scoring overwrote tracked result files; the declared method's results were untracked before the clean rerun (187a901).

## 10. Accuracy against size (round 2, unchanged), and a correction

The size curve is in `REPORT_round2.md`, section 3. Correction for finding 7:
- Five networks were trained at the clean commit 8997897 on the v2 index: r18s4w640, r18s2w640, r34s4w640, r18s4w960 and r34s2w960.
- **r34a was not.** It is round 1's network, trained on the v1 index (no xG exclusion, no along-the-pitch views) from code that was uncommitted then and committed unchanged in c0418b2.
- The cost of the two smallest networks (`D-r18s4w640` and `D-r18s2w640`) was measured in round 2 under the capped protocol: 6.9 / 69.7 ms and 6.7 / 104 ms (`gpu` / `cpu`).

## 11. (d) Path into the package (plan only; no `src/` change)

- **`src/tactifoot_vision/pitch/`:**
  - `pitch.py` gains the 20 SoccerNet markings: line or circle per class, the left/right and 180° twin maps (today `hjoint/classes.py`).
  - A new `pitch/fit.py` holds the joint fit (today `hjoint/solver.py`, numpy only):
    - the evidence type, `solve`, the template bank, the symmetric fallback;
    - the rejection rules and the score;
    - `single_thread_blas` at the estimator's construction.
  - `HomographyEstimator` takes a line-evidence source: per clip it carries the previous matrix, the hold (`max_age`) and the template start when there is no previous matrix; with no line model it behaves as today.
  - The chamfer `LineRefiner` and the keypoint path stay for one release as alternatives, then go: this method replaces both.
- **`src/tactifoot_vision/models/`:**
  - A new backend kind `lines` (`ModelType.LINES`), registered in `MODELS` like `yolo_pose`.
  - Contents: the ResNet + FPN line network with its `NetSpec` saved in the checkpoint, the resize and padding, and the decoder (versioned).
  - API: `load_model("lines", "models/pitch_lines_r18s2w640.pt")` returns per-class points.
- **`models/`:** `pitch_lines_r18s2w640.pt` with a manifest in the format of `pitch_yolo11m_pose.pt.json`: training index, hash, config, commit, GPU-hours, the decoder version.
- **Training:**
  - A label builder in `src/tactifoot_vision/data/soccernet.py`: GSR line annotations (key frames, interpolated frames at half weight) and SN-Calib images. The view rule and the xG exclusion become code, reading frozen tables shipped as data.
  - The target renderer and the focal loss go into the `lines` backend's `train`, so `tv.train` trains it like the other models. The CLI follows from the core signatures (ADR 0001).
- **Pipeline:** `Pipeline` passes the frame to the estimator (as with `refine_with_lines` today). `smooth_homographies` stays the `final` post-process (ADR 0002). The `ptz-J` and `flowJ5` variants, which build on these points and this fit, plug in at the same place.
- **Tests:** the solver's synthetic tests move to `tests/pitch/`. The network's live-vs-cache check becomes a `model`-marked test.

## 12. Where it still loses, and what is open

- **Cost on single images:** steady video costs 6.8 ms `gpu` / 104 ms `cpu`, but single images cost more in the solver (section 7): about 40 ms median and 190 ms p95 on one thread.
- **Along-the-pitch views:** 0.06–0.18 against the oracle's 0.72.
  - The symmetric fit is imprecise on half-contradictory points; even the better of the two turns reaches only 0.230.
  - The vote picks the right turn 60% of the time.
  - Next steps: more along-the-pitch training data, or one class per goal-independent marking with the goal decided once per clip.
- **Opposite-side views:** unsolved by design (section 3).
- **GSR clips worse than B0** by more than 0.005 AUC5:
  - SNGS-036: −0.027. Line accuracy is better there; the `feet` truth agrees less.
  - SNGS-056: −0.007.
- **Jitter:** D1b 0.067 m. The sibling variants on these points (`ptz-J`, `flowJ5`) report about 0.04 m.
- **Solver time on single images:** an analytic Jacobian and a cheaper symmetric start would cut it.

## 13. GPU-hour ledger (`joint/gpu_ledger.jsonl`)

| round | GPU seconds |
|---|---|
| round 1 (r34a training, caches) | 6,182 |
| round 2 (five networks, caches, checks) | 13,968 |
| round 3: live checks on 5 clips (two runs, the second after the configuration changed) | 147 |
| round 3: cache-vs-live checks | 72 |
| round 3: cost smoke tests (20 frames, outputs deleted) | 11 |
| **total** | **20,381 s = 5.66 GPU-hours** of 30, plus about 6 unrecorded minutes before round 2's power-off |

No training in round 3: the r18s2w640 weights and cache are unchanged.
