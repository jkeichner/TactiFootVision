Model: claude-opus-5-5

# Approach C (`joint`), round 2: lines only, a small line network, one joint fit

Round 1's report is kept as `REPORT_round1.md`. This file replaces it as the current report.

## Result first

- **Declared candidate: `D-r18s2w640`.**
  - No keypoint network: the frame goes only through the line network. Removing the keypoint model takes out 192 ms on the CPU and 13 ms on the GPU, and the square-canvas pass with them.
  - The line network is ResNet-18, output stride 2, input 640 × 360: 20.5 GMAC, 12.0 M parameters. Round 1's network was 64.4 GMAC.
  - The fit uses lines and circles only. A template-camera start is refined whenever there is no previous matrix.
- **GSR valid and SN-Calib valid, `final` track, against B0** (`compare.py B0 D-r18s2w640`):

  | headline | B0 | D-r18s2w640 |
  |---|---|---|
  | AUC5 | 0.819 | 0.883 |
  | p90 | 2.43 m | 1.15 m |
  | line accuracy@5 | 0.473 | 0.660 |
  | D1b p95 (shared triples) | 0.256 m | 0.068 m |
  | ms per frame `gpu`, p50 | 96.4 | 6.7 |
  | ms per frame `cpu`, p50 (guardrail) | 277 | 104 |

  - All four quality numbers improve, with the paired 95% intervals excluding 0.
  - Cost improves 14× on `gpu`; `cpu` is 0.38× B0. VRAM is 0.23 GB. Seeds spread 0.000. Every guardrail holds.
- **Verdict by `compare.py`: incomplete.** It is incomplete only because of the thread protocol (section 4), not because a number fails.
  - B0's cost records are the harness's `v1` protocol. Ours were measured under capped thread pools (`cpu-capped4` / `gpu-capped1`), so the tool will not compare them.
  - The orchestrator's first, uncapped run of the same configuration (window 1) used `v1`'s settings: 8.6 ms `gpu`, 104 ms `cpu`. Under either protocol, rules (a) and (b) both hold.
  - To close it: accept those window-1 `v1` runs by hand (`accept_cost.py`; their load check failed only on the run's own threads), or remeasure B0 under the capped protocol.
- **Against round 1's `J-joint`** (r34a, keypoints + lines, 64.4 GMAC + YOLO), now a reference row:
  - The same AUC5 (0.883).
  - Better p90 (1.147 vs 1.162 m) and D1b (0.067 vs 0.094 m).
  - Line accuracy a little lower on SN-Calib (0.451 vs 0.463), a little higher on GSR (0.869 vs 0.866).
- **Cost** (orchestrator's runs on an idle machine, 2026-11-15, `cost_joint.py` at 1e38514; section 4):
  - `gpu`: 6.7 ms p50 (line network 2.9, solver 4.5).
  - `cpu`: 104 ms p50 (line network 99.7, solver 4.7).
  - The `cpu` risk of round 1 is gone: no 192 ms keypoint network, and a 3× smaller line network.

## Round-1 council findings: what was done

| # | finding | status | where |
|---|---|---|---|
| 1 | drop the keypoint network; lines-only first-class; close its gap | **done**. Lines-only is the declared family (`D-*`). Gap to `J-joint` on SN-Calib, same r34a network: from −0.022 (`J-lines`) to +0.004 (`D-r34a` 0.467 vs 0.463), by refining a template-camera start whenever there is no previous matrix. With the declared smaller network it is −0.012 | sections 3, 5 |
| 2 | shrink the network; accuracy vs size curve; retrain from a clean commit | **done**. Six points from 12.8 to 64.4 GMAC: ResNet-18/34, stride 2/4, input 640/960. All trained at commit 8997897 (clean) on the v2 index built at aa66bff. Distillation not used (not needed: the small networks are within 0.002 AUC5 of the large) | section 3 |
| 3 | run the network less often (optional) | **done**: `every` = 2, 3, 5 (hold the matrix between computed frames) | section 6 |
| 4 | training set: xG held-out games out | **done**. v2 index drops 2,952 main-side and 308 along-the-pitch SN-Calib train images of those games. Counts in `joint/data/v2/manifest.json` | section 2 |
| 5 | cache vs live: float32, check, manifest | **done** (details below the table) | section 8 |
| 6 | minimal 8 × 9 system rejected | **done**. Rank-8 test, and a test that goes red on the old code (`test_minimal_linear_system_four_lines_two_points_each`) | `hjoint/solver.py` |
| 7 | `needs_frame` false for network lines | **done**. True when the lines come from the network | `hbench/methods/joint.py` |
| 8 | remove the neutral fixes; calibrate the confidence or call it a score | **done**, with two exceptions (details below the table) | section 6 |
| 9 | views along the pitch and behind the goal | **done, negative** (details below the table) | section 7 |
| – | near-duplicate check GSR valid ↔ SN-Calib train | **done**. 290 GSR valid frames (5 per clip) against 16,463 SN-Calib train images, ImageNet ResNet-18 embeddings. Best cosine 0.96. The top 50 pairs are other games (St. Gallen's stadium in GSR, against EPL / La Liga / UCL broadcasts) with similar camera angles. No shared footage seen (`results/near_duplicates.{json,jpg}`) | |
| – | compare.py counts missing cost as passing | harness fixes merged (4908efd, b876427): three-valued verdict, one thread protocol per comparison | section 4 |

Details for the longer rows:

- **5, cache against live.**
  - The cache stores probabilities as float32, at batch 1 (as the live run).
  - Its manifest is written first. `cache_lines.py` refuses to resume into a folder made with other weights or settings, and the adapter checks the weights' hash once per process.
  - `check_cache.py` on 50 frames (25 GSR valid, 25 SN-Calib valid), r34a:
    - cache against a live GPU run: identical points and matrices (difference 0);
    - cache against a live CPU run (float32 instead of fp16): the kept point sets differ near the 0.3 threshold in every frame (largest probability gap 0.23), but the matrices differ by at most 0.050 m on the pitch (median 0.001 m).
  - So the stated tolerance for the CPU path is 0.05 m.
- **8, neutral fixes.**
  - Removed: the leave-one-class-out starts (neutral on r18s4w640: AUC5 0.881 both, SN 0.417 vs 0.419) and the behind-goal templates tried this round (neutral).
  - Kept: the uncertainty rejection. It is not neutral but a trade (section 6).
  - Kept: the orientation test. It is neutral on the D family (±0.001), but it is the only guard against the mirrored solution of a symmetric marking set (unit test) and costs one determinant. It was +0.012 SN-Calib in the lines-only family without the template.
  - `exp(-uncertainty)` is now called a score, not a confidence. E AUROC for e_f > 2 m: 0.693 for D-r18s2w640, against B0's inlier share 0.710. AURC 0.014 vs B0's 0.040. Not calibrated.
- **9, views along the pitch.**
  - 731 along-the-pitch SN-Calib train images were added with their physical labels.
  - On SN-Calib valid's 199 along-the-pitch images the result stays 0.000 to 0.017 (the oracle reaches 0.72).
  - Diagnosis: on those images the network splits its points about 50/50 between the labelled class and its left↔right twin (57% vs 55% of points), the 180° ambiguity of the two goals. The evidence contradicts itself and the fit fails.
  - Trying the class map turned by 180° in the solver is a no-op (identical cost).
  - What would work, not done: a fit with symmetric residuals (each point to the nearer of its class and its twin), then choose between H and its 180° turn by the network's vote. The expected gain is about half the oracle's on 7% of SN-Calib, roughly +0.03 on the SN-Calib mean.

## 1. Method (declared configuration)

1. **Line network:**
   - ResNet-18 (ImageNet init) with an FPN decoder back to stride 2 through the stem's features.
   - Input: the frame resized to 640 × 360, padded to 640 × 368.
   - Output: 20 heatmaps (17 straight SoccerNet classes and 3 circles) at 320 × 184.
   - Size: 20.5 GMAC, 12.0 M parameters.
2. **Training:**
   - The v2 index has 16,866 images. GSR train: 8,550 frames on disk (every 5th), 1,007 key frames at weight 1, interpolated frames at 0.5. SN-Calib train: 7,585 main-side images and 731 along-the-pitch images, xG held-out games out.
   - Focal loss on Gaussian line ridges, 20 epochs, 0.53 GPU-hours, at commit 8997897.
3. **Decoding:** on the GPU, ridge pixels above 0.2, the best per 3 × 3 cells, sub-cell parabola. The solver keeps probability ≥ 0.3 and at most 24 points per class.
4. **Fit:** one robust Levenberg–Marquardt fit (IRLS, soft-L1 2 px).
   - Residuals: line points to `H^T L`, circle points by Sampson distance to `H^T C H`, in pixels of the frame scaled to 960 wide.
   - Starts: the linear solve (every line point on its line; its mirror images when it comes out mirrored), the previous matrix, and the best of 1,440 main-camera templates whenever there is no previous matrix (or no other valid start).
   - Then gating (drop evidence more than 8 px off, refit).
5. **No keypoints at all.** Four lines in two directions solve a frame. A circle and a line or two go through the template start.
6. **Too little evidence:** the frame is rejected when the fit is singular or mirrored, when more than 5% of the evidence is beyond its horizon, or when its uncertainty is above 2 m. It then holds the last matrix up to 50 frames (not fresh). `final` uses B0's smoother.

## 2. Reproduce

```bash
J=/mnt/storage/tactifoot_research/homography_bench/joint
uv run python experiments/homography_joint/build_dataset.py --workers 4                     # v2 index -> $J/data/v2
uv run python experiments/homography_joint/gpu_job.py "train r18s2w640" -- .venv/bin/python \
  experiments/homography_joint/train.py --name r18s2w640 --backbone resnet18 --stride 2 --width 640 \
  --index v2 --epochs 20 --batch 12 --workers 4
cp $J/runs/r18s2w640/final.pt $J/weights/r18s2w640.pt
for s in calib-valid valid; do uv run python experiments/homography_joint/gpu_job.py "cache $s" -- .venv/bin/python \
  experiments/homography_joint/cache_lines.py --weights $J/weights/r18s2w640.pt --tag r18s2w640 --split $s; done
for s in valid calib-valid; do
  uv run python experiments/homography_bench/run.py --method D-r18s2w640 --split $s --workers 4
  uv run python experiments/homography_bench/score.py --method D-r18s2w640 --split $s --workers 4; done
uv run python experiments/homography_bench/seeds.py --method D-r18s2w640 --workers 4
uv run python experiments/homography_bench/compare.py B0 D-r18s2w640
# in the quiet window, GPU lock first:
uv run python experiments/homography_joint/cost_joint.py --method D-r18s2w640 --device gpu
uv run python experiments/homography_joint/cost_joint.py --method D-r18s2w640 --device cpu
```

- **Weights:** `$J/weights/r18s2w640.pt` (sha256 `8bdc510c1c23...`). Its manifest `r18s2w640.json` holds the index path, hash and counts, the arguments, the loss per epoch, the GPU seconds and the commit. The same holds for every network of the curve.
- **Index:** `$J/data/v2/index.jsonl`, sha256 `68a3ed8a...`.
- Run under `nice -n 10`, with the OMP / MKL / OpenBLAS / NUMEXPR thread variables at 1.

## 3. Accuracy against size (lines only, `D-*`; GSR valid and SN-Calib valid, `final`)

| row | network | GMAC | params M | `gpu` ms p50 | `cpu` ms p50 | AUC5 | p90 m | GSR acc@5 | SN acc@5 | D1b p95 m | A6 far third p90 m | A6 penalty p90 m | A9 IoU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | YOLO11m-pose + masks + chamfer | – | – | 96.4 | 277.2 | 0.819 | 2.428 | 0.661 | 0.285 | 0.264 | 5.15 | 2.46 | 0.938 |
| D-r18s4w640 | ResNet-18, stride 4, 640 | 12.8 | 12.0 | 6.9 | 69.7 | 0.881 | 1.154 | 0.852 | 0.442 | 0.075 | 1.57 | 1.05 | 0.963 |
| **D-r18s2w640** | ResNet-18, stride 2, 640 | 20.5 | 12.0 | **6.7** | **104.0** | **0.883** | **1.147** | **0.869** | **0.451** | **0.067** | 1.55 | 1.04 | 0.964 |
| D-r34s4w640 | ResNet-34, stride 4, 640 | 21.5 | 22.1 | – | – | 0.881 | 1.160 | 0.852 | 0.445 | 0.077 | 1.56 | 1.05 | 0.963 |
| D-r18s4w960 | ResNet-18, stride 4, 960 | 28.2 | 12.0 | – | – | 0.879 | 1.169 | 0.859 | 0.426 | 0.090 | 1.56 | 1.06 | 0.962 |
| D-r34s2w960 | ResNet-34, stride 2, 960 | 64.4 | 22.1 | – | – | 0.884 | 1.143 | 0.870 | 0.460 | 0.057 | 1.55 | 1.03 | 0.964 |
| D-r34a | ResNet-34, stride 2, 960, round-1 (v1) index | 64.4 | 22.1 | – | – | 0.881 | 1.211 | 0.868 | 0.467 | 0.083 | 1.58 | 1.04 | 0.964 |

- **The curve is flat on GSR.** From 12.8 to 64.4 GMAC, AUC5 moves within 0.879 to 0.884.
- **The output stride matters more than the backbone or the input size.** Stride 2 lifts GSR line accuracy (+0.017) and SN-Calib (+0.009) and lowers D1b.
- **640 input is as good as 960.** The far third, which a smaller input loses first, is at 1.55 to 1.57 m for every network. 960 at stride 4 is even a little worse.
- **The largest network buys +0.009 SN-Calib** and 0.010 m of D1b at 3× the compute.
- **v1 against v2 index** (same architecture): SN-Calib 0.467 against 0.460, p90 1.211 against 1.143 m. Neither the xG exclusion nor the along-the-pitch views change much.
- GMAC and parameters were counted with `torch.utils.flop_counter` at the network's input size.
- Cost was measured for the two smallest networks only (orchestrator's runs, capped protocol, idle machine).
  - On `gpu` both are about 7 ms: the solver's 4.5 ms dominates.
  - On `cpu` the stride-2 decoder costs 34 ms (69.7 against 104.0 ms).
  - D-r18s4w640 is the cheaper alternative on the CPU, at −0.017 GSR line accuracy and −0.009 SN-Calib.

## 4. `compare.py B0 D-r18s2w640` (valid + calib-valid)

| headline | B0 | D-r18s2w640 | difference [95% paired] | min effect | verdict |
|---|---|---|---|---|---|
| 1 AUC5 ↑ | 0.819 [0.793, 0.843] | 0.883 [0.867, 0.897] | +0.064 [+0.043, +0.086] | 0.020 | improves |
| 2 p90, failed = 10 m ↓ | 2.428 [1.645, 3.438] | 1.147 [0.940, 1.393] | −1.281 [−2.352, −0.507] | 0.243 | improves |
| 3 line acc@5, mean of GSR and SN-Calib ↑ | 0.473 | 0.660 | +0.187 [+0.162, +0.214] | 0.020 | improves |
| 3a GSR key frames | 0.661 | 0.869 [0.843, 0.896] | | | |
| 3b SN-Calib, mean of views | 0.285 | 0.451 [0.433, 0.468] | | | |
| 4 D1b p95, shared triples ↓ | 0.256 | 0.068 | −0.187 [−0.248, −0.126] | 0.051 | improves |
| 5 ms per frame `gpu`, p50 ↓ | 96.4 (lowest p50 of 5 runs 96.1) | 6.7 (highest p50 of 5 runs 6.8) | −89.7 | 20% | improves (highest candidate p50 below B0's lowest; under `v1`: 8.6) |

| guardrail | B0 | D-r18s2w640 | holds |
|---|---|---|---|
| C1 availability / C1c valid share | 0.995 / 0.986 | 0.998 / 0.997 | yes |
| D1 coverage / F1b speed coverage | 0.987 / 0.985 | 0.997 / 0.998 | yes |
| C2 gross > 10 m | 0.012 | 0.001 | yes |
| C3 beyond horizon (≤ 0.5%) | 0.33% | 0.09% | yes |
| D3 motion lag p90 | 3.92 m | 1.04 m | yes |
| A6 penalty / far third p90 | 2.46 / 5.15 m | 1.04 / 1.55 m | yes |
| A9 visible area IoU | 0.938 | 0.964 | yes |
| H1 worst view, acc@10 | 0.046 | 0.186 | yes |
| F1 speed MAE / F3 > 12 m/s | 1.70 m/s / 0.021 | 0.93 m/s / 0.006 | yes |
| C5 cut recovery `final` (median / worst) | 0.16 / 9.8 s | 0.16 / 7.24 s | yes |
| C5 cut recovery `causal` | 0.00 / 9.8 s | 0.00 / 7.16 s | yes |
| `causal` track: AUC5 / p90 / D3 | 0.818 / 2.45 m / 3.81 m | 0.883 / 1.15 m / 1.05 m | yes |
| seeds: AUC5 spread over 3 seeds ≤ 0.005 | – | 0.000 (`results/D-r18s2w640/seeds.json`) | yes |
| cost `cpu` ≤ 1.25 × B0 = 346 ms | 277 ms | 104 ms (highest p50 104.3) | yes (protocol caveat below) |
| cost `gpu` ≤ 96.4 ms; VRAM ≤ 6 GB | 96.4 ms; 0.42 GB | 6.7 ms; 0.23 GB | yes (protocol caveat below) |

**Verdict (`compare.py`, after merging the harness's b876427): `beats_baseline = incomplete`.**
- Quality: all four headline numbers improve, and every quality guardrail and the seeds guardrail hold.
- Cost: `compare.py` refuses to compare cost records measured under different thread protocols.
  - B0's records are `cpu-v1` / `gpu-v1`: `cost.py`'s settings. On `cpu` that is torch and OpenCV at 4, and torch's inter-op pool, OpenMP waiting and OpenBLAS left at their defaults. On `gpu` every CPU pool is at its default.
  - Ours are `cpu-capped4` / `gpu-capped1`: `cost_joint.py` since 1e38514. On `cpu` that is torch and OpenCV at 4, every BLAS pool at 1, torch inter-op 1 and passive OpenMP waiting. On `gpu` every CPU pool is at 1.
  - The JSONs as the orchestrator wrote them carried no protocol label, so the tool first read them as `v1` and printed `True`. I added the label, which is metadata only; the numbers are untouched.
- **The numbers do not depend on the protocol.** The orchestrator's first window measured the same configuration with `cost_joint.py` before 1e38514, which used `v1`'s settings (`cost_window_r2.log`, idle machine, load before 0.9):

| D-r18s2w640 | `v1` (window 1) | capped (window 2) | B0 (`v1`) |
|---|---|---|---|
| `gpu` p50 | 8.6 ms | 6.7 ms | 96.4 ms |
| `cpu` p50 | 104.0 ms | 104.0 ms | 277.2 ms |

- Window 1's `v1` runs failed the load check only by the run's own threads: load 6 to 8 against a nominal 1 or 4. That is the case `accept_cost.py` is for.
- Under either protocol, rule (a) (quality improves, cost ≤ 1.25 × B0) and rule (b) (cost improves, no quality number worse) both hold.
- To close the verdict, one of:
  - accept the window-1 `v1` runs by hand (they were replaced in the worktree; the log keeps their numbers);
  - remeasure them with `cost.py`'s own settings;
  - or remeasure B0 under the capped protocol.

**Cost by stage** (mean ms per frame, median run of 5; 500 frames of SNGS-027, -049, -079 after 50 warm-up; idle machine):

| stage | B0 `gpu` | D-r18s2w640 `gpu` | B0 `cpu` | D-r18s2w640 `cpu` |
|---|---|---|---|---|
| keypoint network (square canvas + YOLO11m-pose 960) | 12.9 | 0 (not called) | 192.4 | 0 |
| line masks / line network (upload, resize, network, decoding) | 20.8 (CPU) | 2.9 | 21.4 | 99.7 |
| chamfer fit / joint solver | 76.7 (CPU) | 4.5 | 77.6 | 4.7 |
| RANSAC | 0.19 | – | 0.22 | – |
| smoothing (whole clip, per frame) | 0.03 | 0.03 | 0.03 | 0.03 |
| other | – | 0.17 | – | 0.24 |
| **p50 per frame** | **96.4** | **6.7** (p95 10.1) | **277.2** | **104.0** (p95 111.2) |
| peak VRAM reserved | 0.42 GB | 0.23 GB (the unused keypoint model included) | – | – |

- `cost.py` loads the keypoint model in every run, so its start-up and VRAM are counted although the lines-only method never calls it.
- The line network itself (48 MB of weights for r18s2w640) loads on the first warm-up frame, outside `startup_s`.
- The solver is now the larger half on the GPU path.

## 5. SN-Calib valid by view (line accuracy, `final`)

| view (annotated classes) | images | B0 @5 | J-joint (r34a + keypoints) @5 | D-r18s2w640 @5 | B0 @10 | D-r18s2w640 @10 |
|---|---|---|---|---|---|---|
| 4 | 334 | 0.030 [0.018, 0.043] | 0.176 [0.140, 0.211] | 0.163 [0.128, 0.200] | 0.046 | 0.186 |
| 5 to 6 | 578 | 0.188 [0.165, 0.214] | 0.439 [0.403, 0.475] | 0.420 [0.385, 0.456] | 0.246 | 0.464 |
| 7 or more | 1,850 | 0.636 [0.622, 0.650] | 0.776 [0.763, 0.788] | 0.770 [0.757, 0.783] | 0.778 | 0.862 |
| mean of views | 2,762 | 0.285 | 0.463 | 0.451 [0.433, 0.468] | 0.357 | 0.504 |
| summed (SoccerNet's way) | | 0.488 | 0.671 | 0.665 | 0.601 | 0.746 |

By camera position (from the oracle fit to the labels; `by_camera.py`), acc@5:

| camera | view | images | oracle | B0 | J-joint | D-r34a | D-r18s2w640 | D-r34s2w960 |
|---|---|---|---|---|---|---|---|---|
| main | 4 | 110 | 0.781 | 0.085 | 0.448 | 0.466 | 0.462 | 0.461 |
| main | 5-6 | 342 | 0.809 | 0.301 | 0.691 | 0.694 | 0.667 | 0.678 |
| main | 7+ | 1,695 | 0.858 | 0.688 | 0.839 | 0.843 | 0.833 | 0.844 |
| along | all | 199 | 0.72 | ≤ 0.02 | ≤ 0.02 | ≤ 0.02 | ≤ 0.01 | ≤ 0.02 |
| opposite | all | 49 | 0.70 | 0 | 0 | 0 | 0 | 0 |
| unsolved by the labels | all | 367 | 0 | 0.004 to 0.249 | 0.05 to 0.29 | 0.05 to 0.29 | 0.02 to 0.29 | 0.04 to 0.29 |

On main-side views, lines alone match keypoints + lines. What is left of the SN-Calib gap to the oracle (0.587) is the along-the-pitch and opposite views (section 7 and finding 9) and images whose labels fit no camera.

## 6. Ablations

Rows (`python3 experiments/homography_joint/ablation.py ROW ...`; `–` = not run on GSR valid):
- `J-kp`: keypoints only, our solver.
- `J-joint` / `J-lines`: round 1's r34a with and without keypoints.
- `L-`: lines only, template only as a fallback.
- `D-`: lines only, template whenever there is no previous matrix (the declared family).
- Suffixes: `-talways` = template on every frame; `-nogate` / `-nounc` / `-noprev` / `-notemplate` / `-noorient` = that fix off; `-everyN` = network and fit on every N-th frame.

| method | AUC5 | p90 m | GSR acc@5 | D1b p95 m | valid | gross | SN acc@5 | view 4 | view 5-6 | view 7+ | worst @10 | SN avail. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| J-kp | 0.681 | 4.046 | 0.333 | 0.349 | 0.975 | 0.010 | 0.119 | 0.001 | 0.038 | 0.317 | 0.010 | 0.772 |
| J-joint | 0.883 | 1.162 | 0.866 | 0.094 | 1.000 | 0.002 | 0.463 | 0.176 | 0.439 | 0.776 | 0.197 | 0.780 |
| J-lines | 0.881 | 1.175 | 0.868 | 0.089 | 0.998 | 0.002 | 0.441 | 0.153 | 0.392 | 0.779 | 0.168 | 0.769 |
| L-r18s4w640 | 0.881 | 1.151 | 0.852 | 0.075 | 0.997 | 0.001 | 0.419 | 0.122 | 0.373 | 0.761 | 0.142 | 0.753 |
| D-r18s4w640 | 0.881 | 1.154 | 0.852 | 0.075 | 0.997 | 0.001 | 0.442 | 0.153 | 0.411 | 0.762 | 0.176 | 0.769 |
| L-r18s4w640-talways | – | – | – | – | – | – | 0.444 | 0.157 | 0.411 | 0.762 | 0.182 | 0.770 |
| D-r18s2w640 | 0.883 | 1.147 | 0.869 | 0.067 | 0.997 | 0.001 | 0.451 | 0.163 | 0.420 | 0.770 | 0.186 | 0.764 |
| D-r18s2w640-nogate | 0.882 | 1.157 | 0.866 | 0.095 | 0.998 | 0.001 | 0.443 | 0.159 | 0.410 | 0.759 | 0.182 | 0.764 |
| D-r18s2w640-nounc | 0.883 | 1.148 | 0.869 | 0.069 | 0.999 | 0.003 | 0.458 | 0.181 | 0.423 | 0.770 | 0.204 | 0.787 |
| D-r18s2w640-noprev | 0.828 | 2.183 | 0.800 | 1.072 | 0.997 | 0.011 | 0.451 | 0.163 | 0.420 | 0.770 | 0.186 | 0.764 |
| D-r18s2w640-notemplate | 0.851 | 1.946 | 0.862 | 0.069 | 0.964 | 0.001 | 0.395 | 0.060 | 0.357 | 0.767 | 0.070 | 0.725 |
| D-r18s2w640-noorient | 0.883 | 1.147 | 0.869 | 0.067 | 0.997 | 0.001 | 0.451 | 0.162 | 0.421 | 0.769 | 0.185 | 0.766 |
| D-r18s2w640-every2 | 0.879 | 1.166 | 0.791 | 0.145 | 0.997 | 0.001 | 0.451 | 0.163 | 0.420 | 0.770 | 0.186 | 0.764 |
| D-r18s2w640-every3 | 0.872 | 1.203 | 0.666 | 0.096 | 0.997 | 0.001 | 0.451 | 0.163 | 0.420 | 0.770 | 0.186 | 0.764 |
| D-r18s4w640-every5 | 0.850 | 1.399 | 0.489 | 0.179 | 0.997 | 0.002 | 0.442 | 0.153 | 0.411 | 0.762 | 0.176 | 0.769 |

What the ablations show (on the declared D-r18s2w640 unless named):
- **The previous-frame start is essential on video.** Without it: p90 1.15 → 2.18 m, D1b 0.067 → 1.07 m.
- **The template start is essential without keypoints.** Without it: p90 1.95 m, valid share 0.964, SN-Calib 0.451 → 0.395.
  - Refining it whenever there is no previous matrix (`D-`) instead of only as a fallback (`L-`): +0.023 SN-Calib on r18s4w640.
  - Refining it on every frame (`L-r18s4w640-talways`) gives the same SN-Calib (0.444) but costs 3.5× solver time on video. So it is not used.
- **Gating:** +0.008 SN-Calib, D1b 0.095 → 0.067 m.
- **Uncertainty rejection** is not neutral, it is a trade.
  - Without it: SN-Calib +0.007 (every emitted image can only gain there), gross errors 0.1% → 0.3%, D1b +0.002 m.
  - It is kept: it is the method's only "too little evidence" rule on video, and with round 1's network it halved D1b (0.141 → 0.096 m).
- **Orientation test:** neutral here (±0.001). Kept, reason under finding 8.
- **Frame skip** (`every` n: the network and the fit on every n-th frame, the matrix held in between): AUC5 −0.004 / −0.011 for n = 2 / 3 (−0.031 for n = 5 on r18s4w640).
  - GSR key-frame line accuracy falls fastest: 0.869 → 0.791 / 0.666.
  - D1b doubles at n = 2 (0.145 m): a held matrix misses the camera's motion and then jumps.
  - Not recommended. A fixed skip trades accuracy for cost almost one to one; motion propagation is `flow`'s subject.

## 7. Where it loses, and failure cases

- **Against J-joint (round 1, with keypoints):** SN-Calib −0.012, mostly weak main-side views (5 to 6 classes: 0.667 vs 0.691). The keypoint model helps a little where few lines are visible.
- **GSR clips worse than B0 by more than 0.005 AUC5:**
  - SNGS-035: 0.894 → 0.839. Valid share 0.92: about 8% of its frames get no matrix, because they show too few lines. J-joint (with keypoints) solves them: 0.908.
  - SNGS-036: −0.027, as in round 1. Its line accuracy is better, but the `feet` truth agrees less.
  - SNGS-056: −0.007.
- **SN-Calib:**
  - along-the-pitch and opposite views fail (finding 9);
  - 367 images whose labels fit no camera score low for every method.

## 8. Reproducibility and hygiene checks

- **Storage after the power-off.** Every weights file was loaded; every cache npz was opened and its frame count compared with the split; the indexes' hashes were checked against their manifests.
  - `r18s4w960`'s GSR valid cache was missing 9 clips; they were recomputed.
  - The interrupted r34s4w640 run left nothing; it was retrained from scratch.
  - Intermediate checkpoints (`last.pt`) of finished runs were deleted.
- **Cache against live:** see finding 5 (`results/check_cache_r34a.json`).
- **Near duplicates:** see the table under "Round-1 council findings" (`results/near_duplicates.{json,jpg}`).
- **Seeds:** spread 0.000 for D-r18s4w640 and D-r18s2w640. The lines-only method has no random step; the keypoint RANSAC is not used.
- **Tests:** `uv run pytest experiments/homography_bench/tests experiments/homography_joint -q` passes. `ruff check` and `ruff format --check` on `experiments` pass.

## 9. GPU-hour ledger (`joint/gpu_ledger.jsonl`)

| item | GPU s |
|---|---|
| **round 1** (r34a training 1.60 h, smoke test, caches) | 6,182 |
| training r18s4w640 | 1,332 |
| training r18s4w960 (two segments; the queue was stopped once) | 2,758 |
| training r34s4w640 (after the power-off, from scratch) | 1,314 |
| training r18s2w640 | 1,901 |
| training r34s2w960 | 4,817 |
| line-point caches of the five networks (calib-valid + valid) | 1,286 |
| r34a re-cached as float32 at batch 1 | 422 |
| near-duplicate check, cache-vs-live check | 139 |
| **round 2 total** | **13,968 s = 3.88 h** |
| **task total** | **5.60 GPU-hours** (cap 30), plus about 6 unrecorded minutes before the power-off (an r18s4w960 cache and the start of r34s4w640) |

## 10. Tunables and how each was chosen

| tunable | value | how |
|---|---|---|
| network: ResNet-18, stride 2, 640 input | | the size curve (section 3): the best quality per GMAC, within 0.001 AUC5 of the largest |
| epochs 20, batch 12, lr 6e-4, AdamW, cosine | | a priori, as r34a; not tuned |
| target sigma 1 cell; GSR interpolated frames weight 0.5 | | a priori |
| decode threshold 0.2, best of 3 × 3, solver threshold 0.3, 24 points per class | | a priori / speed (round 1) |
| template start whenever there is no previous matrix | | screened on SN-Calib valid (fallback 0.419, no-previous 0.442, every frame 0.444 at 3.5× solver time on video), confirmed on GSR valid |
| loss soft-L1 2 px, gating 8 px, uncertainty 2 m, front share 0.95 | | a priori; gating and uncertainty ablated on/off |
| `max_age` 50, B0's smoother | | as B0 |

## 11. Next

1. **Close the cost verdict:** one thread protocol for B0 and the candidate (section 4).
2. **The along-the-pitch views** (oracle 0.72 on 7% of SN-Calib): a fit with symmetric residuals (each point to the nearer of its class and its left↔right twin), then the network's vote between H and its 180° turn.
3. **Weak main-side views** (5 to 6 classes, −0.024 against J-joint): a point head for the penalty spots and the circle's ends in the same network, instead of the separate keypoint model.
4. **Combine with A (`ptz`)** for time: pan, tilt and zoom fitted to these residuals across frames.
