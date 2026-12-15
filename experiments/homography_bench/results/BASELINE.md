Model: claude-opus-5-5

# Homography benchmark: harness and baseline B0

## Branch, commits, commands

- Branch `research/homography-bench` (the GPU workstation), on `research/homography-hillclimb` (9f15f9e). Not pushed.
- Commits: dae3c68 (harness), d4796c4 (B1 sampled as sn-calibration, valid scores), f64f5dd (singular-matrix test, held-out scores, cost, sanity, decisions), 6cee13d (this report), b6665dd (ruff format).
- Run, score, compare (from the repo root):
  - `uv run python experiments/homography_bench/run.py --method NAME --split valid` (also `test`, `calib-valid`, `calib-test`; `--clips` for a subset)
  - `uv run python experiments/homography_bench/score.py --method NAME --split valid`
  - `uv run python experiments/homography_bench/compare.py B0 NAME` (`--held-out` for test)
- Also: `cost.py --method NAME --device gpu|cpu` (GPU lock first), `tables.py` (methods side by side), `build_cache.py` (GPU, done), `check_b1.py`, `sanity.py`, `keyframes.py`, `decide.py` (run once, done).
- Caches, runs, per-frame details: `/mnt/storage/tactifoot_research/homography_bench/` (cache 50 MB, runs 80 MB, per-frame details 173 MB; the full GSR test, 9.2 GB, under `data/`). Small tables: `experiments/homography_bench/results/`.

## Adding a method

1. New file `hbench/methods/<name>.py`; copy the pattern of `hbench/methods/b0.py`.
2. A frozen config dataclass and a subclass of `hbench.method.Method`; set `needs_frame = True` only if `step` reads the frame.
3. `start(info)`: per-clip reset; keypoints come from `info.inputs.keypoints(index, frame)` (cached when scoring, live in `cost.py`).
4. `step(frame, boxes, index) -> Step(matrix | None, fresh, confidence | None)`, causal, frame -> pitch (105 x 68 m, corner origin); `boxes` = detector people boxes.
5. `finish(steps)`: the `final` matrices (whole clip allowed), or `None` for the causal ones.
6. `register("NAME", MyMethod, MyConfig())` at the bottom; add the import to `hbench/methods/__init__.py`.
7. `run.py` + `score.py` on `valid` and `calib-valid`, `cost.py`, then `compare.py B0 NAME`.

## B0, B0-kp, B0-default, A8 on GSR valid and SN-Calib valid

Means over 58 clips (SN-Calib: mean of the three views, 2,762 truth images), 95% bootstrap intervals. Full table: `table_valid.md`; per method and track: `<method>/valid/metrics.md` (with the per-game table).

| Metric | B0 final | B0 causal | B0-kp final | B0-kp causal | B0-default final | B0-default causal | A8 |
|---|---|---|---|---|---|---|---|
| 1 AUC5 (A2) ↑ | 0.819 [0.793, 0.843] | 0.818 [0.792, 0.843] | 0.675 [0.642, 0.702] | 0.678 [0.646, 0.704] | 0.654 [0.621, 0.684] | 0.654 [0.621, 0.684] | 0.939 [0.935, 0.944] |
| 2 p90, failed = 10 m (A3), m ↓ | 2.428 [1.645, 3.438] | 2.454 [1.673, 3.472] | 4.695 [3.858, 5.574] | 4.580 [3.737, 5.466] | 4.975 [4.110, 5.855] | 4.975 [4.110, 5.855] | 0.602 [0.550, 0.655] |
| 3 Line acc@5, mean of GSR and SN-Calib ↑ | 0.473 | 0.471 | 0.231 | 0.228 | 0.202 | 0.202 | – |
| 3a of which GSR key frames (B1) | 0.661 [0.611, 0.710] | 0.657 [0.607, 0.706] | 0.339 [0.313, 0.366] | 0.334 [0.309, 0.359] | 0.280 [0.257, 0.304] | 0.280 [0.257, 0.304] | 0.639 [0.611, 0.666] |
| 3b of which SN-Calib (H1 mean of views) | 0.285 [0.275, 0.295] | 0.285 | 0.122 [0.117, 0.128] | 0.122 | 0.125 [0.119, 0.130] | 0.125 | – |
| 4 Jitter p95, D1b (headline, see decisions), m ↓ | 0.264 [0.204, 0.324] | 1.102 [0.862, 1.365] | 0.622 [0.503, 0.755] | 1.803 [1.524, 2.101] | 0.817 [0.653, 1.000] | 0.817 | 1.867 [1.649, 2.097] |
| 4' Jitter p95 vs camera, D1, m | 1.952 [1.733, 2.186] | 2.387 [2.120, 2.655] | 2.217 | 2.935 | 2.482 | 2.482 | 0 |
| 5 ms per frame `gpu`, p50 ↓ (`gpu-v2`; `gpu-v1` in brackets) | 84.6 (96.4) | (same run) | 11.8 (12.1) | (same run) | not measured | | – |
| C1 availability | 0.995 | 0.995 | 0.995 | 0.995 | 0.987 | 0.987 | 1.000 |
| C1b fresh share | – | 0.992 | – | 0.977 | – | 0.957 | 1.000 |
| C1c valid share | 0.986 | 0.987 | 0.938 | 0.940 | 0.924 | 0.924 | 1.000 |
| C2 gross > 10 m | 0.012 | 0.012 | 0.008 | 0.007 | 0.006 | 0.006 | 0.000 |
| C3 beyond horizon | 0.003 | 0.002 | 0.023 | 0.014 | 0.011 | 0.011 | 0.000 |
| D1 coverage | 0.987 | 0.987 | 0.935 | 0.936 | 0.921 | 0.921 | 1.000 |
| D3 motion lag p90, m | 3.925 | 3.812 | 5.149 | 4.986 | 5.301 | 5.301 | 0.976 |
| A6 penalty areas p90, m | 2.458 | 2.473 | 2.266 | 2.283 | 2.513 | 2.513 | 0 |
| A6 far third p90, m | 5.151 | 5.056 | 6.152 | 5.997 | 6.574 | 6.574 | 0 |
| A9 visible area IoU | 0.938 | 0.938 | 0.872 | 0.876 | 0.858 | 0.858 | 1.000 |
| H1 worst view, line acc@10 | 0.046 | 0.046 | 0.015 | 0.015 | 0.015 | 0.015 | – |
| F1 speed MAE, m/s | 1.696 | 1.852 | 2.985 | 3.365 | 3.008 | 3.008 | 1.797 |
| F1b speed coverage | 0.985 | 0.985 | 0.928 | 0.930 | 0.912 | 0.912 | 1.000 |
| F3 speed > 12 m/s | 0.021 | 0.027 | 0.044 | 0.050 | 0.046 | 0.046 | 0.029 |
| C5 recovery median / worst, s | 0.16 / 9.8 | 0.00 / 9.8 | 0.16 / 10.2 | 0.00 / 10.2 | 0.08 / 10.3 | 0.08 / 10.3 | – |
| C5 p90 of the first 10 frames (median over pairs), m | 6.41 | 0.78 | 6.53 | 1.50 | 15.77 | 15.77 | – |
| Cost `cpu` p50, ms (`cpu-v2`; `cpu-v1` in brackets) | 407.2 (277.2) | | 336.9 (190.0) | | – | | – |
| VRAM (reserved), GB | 0.42 | | 0.42 | | – | | – |
| Diagnostics: A3b feet median (cond.), m | 0.662 | 0.666 | 1.165 | 1.162 | 1.213 | 1.213 | 0.215 |
| A3b grid median (cond.), m | 0.769 | 0.775 | 1.309 | 1.308 | 1.369 | 1.369 | 0 |
| A1 success@1 / @2 m | 0.756 / 0.912 | 0.753 / 0.912 | 0.426 / 0.765 | 0.426 / 0.771 | 0.397 / 0.737 | 0.397 / 0.737 | 0.968 / 0.994 |
| B2 line distance (GSR), px | 1.46 | 1.48 | 4.08 | 4.11 | 4.56 | 4.56 | 1.61 |
| SN-Calib acc@5 summed as SoccerNet reports it | 0.488 | 0.488 | 0.236 | 0.236 | 0.247 | 0.247 | – |
| SN-Calib acc@5 by view 4 / 5-6 / 7+ | 0.030 / 0.188 / 0.636 | same | | | | | – |
| C6 emission without a pitch (3 images) | 0 | 0 | 0 | 0 | 0 | 0 | – |
| E AUROC of the inlier share for e_f > 2 m (pooled) | 0.710 | 0.711 | – | – | – | – | – |

- A8 (GSR's camera, rebuilt) is a reference row: 0 on `grid`, A6, D1 by construction; its `feet` error (median 0.215 m) is the gap between GSR's per-frame camera and its temporally smoothed `bbox_pitch` (see below).
- The `final` track of B0 smooths across camera cuts: C5's first 10 frames after a cut have p90 6.4 m on `final` against 0.8 m on `causal`.
- About 2% of B0's matrices are singular (rank 2): when every confident keypoint lies on one line, e.g. the halfway line, RANSAC returns a matrix that maps the whole frame onto x = 52.5 m. The package estimator does not reject them. They are failed frames (C1c below C1), most visible on GSR test.

## Held out: GSR test (49 clips) and SN-Calib test, scored once

Full table: `table_heldout.md`. No tuning was done on these.

| Metric | B0 final | B0 causal | B0-kp final | B0-kp causal | B0-default | A8 |
|---|---|---|---|---|---|---|
| 1 AUC5 (A2) ↑ | 0.830 [0.792, 0.860] | 0.830 | 0.680 [0.635, 0.718] | 0.684 | 0.659 [0.616, 0.698] | 0.935 [0.929, 0.941] |
| 2 p90, failed = 10 m, m ↓ | 2.921 [2.001, 3.958] | 2.921 | 5.707 [4.713, 6.737] | 5.670 | 6.249 [5.230, 7.269] | 0.635 |
| 3 Line acc@5, mean of GSR and SN-Calib ↑ | 0.485 | 0.486 | 0.259 | 0.256 | 0.226 | – |
| 3a GSR key frames | 0.672 [0.622, 0.718] | 0.674 | 0.383 | 0.377 | 0.317 | 0.586 |
| 3b SN-Calib, mean of views | 0.298 [0.287, 0.308] | 0.298 | 0.134 | 0.134 | 0.135 | – |
| 4 Jitter p95, D1b, m ↓ | 0.187 [0.107, 0.326] | 0.473 | 0.823 | 1.931 | 0.699 | 2.038 |
| D1 p95 vs camera, m | 2.120 | 2.159 | 2.545 | 2.932 | 2.671 | 0 |
| C1 / C1c | 0.995 / 0.950 | 0.995 / 0.950 | 0.995 / 0.875 | 0.995 / 0.876 | 0.981 / 0.854 | 1 / 1 |
| C2 / C3 | 0.007 / 0.006 | 0.007 / 0.005 | 0.011 / 0.025 | 0.009 / 0.015 | 0.008 / 0.012 | 0 / 0 |
| D1 coverage | 0.950 | 0.950 | 0.870 | 0.870 | 0.848 | 1 |
| D3 motion lag p90, m | 2.891 | 2.931 | 5.938 | 5.903 | 6.497 | 1.080 |
| A6 penalty / far third p90, m | 1.413 / 3.363 | 1.453 / 3.363 | 1.779 / 7.028 | 1.832 / 6.814 | 2.199 / 7.767 | 0 / 0 |
| A9 IoU | 0.909 | 0.909 | 0.815 | 0.819 | 0.796 | 1 |
| H1 worst view acc@10 | 0.052 | 0.052 | 0.034 | 0.034 | 0.034 | – |
| F1 / F1b / F3 | 1.391 / 0.944 / 0.013 | 1.274 / 0.944 / 0.013 | 3.626 / 0.855 / 0.048 | 3.182 / 0.856 / 0.047 | 2.913 / 0.831 / 0.040 | 1.898 / 1 / 0.031 |
| A3b feet median (cond.), m | 0.437 | 0.439 | 0.805 | 0.806 | 0.847 | 0.224 |

C5 has no held-out version (its pairs are GSR valid clips).

## Cost (G1, GPU workstation, RTX 4070 Ti SUPER; 50 warm-up + 500 frames of SNGS-027, -049, -079; 5 runs)

| | B0 `gpu` (`gpu-v2`) | B0 `cpu` (`cpu-v2`) | B0-kp `gpu` (`gpu-v2`) | B0-kp `cpu` (`cpu-v2`) |
|---|---|---|---|---|
| p50 (median run), ms | 84.6 | 407.2 | 11.8 | 336.9 |
| p95, ms | 192.9 | 513.8 | 12.1 | 351.3 |
| lowest / highest p50 of 5, ms | 84.2 / 87.8 | 405.8 / 415.7 | 11.7 / 11.9 | 332.9 / 338.2 |
| network (square canvas + YOLO11m-pose 960), mean ms | 12.2 | 332.8 | 11.6 | 338.9 |
| RANSAC, mean ms | 0.20 | 0.21 | 0.19 | 0.21 |
| masks (grass and line masks), mean ms | 10.3 | 10.4 | – | – |
| refinement (chamfer fit, without masks), mean ms | 76.2 | 76.0 | – | – |
| smoothing (`smooth_homographies` per clip / frames), mean ms | 0.03 | 0.03 | 0.03 | 0.03 |
| peak VRAM reserved, GB | 0.42 | – | 0.42 | – |
| peak RAM, GB (includes the 550 decoded frames, ~3.4 GB) | 5.5 | 5.0 | 5.4 | 4.9 |
| weights, start-up | 129 MB, 0.64 s | 0.78 s | 129 MB, 0.62 s | 1.39 s |
| background load / own CPU (cores) | 1.35 / 1.3 | 0.96 / 3.3 | 0.85 / 1.2 | 0.87 / 3.8 |

- The masks and the refinement run on the CPU in both settings; they are 3/4 of B0's GPU time.
- **Thread protocols.** `gpu-v1`: cost.py sets no CPU pool (unchanged). `cpu-v2` (remeasured 2026-11-15 on an idle machine, `cost_window_r3a.log`): at most 4 threads at work, torch 4 and inter-op 1, OpenCV 4, BLAS 1, passive OpenMP, enforced after the warm-up because Ultralytics' first CPU predict resets torch to 8 threads and its import OpenCV to 1.
- **`gpu-v2`** (measured 2026-11-16, `cost_window_r4a.log`): the networks on the GPU, the CPU pools capped as in `cpu-v2`. Both records pass the load rule (background at most 3): B0's background load reached 1.35 (its highest 1-minute load, 2.61 at the end of run 5, minus the 1.26 cores the run used itself; load before the run 0.26), while two other threads edited and ran tests; B0-kp's 0.85. Accepted as measured, no rerun needed. The OpenCV masks went from 20.8 ms (`gpu-v1`, OpenCV at 1 thread) to 10.3 ms (4 threads).
- **History, `gpu-v1`** (2026-11-14, superseded, CPU pools uncapped): B0 p50 96.4 ms (p95 205.9, masks 20.8), B0-kp 12.1 ms (p95 12.2).
- **History, `cpu-v1`** (2026-11-14, superseded): B0 p50 277.2 ms (p95 386.0, network 192.4, masks 21.4), B0-kp 190.0 ms (p95 203.9). Those runs kept about 7 cores busy (torch at 8 threads), not G1's 4; `compare.py` no longer compares a `cpu-v1` record with B0's `cpu-v2` one.
- **Cost guardrail `cpu`** (METRICS.md's rule unchanged, at most 1.25 x B0): **509 ms** p50 under `cpu-v2` (1.25 x 407.2). Under `cpu-v1` it was 347 ms.

## Decisions METRICS.md leaves to the baseline (`DECISIONS.md`, `DECISIONS.json`)

- GSR line labels are key frames with linear interpolation in between: 81.6% of testable valid frames lie exactly on a straight line in time between their neighbours; key frames are 18.6%, median gap 5 frames. GSR B1/B2 are scored on key frames that determine a homography: 7,064 frames of GSR valid.
- Fixed guardrails B0 misses: cost `gpu` 40 ms (B0 `gpu-v2`: 84.6 ms) becomes "not worse than B0": at most 84.6 ms under `gpu-v2` (96.4 ms under the superseded `gpu-v1`). C3 (B0 0.33%) and VRAM (0.42 GB) hold and stay as written. Seeds: not measured.
- Jitter headline: D1b. GSR's own camera has D1b p95 1.87 m, above half of B0's D1 p95 (1.95 m / 2 = 0.98 m).
- p90 minimum effect: 0.243 m (10% of B0's 2.428 m).
- Frozen before any score (`FROZEN.json`, seeded shuffles of GSR valid): 20 C5 pairs (seed 0) and cost clips SNGS-027, SNGS-049, SNGS-079 (seed 1).

## Checks

- Evaluator self-test and failed-frame rules: `uv run pytest experiments/homography_bench/tests -q` (19 tests, synthetic clip from `tv.data.synthetic_pitch_clip`): truth scores 0 m / 0 px and 1 on A1, A2, A9, B1; a 1.5 m offset scores 1.5 m; a mirrored matrix scores 0 on B1; missing, singular, non-finite and beyond-horizon frames fail in each metric; the bootstrap is deterministic. Ruff check and format pass.
- B1 port against the official `SoccerNet/sn-calibration` code (commit ab38f46, `evaluate_camera.py`, B0's matrices wrapped as its `Camera`) on 10 seeded SN-Calib valid images: identical TP/FP/FN counts at 5, 10 and 20 px (`b1_check.json`). Two fixes were needed first: SoccerNet's model sampling (0.9 m steps from the line's start, circles every 0.2 m) and the class `"Goal left post left "`, which carries a trailing space.
- Old result reproduced (`sanity.json`), B0 fitted frame by frame on every 5th GSR test frame, pooled, conditional: availability 0.855 (old 0.855), median 0.40 m (old 0.46), p90 1.23 m (old 1.47). The old evaluation ran at 720p, this one at 1080p.

## Wall time of one scoring run on GSR valid (58 clips, 43,500 frames, 13 processes)

- B0 (with line refinement): run 1,156 s, score 22 s. The run included the 20 C5 cut pairs (17,000 more frames, 28% of the CPU time) and shared the machine with the GPU cache build. On an idle machine, GSR test (36,750 frames, no cuts) took 476 s.
- B0-kp (no refinement, no frame decoding): run 2.2 s, score 22 s.
- SN-Calib valid: B0 32 s, B0-kp 1 s; scoring 14 s.

## What could not be computed as written, and what was done instead

- **GSR has no camera annotation** (Labels-GameState v1.3, every split). GSR's camera matrix (A8, `grid`, A6, A9, D1, D3) is rebuilt per frame: a homography fitted to every person's box bottom (left, middle, right pixel) and `bbox_pitch_raw`, least squares, refitted without points over 3 px off, at least 4 people. Residual about 1 px (whole-pixel boxes; 0.0 px on SNGS-030). 94.8% of labelled valid frames get one; GSR truth frames are those (41,218 on valid).
- **`bbox_pitch` is not "the camera with distortion"**: it is a temporally smoothed trajectory of `bbox_pitch_raw` (second difference 35x smaller, path length 3x shorter on the clips checked). `feet` is still scored against `bbox_pitch` as written; A8's 0.2 m median is this smoothing, not lens distortion. GSR's per-frame camera is itself jittery, hence the D1b decision.
- **GSR test on disk had every 5th frame only.** The full test split was downloaded again (Hugging Face `SoccerNet/SN-GSR-2025`, `test.zip`, same sha256 as the earlier download; the old SoccerNet server returns 401) to the storage folder. `data/` is untouched.
- **Failed frame** is decided once per frame from the `feet` points and used by every metric; in a frame that did not fail, a `grid` or region point beyond the horizon scores 10 m. The horizon's visible side is the frame's bottom centre. Singular means rank-deficient after rescaling pixels by 1000 and metres by 100 (condition below 1e-6), not a raw determinant, which depends on the units.
- **B1**: as the official code, but with goal posts, crossbars and "Line unknown" left out on both sides and no mirrored-label retry. SN-Calib views (H1) count the planar classes. GSR's normalised labels are taken as pixel / width.
- **D1/D1b** are second differences per frame at 25 fps in metres, not divided by the frame interval squared. D1 points: the centres of a 5 x 3 grid of cells over the lower 60% of the frame. D3's fastest fifth is per clip.
- **E** is pooled over every truth frame of the split, not per clip (many clips have no frame above 2 m). B0's confidence is the line fit's inlier share, 0 when the frame kept the keypoint matrix.
- **C4**: a frame without truth ends a run. **C5**: recovery counts frames of the second clip; a frame without truth is not a good frame.
- **F2**: path length over consecutive frames where both the prediction and the truth have a position, identities with a true path above 1 m. Its values are large (1.4 to 9) because frame-to-frame matrix noise adds length; it is a diagnostic.
- **B0-default** reads the same cached keypoints as B0 (square canvas, 960), not the package's letterbox input, so every row shares one input; instance threshold 0.5 as in the default preset. B0 and B0-kp use instance threshold 0.1 (pitch-keypoints 03's).
- **Detector boxes** for masks: the detector's people boxes at conf 0.3 (cached), not the tracker's output that `Pipeline.run` passes.
- **Cost**: the person boxes are read from the cache (free, as G1 says); `cpu` hides the GPU and keeps 4 threads at work (`cpu-v2`, see Cost). The first `cpu` runs (`cpu-v1`) meant to but used about 7 cores, because Ultralytics resets torch's threads.

## Not done

- H2 (TS-WorldCup): out of scope by the brief.
- H3 (720p against 1080p on one clip) and I's seed spread (3 seeds): not run; `compare.py` reports the seeds guardrail as not measured.
- G2 for B0-default (no cost run; it is a reference row) and training GPU-hours (none for B0).
- No candidate exists yet; `compare.py` was exercised with B0-kp against B0 (`compare/B0-kp_vs_B0.md`) and B0 against itself (all neutral, guardrails hold).
