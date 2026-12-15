Model: claude-opus-5-5

# Approach C (`joint`): F-r18s2w640 after the council's round 3

Earlier rounds: `REPORT_round1.md`, `REPORT_round2.md`, and `REPORT_round3.md` (`E-r18s2w640`, the configuration the council reviewed in round 3). This file is the current report.

## Result first

**Configuration: `F-r18s2w640`**, frozen at 44982b1 and run and scored from that clean commit on GSR valid and SN-Calib valid, with seeds.
- **Network and cache:** E's, unchanged: r18s2w640, lines only, no keypoint network.
- **Changes from E** (council items 1 to 3, 8 and 9):
  - the closed-form Jacobian;
  - the template search only when there is no previous matrix;
  - the matrix dropped after `max_age` kept as a hint for the 180° turn;
  - a back-off of the template search and the symmetric fit after they fail;
  - no matrix from a frame whose turn only the points' vote chose;
  - BLAS limited to one thread inside each step only.

**`feet` first** (their truth is independent of the line labels the network trains on). GSR valid, `final` track:

| | B0 | E-r18s2w640 | **F-r18s2w640** | F − B0 [95% paired] | F − E [95% paired] |
|---|---|---|---|---|---|
| 1 AUC5 (`feet`) | 0.819 | 0.885 | **0.884** [0.869, 0.898] | +0.066 [+0.045, +0.088] | −0.000 [−0.000, +0.000] |
| 2 p90 (`feet`), failed = 10 m | 2.43 m | 1.143 m | **1.143 m** [0.935, 1.391] | −1.285 m [−2.361, −0.511] | +0.000 [−0.000, +0.001] |
| 3 line accuracy@5, mean of GSR and SN-Calib | 0.473 | 0.680 | **0.669** (GSR 0.869, SN-Calib 0.469) | +0.196 [+0.171, +0.223] | **−0.011** [−0.015, −0.008] |
| 4 D1b jitter p95 | 0.256 m | 0.067 m | **0.068 m** | −0.187 m [−0.248, −0.125] | +0.000 |
| 5 ms per frame `gpu` | 96.4 | 6.8 | not measured yet | | |

- **Against B0:** every quality number improves and every measured guardrail holds. The verdict is "incomplete" only because cost and VRAM are not measured for F (commands below). Seeds spread 0.000. `causal`: AUC5 0.884, p90 1.14 m.
- **Against E:**
  - `feet`, p90 and jitter are equal.
  - SN-Calib line accuracy is lower: 0.469 against 0.491 as the mean of views, the worst view @10 0.222 against 0.243.
  - The reason is a decision: F no longer emits the 338 SN-Calib images whose 180° turn only the points' vote chose. Those were right 17% of the time (section 3).
  - SoccerNet's summed accuracy rises from 0.644 to 0.670, and accuracy on emitted images from 0.729 to 0.818.
  - `compare.py E F` flags the worst-view guardrail (2.0 points below E). Against B0 it holds: 0.222 against 0.046.
- **Cost:** on video the solver is cheaper than E's (the closed-form Jacobian halves it; section 6). The template and symmetric paths now run on 74 and 16 of 43,500 GSR frames instead of 206 and 141.

**Cost commands for the quiet window** (repo root; GPU lock first for `gpu`). They write `results/F-r18s2w640/cost_{device}.json` and `cost_{device}_images.json` under `cost.py`'s protocol (`gpu-v1`, `cpu-v2`).

Video, as `cost.py`: 500 frames of SNGS-027, -049, -079 after 50 warm-up frames, 5 runs.
```bash
uv run python experiments/homography_joint/cost_joint.py --method F-r18s2w640 --device gpu
uv run python experiments/homography_joint/cost_joint.py --method F-r18s2w640 --device cpu
```

Single images: 200 seeded SN-Calib valid images, each a clip of one frame (no previous matrix, so the template search and the symmetric fit run), 50 warm-up images, 5 runs.
```bash
uv run python experiments/homography_joint/cost_joint.py --method F-r18s2w640 --device gpu --images 200
uv run python experiments/homography_joint/cost_joint.py --method F-r18s2w640 --device cpu --images 200
```

The single-image mode was smoke-tested on 10 and 5 images (GPU through the lock, then CPU), with outputs deleted. Both wrote records under `gpu-v1` and `cpu-v2`, with the method's own CPU at 1.0 thread on `gpu`.

## Council round 3: what was done

| # | finding | done | evidence |
|---|---|---|---|
| 1 | the template start also ran with a held previous matrix | **yes**. New mode `template="without-previous"`: only when `previous is None`. Run against E's `no-previous` on GSR valid: identical headline numbers (AUC5 0.884, p90 1.143, D1b 0.068 for both), so the stricter, simpler mode is F's. Code, adapter comment and section 1 agree. Test: `test_without_previous_never_brings_templates_in_when_a_previous_matrix_is_held` | `Fdev-np-emit` and `Fdev-wp-emit` rows; template counts in section 6 |
| 2 | after a dropped hold the turn is voted; the symmetric search repeats every frame | **yes**. The dropped matrix is kept as a turn hint only (never a start), passed to `choose_turn`. After the expensive paths fail, they are skipped for 1, 2, 4, … 32 frames (`backoff_max`). On SNGS-029 the symmetric fit ran on 6 frames instead of 43, on SNGS-080 on 7 instead of 93. Tests for the hint and the back-off | section 6 |
| 3 | a voted turn is emitted as sure as any other fit | **yes**. `Fit.ambiguous_turn` and `vote_margin`; adapter policy `ambiguous = emit / flag / hold` (flag: score × margin). Measured, and decided: **hold** (section 3) | `results/ambiguity_Fdev.{md,json}` |
| 4 | selection on valid; freeze | **yes**. F frozen at 44982b1 after items 1 to 3. `F-r18s2w640-nosym` and `F-r18s2w640-t1` are registered as the diagnostic rows for the single held-out run. No tuning after the freeze | `hbench/methods/joint.py` |
| 5 | live check after the BLAS change, with a symmetric-path clip; the 0.72 m CPU difference | **yes** | section 4 |
| 6 | provenance of the v2 index | **yes**. `provenance.py` rebuilt the index from the frozen label-rule tables into a scratch folder: sha256 `68a3ed8a…`, equal to v2. It wrote an audit record linking the tables' hashes (and their sources') to the v2 hash and to the weights that name it (all but r34a, which is on v1). Nothing already written was changed | `joint/data/v2/audit.json`, `results/provenance_v2.json` |
| 7 | tests: 10 m distinctness, weighted vote | **yes** | `test_template_starts_are_at_least_10_m_apart`, `test_vote_picks_the_weighted_majority` |
| 8 | single-image cost mode; closed-form Jacobian | **yes**, both. Closed form for lines and circles (keypoints keep the numeric one), tested against finite differences on four synthetic views, the symmetric problem included. On 900 cached frames of the cost clips: identical matrices within 0.4 mm (median 2e-6 m), solver time 6.6 → 3.1 ms p50 on one thread (busy machine, indicative) | section 6, tests |
| 9 | the global BLAS setting | **yes**. The method's adapter builds a `ThreadpoolController` at construction and limits BLAS to one thread inside each `step` only (9 µs per step). Nothing global, nothing at import. Test: one thread inside the step, unchanged after | `test_blas_runs_on_one_thread_inside_a_step_only` |

## 1. Method (F, frozen)

1. **Line network r18s2w640** (unchanged):
   - ResNet-18 with an FPN decoder to stride 2.
   - Input 640 × 360, padded to 368. Output: 20 heatmaps at 320 × 184. Size: 20.5 GMAC.
   - Trained on the v2 index at commit 8997897.
   - Decoding: version 1; the fit keeps probability ≥ 0.3 and at most 24 points per class.
2. **The fit:** one robust Levenberg–Marquardt fit (IRLS, soft-L1 2 px), on line points to `H^T L` and circle points by Sampson distance to `H^T C H`.
   - **The Jacobian is in closed form** (`_Problem.jacobian`).
   - Starts: the linear solve and its mirror images, and the previous matrix (always refined).
   - **Only when there is no previous matrix**, also the three lowest-cost templates whose views differ by more than 10 m.
   - Then gating at 8 px, and a refit.
3. **Symmetric fallback, only without a previous matrix:** when no fit is valid, each point is fitted to the nearer of its class and its 180° twin.
   - The turn is set by the previous matrix, or by **the matrix the clip dropped after `max_age` (hint)**.
   - Without either, the points vote. **Such a fit is not emitted** (`ambiguous="hold"`).
4. **Back-off:** when the template search or the symmetric fit ran and found nothing, both are skipped for 1, 2, 4, … up to 32 frames. The cheap starts (linear solve, previous matrix) are still tried every frame.
5. **Rejection and hold:** singular or mirrored, more than 5% of the evidence beyond the horizon, or an uncertainty score above 2 m. The last matrix is then held up to 50 frames. `final` is B0's smoother.
6. **BLAS** runs on one thread inside each step; the score is `exp(-uncertainty)`, not calibrated (E AUROC 0.693).

## 2. Reproduce

```bash
for s in valid calib-valid; do
  uv run python experiments/homography_bench/run.py --method F-r18s2w640 --split $s --workers 4
  uv run python experiments/homography_bench/score.py --method F-r18s2w640 --split $s --workers 4; done
uv run python experiments/homography_bench/seeds.py --method F-r18s2w640 --workers 4
uv run python experiments/homography_bench/compare.py B0 F-r18s2w640
uv run python experiments/homography_bench/compare.py E-r18s2w640 F-r18s2w640
uv run python experiments/homography_joint/check_live.py run --method F-r18s2w640 --device cached   # and gpu (lock), cpu (CUDA hidden)
uv run python experiments/homography_joint/check_live.py compare --method F-r18s2w640
uv run python experiments/homography_joint/template_calls.py F-r18s2w640 --workers 4
uv run python experiments/homography_joint/ambiguity.py --out Fdev Fdev-np-emit Fdev-np-hold
uv run python experiments/homography_joint/provenance.py --workers 4
```

- `run.json` and `seeds.json` of F carry 44982b1 without `-dirty`.
- E's weights, cache and results are unchanged; E's configuration still runs as before. Every new behaviour is behind a setting whose default is E's.

## 3. Item 3: the voted turn, measured and decided

Two development rows on SN-Calib valid, frozen into F afterwards:
- `Fdev-np-emit`: E's behaviour plus the item 1, 2, 8 and 9 changes.
- `Fdev-np-hold`: the same, without a matrix when only the vote chose the turn.

338 of the 2,762 truth images are the ambiguous ones: a matrix under `emit`, none under `hold`.

| row | images | mean of views | summed (SoccerNet's way) | availability | accuracy on emitted |
|---|---|---|---|---|---|
| emit (E's behaviour) | 2,762 | 0.494 | 0.628 | 0.895 | 0.729 |
| **hold (F)** | 2,762 | 0.469 | **0.667** | 0.773 | **0.818** |
| emit, ambiguous images left out of the set | 2,424 | 0.554 | 0.744 | 0.880 | 0.818 |
| ambiguous images only, as emitted | 338 | 0.161 | 0.121 | 1.000 | 0.170 |
| ambiguous images only, the other turn | 338 | 0.105 | 0.076 | 1.000 | 0.109 |

(This script's mean of views counts the images slightly differently from `score.py`: 0.494 here against 0.492 there. The comparison within the table is like for like.)

- **What the +0.024 of the symmetric fit was.** The voted fits are wrong most of the time, whichever turn is taken: 0.170 as emitted, 0.109 turned. The symmetric fit is imprecise on these half-contradictory points, so the vote's 60% does not help much. The +0.024 that E's symmetric fit added to the mean of views came almost entirely from emitting these guesses. A failed image scores 0, so a guess right 17% of the time still raises the mean while lowering the summed number and the accuracy of what is emitted.
- **Decision: hold.**
  - Emitting with a flag (`flag`: score × vote margin) gives the same accuracy as `emit` and leaves the choice to every consumer. The score is not calibrated, so a consumer cannot use it well.
  - Holding back until later evidence confirms the turn would mean confirming over frames. On video the same view gives the same ambiguous vote every frame, while a previous matrix or the dropped-matrix hint already decides the turn when one exists.
  - So a matrix is emitted only when the turn is known, and the 338 images get none. On video, `F` and `F-nosym` are identical on GSR valid: the symmetric fit never decided a frame there.
- **Cost of the decision.** SN-Calib mean of views −0.022 against E, worst view @10 −0.021 (`compare.py E F` flags it). Against B0 everything still holds.
- **Consequence.** With `hold` the symmetric fit adds nothing measurable on valid (`F-r18s2w640-nosym` equals F to the third decimal on both splits). It stays in the frozen configuration only because the freeze came first. It is the first candidate for removal before the package (section 8).

## 4. Item 5: live check after the BLAS change, and the 0.72 m CPU difference

`check_live.py` at 44982b1 (`results/live_check_F-r18s2w640.json`) on 6 GSR valid clips. The adapter keeps its state; the line network runs live on decoded frames on the GPU and on the CPU (4 threads, float32), against the cached run.

| clip | AUC5 cached / GPU / CPU | p90 m cached / GPU / CPU | GPU live = cached | CPU vs cached: median / p99 / max pitch gap (frame) | frames failed (one side / both) |
|---|---|---|---|---|---|
| SNGS-035 | 0.9120 / 0.9120 / 0.9120 | 0.761 / 0.761 / 0.759 | 750 / 750 identical | 0.006 / 0.149 / 0.254 m (367) | 0 / 0 |
| **SNGS-029** (symmetric path) | 0.8920 / 0.8920 / 0.8920 | 1.037 / 1.037 / 1.037 | 706 identical; 44 fail on both | 0.001 / 0.136 / 0.495 m (620) | 0 / 44 |
| SNGS-025 | 0.8805 / 0.8805 / 0.8806 | 0.958 / 0.958 / 0.958 | 750 / 750 | 0.002 / 0.085 / 0.190 m (590) | 0 / 0 |
| SNGS-031 | 0.8688 / 0.8688 / 0.8688 | 1.060 / 1.060 / 1.057 | 750 / 750 | 0.002 / 0.111 / 0.723 m (566) | 0 / 0 |
| SNGS-034 | 0.8765 / 0.8765 / 0.8766 | 0.896 / 0.896 / 0.897 | 750 / 750 | 0.003 / 0.093 / 0.215 m (611) | 0 / 0 |
| SNGS-083 | 0.9261 / 0.9261 / 0.9261 | 0.624 / 0.624 / 0.624 | 750 / 750 | 0.002 / 0.092 / 0.144 m (0) | 0 / 0 |

- **GPU live equals the cache exactly** on every frame both have, and fails on the same 44 frames of SNGS-029. Those are the frames after the hold was dropped where nothing fits.
- **CPU live** changes clip AUC5 by at most 0.0001 and p90 by at most 0.003 m. Double failures are counted apart, never as a match (`check_cache.py` too).
- **Where the 0.72 m comes from** (SNGS-031 frame 566, an isolated frame; its neighbours differ by under 0.01 m):
  - Both runs fit from the previous matrix with the same 167 points. On the GPU, fp16 probabilities left a few points more than 8 px off, so the gated refit ran (`previous+gated`). On the CPU, float32 probabilities moved them just inside 8 px, so it did not.
  - Two slightly different point sets give two solutions. They are 0.06 m apart in the middle of the view and up to 0.72 m apart at its top-left corner, which projects beyond the goal line (x = −15.6 m). That direction is weakly held: "Big rect. left bottom" has 3 points.
  - It is the gating threshold switching on a point near it, not the BLAS change. The 50 single frames of `check_cache.py` (max 0.36 m) show the same thing.

## 5. Item 4: the frozen configuration and its diagnostic rows

All rows below are on GSR valid and SN-Calib valid, `final` track.

| row | AUC5 | p90 m | GSR acc@5 | D1b p95 m | valid | gross | SN acc@5 | view 4 | view 5-6 | view 7+ | worst @10 | SN avail. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 0.819 | 2.428 | 0.661 | 0.264 | 0.986 | 0.012 | 0.285 | 0.030 | 0.188 | 0.636 | 0.046 | 0.842 |
| E-r18s2w640 | 0.885 | 1.143 | 0.869 | 0.067 | 0.999 | 0.001 | 0.491 | 0.217 | 0.471 | 0.785 | 0.243 | 0.893 |
| Fdev-np-emit (development) | 0.884 | 1.143 | 0.869 | 0.068 | 0.999 | 0.001 | 0.492 | 0.218 | 0.472 | 0.785 | 0.244 | 0.895 |
| Fdev-wp-emit (development) | 0.884 | 1.143 | 0.869 | 0.068 | 0.999 | 0.001 | – | – | – | – | – | – |
| **F-r18s2w640 (frozen)** | **0.884** | **1.143** | **0.869** | **0.068** | 0.999 | 0.001 | **0.469** | 0.197 | 0.438 | 0.770 | 0.222 | 0.773 |
| F-r18s2w640-nosym (diagnostic) | 0.884 | 1.143 | 0.869 | 0.068 | 0.999 | 0.001 | 0.469 | 0.197 | 0.438 | 0.770 | 0.222 | 0.773 |
| F-r18s2w640-t1 (diagnostic) | 0.879 | 1.326 | 0.869 | 0.068 | 0.993 | 0.001 | 0.452 | 0.165 | 0.421 | 0.770 | 0.187 | 0.765 |

- **Three templates still matter.** With one (`t1`): GSR p90 1.143 → 1.326 m (clips that start on few lines wait longer under the back-off), and SN-Calib −0.017.
- **The symmetric fit adds nothing under `hold`** (section 3).
- **Screened on valid before the freeze** (stated for the held-out run):
  - t1 / t3 / t5;
  - symmetric off / always / no-previous;
  - minimum probability 0.2; 48 points per class;
  - the behind-goal template bank;
  - template mode `no-previous` / `without-previous`;
  - ambiguous turn `emit` / `flag` / `hold`;
  - the vote statistics on 120 images.

## 6. Cost paths on video and single images (items 1, 2, 8)

`template_calls.py` counts are exact. Times are single-threaded at a 1-minute load of about 5 (E) and 8 (F): indicative only.

| | E (round 3) | **F** |
|---|---|---|
| GSR frames with the template search (of 43,500) | 206 | **74** |
| GSR frames with the symmetric fit | 141 | **16** |
| clips with templates after frame 0 | SNGS-029, -037, -080, -084 (084 with a held previous matrix: item 1) | SNGS-029, -037, -080 (after a dropped hold), backed off |
| SNGS-029: frames with templates / symmetric | 44 / 43 | 7 / 6 |
| SNGS-080: frames with templates / symmetric | 95 / 93 | 8 / 7 |
| C5 cut pairs with templates after the cut | 3 (43 + 1 + 1 frames) | 1 (6 frames) |
| SN-Calib images with templates / with the symmetric fit | 3,212 / 943 | 3,212 / 935 |
| `solve` per GSR frame, p50 / p95 / p99 / max | 3.4 / 6.9 / 10.5 / 170 ms | 3.1 / 7.9 / 12.9 / 218 ms |
| `solve` per SN-Calib image, p50 / p95 / p99 | 39 / 191 / 227 ms | 39 / 204 / 309 ms |

- **Closed-form Jacobian:** on the same 900 frames of the cost clips, same machine and load, solver p50 6.6 ms (numeric) against 3.1 ms (closed form), with identical matrices.
- The F column of the table above was timed at a higher load (8 against 5), so its times are not comparable with E's.
- The single-image cost mode measures this path properly in the quiet window. Template search and symmetric fit dominate a single image's cost.

## 7. Where it stands, and what is open

- **F against E:** the same on video (`feet`, p90, jitter, GSR line accuracy), cheaper, and without guessed matrices on single images. It is 0.022 lower on SN-Calib's mean of views, by decision (section 3).
- **F against B0:** every quality number improves (AUC5 +0.066, p90 −1.29 m, line accuracy +0.196, jitter −0.187 m) and every measured guardrail holds. Cost and VRAM are pending.
- **Open:**
  1. **Cost of F,** video and single images (commands above). On video it should be at or below E's 6.8 / 104 ms.
  2. **The symmetric fit** is now inert on valid. Remove it before the package, or give it what it needs to be precise: more behind-goal training data, or the goal decided once per clip.
  3. **Opposite-side views:** unsolved by design.
  4. **Single images:** the template search still dominates their cost. A smaller bank, or the three templates chosen by a cheaper first pass, would cut it.
  5. **SNGS-036:** still −0.027 AUC5 against B0, with better line accuracy than B0 there.
  6. **Held-out confirmation:** one run with F, F-nosym and F-t1, once.

## 8. Path into the package

Unchanged from `REPORT_round3.md` section 11, with three changes:
- the closed-form Jacobian is the only one;
- the BLAS limit belongs to the estimator's `update`;
- the symmetric fallback is left out until it earns a place.

## 9. GPU-hour ledger

| item | GPU seconds |
|---|---|
| rounds 1 to 3 (E) | 20,381 |
| live check of F on 6 clips | 86 |
| single-image cost smoke test (10 images, output deleted) | 5 |
| **total** | **20,472 s = 5.69 GPU-hours** of 30 |

No training: the r18s2w640 weights and cache are unchanged.

## 10. Final stage: the package (`research/homography-final`)

- **Declared:** `GK-r18s2w640`, which is G plus the cut restart plus the Kalman filter at accel 0.15 / meas 0.3, chosen by `KF_RULE.md` on all 58 clips. ADR 0005 has the decision and the numbers.
- **The package:** `P-lines` runs the package's API live on the GPU. It equals GK on every frame of valid and calib-valid, at most 7e-13 m apart.
- **Verdict:** `compare.py B0 P-lines` gives `beats_baseline = True` (`results/compare/P-lines_vs_B0.md`).
- **Cost of P-lines** (window r4c, a617c4f):
  - video: 6.07 ms GPU (p95 9.0) and 106 ms CPU (p95 121);
  - single images: 36.2 ms GPU (p95 60) and 130 ms CPU (p95 151);
  - VRAM 0.23 GB, seed spread 0.0.
- **Retrain through `tv.train`:** 2031 GPU s. `final` AUC5 0.886 against GK's 0.885 (`P-lines-retrain`).
- **GPU ledger:** 6.83 h of 30.


## 11. Council review of the package and the freeze

Fixes from the council's review of `714a31f`, from commits `bb871d7` and `2fd6084`. `FREEZE.md` has the frozen configuration, rows and held-out commands.

**The filter**
- **Reset span.** A reset now hands every frame since the run of rejects began to the new segment. On valid the old code hit the case in 9 `final` frames of SNGS-087 on G's weights, and in 1 frame on the `tv.train` weights.
  - In SNGS-087 the run of rejects is the fit flipping to a wrong view, not a cut, so those frames got worse: 0.12 → 9.3 m on 2 of them, 0.4 → 8 m on 3. AUC5 does not move at three decimals.
  - The fix stays: for a real cut it is right, and the 20 cut pairs have no such case.
- **No history in the estimator.** Memory no longer grows with the frame count (test).
- **Physical time.** The step is `rate_hz / frame_rate`; 25 fps without stride is exactly the old filter (check against `plainkf.py`: 0 m on 60,500 frames).
- **The prediction is clamped at `max_age`.**
- **The restart threshold** is derived as `max_uncertainty_m / 2`.

**Training**
- The manifest and `samples.jsonl` are written before the first epoch, and a resume checks them.
- Loader workers start with `spawn`. A forked worker deadlocked in OpenCV in the notebook: nb03 timed out after 30 min, and it now finishes in about 2 min.

**API and docs**
- `rule`, `view` and `backbone` are str enums: `LineRule`, `PitchView`, `LineBackbone`.
- `evaluate_lines` scores trained line weights through the homography they give.
- The dead pose metric kind and the unused demo download are removed.
- The README covers the limits and the `final` track. The ADR and this report state which numbers are development numbers.

**Independent checks**
- `check_filter_port.py`: the package filter against `plainkf.py` of 676b12a. It is identical before the reset fix (`results/filter_port_*_714a31f.json`) and differs only on the 9 frames after it (`*_reset-fix.json`).
- `compare_runs.py GK-r18s2w640 P-lines`: the earlier claim, 0 m on valid and at most 7e-13 m on calib-valid.

**Leakage** (`LEAKAGE_RULE.md` committed first, then `leakage_heldout.py`): nothing in GSR test or SN-Calib test is flagged, so nothing is excluded.

**Stride (development rows, valid)**

A frame between processed frames holds the last matrix.

| stride | physical time | causal AUC5 | causal p90 | causal lines | final D1b p95 |
|---|---|---|---|---|---|
| 2 | yes | 0.879 | 1.176 | 0.764 | 0.724 |
| 2 | no | 0.877 | 1.187 | 0.751 | 0.711 |
| 5 | yes | 0.850 | 1.458 | 0.516 | 1.277 |
| 5 | no | 0.838 | 1.559 | 0.457 | 1.226 |

**Freeze rows** (from `2fd6084`): P-final `final` scores AUC5 0.886, p90 1.139, lines 0.867, D1b 0.033. Its causal track equals P-lines-retrain's on every frame, and its `final` track differs on 1 frame. Its cost (window r4d): 6.16 ms per frame on the GPU and 119 ms on the CPU; `compare.py B0 P-final` on valid gives `beats_baseline = True`.

## 12. The held-out run: confirmed

`HELDOUT.md` has the full tables. In brief:

- One session from the freeze checkout `a6a0f1d`, run on the owner's word. Four rows on GSR test and SN-Calib test, nothing rerun.
- **Confirmed:** `compare.py B0 P-final --held-out` gives `beats_baseline = True`, with every guardrail holding. Against B0, held out:
  - AUC5 0.898 against 0.830, +0.068 [0.039, 0.107];
  - p90 1.10 against 2.92 m;
  - line accuracy@5 0.642 against 0.485;
  - jitter 0.039 against 0.185 m.
- **Optimism of valid:**
  - jitter is about 15 % higher on test (0.033 to 0.038 m);
  - GSR line accuracy is 5 points lower (0.867 to 0.815), while B0's is 1 point higher, so the margin falls from +21 to +14 points;
  - position error (AUC5, p90) holds.
- **Per clip:** AUC5 is below B0 on 3 of 49 test clips (−0.007 at most).
- **Surprises:**
  - G's weights jitter badly on three test clips with the causal filter: up to 6 m D1b p95 on SNGS-139, mostly repaired by RTS;
  - one template is clearly worse on test: p90 1.46 m.

Every valid number in this report is a development number. The held-out numbers are the ones to quote.

## 13. Training-run variance and the second council review

After the held-out run, nothing here changes the frozen rows or their records. The valid numbers below are development numbers. Nothing on `test` or `calib-test` was run again.

### 13.1 Why G's weights jitter on three test clips (from the held-out records only)

`variance_diagnosis.py` reads the held-out run files of `P-final` and `P-final-gweights` and compares the causal track with the RTS track frame by frame (`results/variance_diagnosis.json`).

- **What the fits do.** With G's weights, every frame of SNGS-139 and 140 has a fresh fit, and 86 % of SNGS-144's frames do. Refused fits, held matrices and restarts do not explain the jitter. Instead the fit alternates between two solutions: the causal matrix jumps by more than 2 m from one frame to the next 71, 51 and 54 times, and 29, 13 and 12 of those jumps come back within three frames. P-final's weights jump 0, 2 and 7 times on the same clips.
- **Where the jitter enters.** The filter's gate rejects the wrong solution, but a rejected frame emits its own fit until three rejects in a row confirm a cut. So each wrong fit reaches the causal track for one or two frames, and the next right fit pulls it back. On the frames where the causal track leaves the RTS track by more than 2 m (35, 17 and 18), the median causal error against GSR's truth is 3.2, 2.0 and 4.4 m.
- **Why RTS repairs it.** On a rejected frame the filter keeps its prediction as the state. The backward pass then puts those frames on the trajectory through the good fits on both sides: the median `final` error on the same frames is 0.89, 0.60 and 0.65 m.
- **The same on a smaller scale.**
  - Test: the effect is not G's alone. P-final's own weights do it on SNGS-137 (43 jumps, 11 back within three frames; 11 frames off the RTS track, causal 3.4 m against `final` 0.29 m). Over all of test, 59 frames are off the RTS track for P-final and 149 for G's weights.
  - Valid has it only faintly: 23 frames for P-final (SNGS-028 6, SNGS-037 4, SNGS-084 4) and 29 for G's weights (SNGS-087 11).
  - SNGS-087 with G's weights is the other mechanism. There the fits flip to a wrong view for long enough (19 rejects with their own fit emitted, 9 resets in 750 frames, on G's cached points) that the filter resets onto it. The causal track is right on those frames (median 0.4 m) and `final` is wrong (12 m). These are the 9 frames of the reset span (ADR 0005, "A reset that is not a cut").
- **Verdict.** The source is the weights: on some clips a network gives line points that support a wrong solution in single frames. Which clips depends on the training run (G on 139, 140 and 144; seed 0 on 137). The estimator's checks do not catch those fits, because by its own measures they are well determined. The filter's rule that a rejected frame keeps its own fit is what turns them into causal jitter. So the causal track's sensitivity to the training run is a property of the filter's handling of rejected frames, fed by the weights; the estimator is not at fault. `final` is robust to it.

### 13.2 Training-run variance on valid

Two more networks were trained through `tv.train` with the declared recipe and seeds 1 and 2: 41 and 38 minutes. Their sample lists equal seed 0's line for line, up to the checkout path. They were scored on valid and calib-valid as development rows `P-final-seed1` and `P-final-seed2`. The primary row does not change. `results/variance_table.{md,json}` has every column.

| weights | track | AUC5 | p90 m | GSR lines@5 | D1b p95 m | SN lines@5 | SN worst@10 | SN avail. | worst clip, causal D1b p95 m |
|---|---|---|---|---|---|---|---|---|---|
| seed 0 (`P-final`) | causal | 0.885 | 1.142 | 0.865 | 0.139 | 0.472 | 0.228 | 0.774 | SNGS-084 0.277 |
| seed 0 | final | 0.886 | 1.139 | 0.867 | 0.033 | 0.472 | 0.228 | 0.774 | |
| seed 1 | causal | 0.884 | 1.140 | 0.867 | 0.178 | 0.475 | 0.233 | 0.771 | **SNGS-087 2.063** |
| seed 1 | final | 0.885 | 1.138 | 0.869 | 0.044 | 0.475 | 0.233 | 0.771 | |
| seed 2 | causal | 0.884 | 1.144 | 0.867 | 0.138 | 0.466 | 0.213 | 0.769 | SNGS-035 0.263 |
| seed 2 | final | 0.885 | 1.140 | 0.869 | 0.032 | 0.466 | 0.213 | 0.769 | |
| G's | causal | 0.884 | 1.143 | 0.868 | 0.141 | 0.469 | 0.222 | 0.773 | SNGS-087 0.451 |
| G's | final | 0.885 | 1.141 | 0.870 | 0.033 | 0.469 | 0.222 | 0.773 | |

Spread (largest minus smallest) over seeds 0 to 2:

| track | AUC5 | p90 m | GSR lines@5 | D1b p95 m | SN lines@5 | SN worst@10 | SN avail. | worst clip D1b m |
|---|---|---|---|---|---|---|---|---|
| causal | 0.001 | 0.004 | 0.003 | **0.039** | 0.009 | 0.020 | 0.005 | **1.80** |
| final | 0.001 | 0.002 | 0.002 | 0.012 | 0.009 | 0.020 | 0.005 | |

- **Position error and line accuracy do not depend on the training run.** AUC5 varies by 0.001 and p90 by 4 mm, both well under their minimum effects of 0.020 and 0.243 m. SN-Calib's worst view varies by 2 points.
- **Causal jitter does.** Seed 1's network alternates on SNGS-087, the clip where G's weights did it on a smaller scale. Its causal D1b p95 there is 2.06 m, against 0.15 m for seed 0. The mean over clips moves from 0.139 to 0.178 m.
- **`final` mostly repairs it.** Seed 1's `final` D1b p95 is 0.044 m, against 0.032 to 0.033 m for the others. RTS leaves 0.62 m on SNGS-087, whose AUC5 drops to 0.859 against 0.908. Spread 0.012 m, within the minimum effect for jitter, 0.037 m.
- **So the numbers quoted for P-final hold for the recipe,** except causal jitter. On one clip it can be several times worse: on valid with two of the four sets of weights (seed 1 strongly, G's mildly), on test with G's and on SNGS-137 with seed 0's. The test clips of G's weights (13.1) are the same effect.

### 13.3 Proposal (development only): rejected frames decided by their own evidence

**The change.** The filter's rule "a rejected fit is returned as it is until three rejects in a row confirm a cut" lets single wrong fits onto the causal track. The proposal keeps the filter, its gate, its resets and the RTS pass unchanged. On a rejected frame that is not a reset, it lets the frame's own line points decide:
- when at least half of them lie within `inlier_px` (3 px at 960 wide) of their markings under the filter's prediction, the old view still explains the frame, and the prediction is returned;
- otherwise (a real cut: the old view explains nothing), the fit is returned, as now.

It needs no new tunable: the inlier distance is the fit's own and one half is the majority. It is a subclass in the harness (`hbench.methods.package._guarded_estimator`, rows `*-guard`), not in `src`. It changes only the causal track; `final` is identical by construction.

**Valid numbers** (the frozen rows untouched; **no held-out numbers exist for it**):

| weights | causal D1b p95 m, now → proposal | worst clip, causal D1b p95 m, now → proposal | causal AUC5 / p90 |
|---|---|---|---|
| seed 0 | 0.139 → 0.137 | 0.277 → 0.249 | 0.885 / 1.142 → 0.885 / 1.141 |
| seed 1 | 0.178 → **0.141** | **2.063 → 0.350** (SNGS-087) | 0.884 / 1.140 → 0.884 / 1.140 |
| seed 2 | 0.138 → 0.137 | 0.263 → 0.249 | 0.884 / 1.144 → 0.884 / 1.144 |
| G's | 0.141 → 0.136 | 0.451 → 0.244 | 0.884 / 1.143 → 0.884 / 1.143 |

- **Spread of causal D1b p95 over seeds 0 to 2:** 0.039 → 0.005 m. **Spread of the worst clip:** 1.80 → 0.10 m. With the proposal, the causal track no longer depends on the training run on valid.
- **Nothing else moves:** AUC5, p90, line accuracy, gross errors and SN-Calib are the same to three decimals.
- **The first second after a cut** (`results/temporal_guard.md`, pooled): AUC5 0.866 with and without it on seed 0, 0.850 on seed 1. The motion thirds do not move either.
- **Cost:** one distance evaluation of the frame's points, on rejected frames only.
- **Status:** a proposal. It was designed after the held-out run, from the diagnosis of held-out records. Its valid numbers are development numbers, and it has never been run on `test` or `calib-test`. Adopting it would need a new freeze and a new held-out set.

### 13.4 The CPU cost: 106 ms (P-lines) against 119 ms (P-final)

From the committed cost records (protocol `cpu-v2`, 5 runs of 500 frames each), per run:

| Record | window | code | weights | p50 per run (ms) | line network (ms) | solver (ms) |
|---|---|---|---|---|---|---|
| G-r18s2w640 | r4b | research `20bffc2` | G's | 121, 118, 118, 118, 118 | 117, 114, 114, 114, 114 | 4.2–4.6 |
| P-lines | r4c | package `a617c4f` | G's | **118**, 105, 107, 105, 106 | **112**, 102, 104, 102, 103 | 4.0–4.4 |
| P-final | r4d | package `2fd6084` | `tv.train` | 118, 119, 119, 119, 119 | 111, 116, 115, 116, 116 | 4.3–4.4 |

- **The whole difference is in the line network's forward pass.** The solver, the restart, the templates and the filter take 4.0–4.6 ms in every record, and other stages under 0.5 ms. The review fixes added no computation per frame.
- **It is not the code.** The inference path (`to_input`, the network, `decode`) is the same at `a617c4f` and `2fd6084`, the thread pools are the same, and no activation is subnormal.
- **It is not the weights.** G's weights took 114 ms in the network in window r4b and 102 ms in r4c. The weights trained through `tv.train` took 116 ms in r4d, and 118.1 ms in total in the owner's idle repeat r4e.
- **So P-lines' 106 ms is the fast outlier:** four runs of window r4c, whose first run (112 ms in the network) matched the others. The records cannot say why that window ran faster (clock or thermal state, memory placement); an A/B after the GPU work settles it: interleaved runs of the same code gave the line network 117-121 ms on seed 0's weights and 105-117 ms on G's, two runs each, twice (`results/cost_cpu_ab.json`; diagnostic, not a record). The same weights vary by 12 ms between runs. 119 ms is the number to quote.

### 13.5 The second council review: items A to K

Every change to `src` was followed by runs of the four frozen rows on valid and calib-valid (`*-recheck`). They equal the frozen records on every frame of both tracks: `results/compare_runs_*_recheck_db45ba7.json`, max 0.0 m, no availability mismatch.

- **A** `smooth_homographies` ends a segment where the estimator held nothing (`fit.matrix is None`: none yet, or past the hold), as the causal pass does with `drop()`. Regression test with the real estimator: `[T, T, T, F, F, F]` at a 2-frame hold. It fails on the frozen code (the RTS pass predicts on frame 5, where the causal pass emits nothing). Defaults unchanged: at 25 fps the filter's 12-step gap ends a segment long before the 50-frame hold runs out, and the rerun is identical.
- **B** The hold and the template back-off are in seconds (`max_age_s=2.0`, `backoff_max_s=1.28`). They are counted in processed frames at the rate `reset` takes, so they are 50 and 32 at 25 fps without stride, as before, and 25 and 16 at stride 2. The stride development rows would change; the frozen rows do not.
- **C** One per-frame step, `tv.pipeline.homographies.frame_homography(line_model, estimator, frame)`, used by the pipeline, `evaluate_lines` and the harness adapter.
- **D**
  - `run.json` records the live weights' path and sha256.
  - The P-final `seeds.json` note is corrected: no RANSAC, no cache, no random step, so the guardrail is met trivially.
  - The reset test checks frame 31: the held matrix from before the filter.
  - The RTS history keeps each covariance as its exact 2 × 2 block (`kron(B, I_8)`, checked exactly; the matrix is kept whole when it is off the pattern). The output is bit-identical. Memory falls from 3.6 to 0.52 MB per 750 frames, about 65 MB for an hour at 25 fps.
- **E** The primary weights' sample list was rebuilt with the code of `a6a0f1d`. Both split hashes match the manifest, once the data are loaded from the checkout the training ran in (the hashes include absolute paths). The list is beside the weights. Hashes are in the dated addendum to `FREEZE.md`.
- **F** Section 13.4. ADR 0005 now quotes P-final's own cost.
- **G** ADR 0005 (verdict, cost, availability), `REPORT.md` section 11 and `FREEZE.md`'s dated addendum are corrected.
- **H** The README names its position numbers as GSR test per-clip means and lists the lower single-image availability (0.771 against 0.839) among the limits.
- **I** Opposite-side views: a view head on the frozen encoder misses the bar fixed first (`VIEW_RULE.md`): recall 0.16 at 1.1 % false alarms on SN-Calib valid (8 of 50). It is not shipped; the counts, the result and what would be needed are in ADR 0005's "knowingly unsolved".
- **J** Already the behaviour: when the restart fit ran with templates and was too loose, `fit.tried_templates` is set (the `elif` at `pitch/homography.py`), so the back-off engages. A test now pins it (it passes on the frozen code too). When the restart's solve exits early (fewer than 8 points), no template search ran, so there is nothing to back off.
- **K** Copies of `final-freeze.done` and `final-heldout.done` with their modification times are in `results/signals/`, referenced in the addendum.

### 13.6 GPU ledger

Seeds 1 and 2 (1.32 h), the variance and proposal rows (0.48 h) and the frozen-row recheck (0.32 h): 2.12 GPU-hours. The ledger now stands at 10.49 GPU-hours.

## 14. The guard on fresh data: adopted (superseded in part: see section 15)

**Note, 2026-11-16, after the third council review.** The guard described here took majority support for the prediction as proof of an unchanged view, and it hides real cuts: 20 change frames on valid, and the reviewer's straight-marking cut. Section 15 has the evidence and the corrected guard, which is now the package's behaviour.

On TS-WorldCup, condition 1 below could not fail. Only one sequence changed, and a bootstrap draw leaves it out with probability (42/43)^43 ≈ 0.36, so the interval's lower bound is 0 by construction. On that sequence, jitter against the truth rose for three of the four sets of weights: seed 1 +0.35 m, seed 2 +0.05 m and G's +0.40 m.

The owner's decision after section 13: the guard (13.3) becomes the package's behaviour only if it holds on data nothing in this project has touched, judged by a rule written first.

### 14.1 The rule

`GUARD_RULE.md`, committed at `dd3bb3e` before any run on the new data. For each of the four sets of weights (seeds 0, 1, 2 and G's), with against without the guard, on the causal track:
1. jitter (D1b p95 and D1 p95, mean over sequences) is not higher beyond noise: the 95 % paired bootstrap interval of the difference does not lie entirely above 0;
2. AUC5 is not lower by more than 0.020, and p90 is not higher by more than 0.243 m;
3. the worst sequence's causal D1b p95 is not higher, beyond 5 mm.

Before anything is read, `final` must be identical with and without the guard. The guard is adopted when all four sets of weights pass and rejected when any fails. Nothing is tuned; the guard has no tunable.

### 14.2 The data and its conversion

- **The data.** TS-WorldCup (Chu et al., CVsports 2022, `ericsujw/KpSFR`): 43 broadcast sequences of the 2014 and 2018 World Cups, 80 to 95 frames each, 3,812 frames at 1280 × 720 with a homography per frame. It was downloaded from the authors' server on the first attempt (sha256 in `results/ts_worldcup/data.json`).
- **The conversion.**
  - A file's matrix maps image pixels to a corner-origin template in yards (114.83 × 74.37).
  - Frames are resized to 1080p, and the truth becomes `diag(105 / 114.83, 68 / 74.37, 1) @ H @ diag(2/3, 2/3, 1)`, with the near touchline at y = 68 as in GSR.
  - `results/ts_worldcup/conversion_check.jpg` shows the markings under the converted truth on six frames.
  - On every sequence's middle frame, the markings overlap white pixels 0.48 of the time (mean). With the truth shifted by 2 m the overlap is 0.18 (along the pitch) and 0.28 (across). The truth beats both shifts on 37 of 43 frames.
  - A first contact sheet looked wrong. That was my drawing, which did not drop points beyond the horizon; the conversion itself was unchanged.
- **Frame rate.** 25 fps, assumed: frames move 8.0 px per frame (median), against 9.0 px for GSR valid at 25 fps.
- **Scoring.** The frozen `score_clip`, with the visible points of the pitch grid as "people" (`ts_worldcup.py`):
  - AUC5 and p90 are the mean grid-point error per frame, with failures at 10 m;
  - D1 is jitter against the truth; D1b is truth-free jitter;
  - there is no line-accuracy or speed truth.

### 14.3 Results (`results/ts_worldcup/table.md`, `scores.json`)

| weights | causal D1b p95, frozen → guard (m) | difference [95 %] | causal D1 p95 difference [95 %] | AUC5 / p90 difference | worst sequence D1b p95, frozen → guard (m) | final identical |
|---|---|---|---|---|---|---|
| seed 0 | 0.110 → 0.100 | −0.010 [−0.030, 0.000] | −0.0005 [−0.0014, 0.000] | −0.0001 / +0.0007 | 0.978 → 0.548 | yes |
| seed 1 | 0.106 → 0.097 | −0.009 [−0.027, 0.000] | +0.008 [0.000, +0.024] | −0.0000 / +0.0005 | 0.881 → 0.488 | yes |
| seed 2 | 0.112 → 0.105 | −0.007 [−0.021, 0.000] | +0.001 [0.000, +0.003] | −0.0000 / +0.0007 | 0.887 → 0.582 | yes |
| G's | 0.105 → 0.101 | −0.004 [−0.012, 0.000] | +0.009 [0.000, +0.028] | −0.0000 / +0.0008 | 0.682 → 0.515 | yes |

**Verdict by the rule: adopted.** All three conditions hold for all four sets of weights.

How thin the evidence is, plainly:
- **One sequence.** The guard changed one sequence of 43, `2014_Match_Highlights3_clip_00018-2`, for all four sets of weights; the other 42 are identical. That is why every interval ends at 0.
- **On that sequence:**
  - truth-free jitter falls by 0.17 to 0.43 m;
  - jitter against the truth rises by 0.35 m with seed 1 and 0.40 m with G's weights (−0.02 m and +0.05 m with seeds 0 and 2);
  - causal p90 rises from about 0.27 to 0.30 m.
- **What D1 measures here.** TS-WorldCup's truth is annotated per frame, and it jitters: `final` D1 p95 is 0.58 m at the median sequence against D1b 0.04 m, and 2.85 m on that sequence. So D1 here mostly measures the annotation.
- **So:** the guard did no harm by the rule's measures on fresh footage and smoothed the one sequence where it acted. The case for it remains robustness to the training run, shown on valid (13.3). Cuts rest on valid and on the tests: TS-WorldCup has none.

### 14.4 External check: the estimator outside SoccerNet

These are the first numbers on footage from other tournaments and broadcasters. They are not part of the protocol's verdict and are not comparable with GSR's feet-based numbers: these are short shots, mostly near a goal.

| Row | track | AUC5 (grid) | p90 (m) | success@1 m | D1b p95 (m) | availability |
|---|---|---|---|---|---|---|
| B0 (keypoints, from `hjoint-g-cost`) | causal | 0.909 | 0.689 | 0.898 | 0.566 | 1.000 |
| B0 | final | 0.909 | 0.679 | 0.901 | 0.148 | 1.000 |
| P-final, frozen behaviour | causal | 0.954 | 0.340 | 0.999 | 0.110 | 1.000 |
| P-final, with the guard | causal | 0.954 | 0.340 | 0.999 | 0.100 | 1.000 |
| P-final (either) | final | 0.954 | 0.338 | 0.999 | 0.037 | 1.000 |

- **Against B0:** P-final's AUC5 is below B0's on 2 of 43 sequences, and its mean is 0.045 higher.
- **B0's first run crashed** on the box format (the harness passes xyxy arrays; I passed boxes with confidences). It was rerun after a fix that cannot change any matrix; P rows read no boxes.

### 14.5 The guard in `src` (`ccf0ddb`)

- **What changed:**
  - `HomographyFilter.rejected` is set when a step rejects its fit without a reset;
  - `fit.inlier_share(evidence, config, matrix)` gives the share of the frame's points within `inlier_px` under a matrix;
  - in `HomographyEstimator.update`, a rejected frame returns the filter's prediction when that share is at least 0.5.
- **Unchanged:** `homography_fit` (the fit, for the whole-video pass) and `final`.
- **The harness:** its subclass is removed, and the `*-guard` rows now equal their plain rows.
- **Tests:** a wrong single fit inside a steady view is not returned (fails on the code before); a real cut switches on its first frame; the returned matrices are causal.
- **The four rows rerun on valid and calib-valid** (`results/compare_runs_*_recheck_ccf0ddb.json`; the first run is stamped `ccf0ddb-dirty`, with only README and ADR modified):
  - `final` equals the frozen records on every frame of all four rows;
  - `causal` equals the `P-final-guard` and `P-final-gweights-guard` records on every frame;
  - P-final-nofilter is unchanged on both tracks;
  - P-final-t1's causal track differs from its frozen record on 38 GSR valid frames, the same count as P-final's (no guard development row exists for t1).
- **Cost: unchanged.** The guard adds one residual evaluation of the frame's selected points (at most 24 per marking) on rejected frames only. The solver already does up to 30 such evaluations per start on every frame, and its whole time is 4.4 ms on the CPU. Nothing is added on other frames. No new measurement is needed. To check it anyway, rerun cost window r4d's commands (`cost_joint.py --method P-final --device cpu|gpu`) on this commit.

### 14.6 Which numbers belong to what

- **Held-out `final` (GSR test, SN-Calib test):** valid for both behaviours.
- **Held-out `causal`:** the frozen behaviour (no guard).
- **The guard's causal effect:** valid (13.3) and TS-WorldCup (14.3) only.

## 15. Third council review: the guard corrected

### 15.1 The blocker and the evidence

- **The blocker.** The first reviewer found that the section 14 guard hides a real cut. With ideal points of the straight markings, and a cut to the same camera moved 8 m along the pitch, the old prediction still explains 0.565 of the new points (the lines parallel to the shift) and the fit 1.000. The guard returned a matrix 8 m wrong on the cut's first two frames.
- **The evidence** (`guard_evidence.py`, `results/guard_evidence.json`). For every frame the filter rejected without a reset (four sets of weights, GSR valid with its 20 cut pairs, and TS-WorldCup), both shares on the same points and both errors against the truth:
  - **Wrong single fits** (64 on valid): the prediction explains more of the frame's points in 62 (median share 0.90 against the fit's 0.56).
  - **First frames of a real change** (178): the fit explains more in 177, and the other is a tie (median 0.96 against the prediction's 0.01).
  - **The section 14 guard** handed the prediction to 20 of those 178 change frames.
- **The corrected rule** (`GUARD_RULE.md` part 2, written before it ran): the prediction only when it explains at least as many of the frame's points as the fit. It has no tunable. On the logged frames it replaces 62 of 64 wrong fits and gives the prediction to 1 change frame, the tie, where the prediction is 2.05 m off.

### 15.2 In `src` (`7279383`)

- **The rule** is in `HomographyEstimator.update`.
- **`HomographyFit.predicted`** marks a frame whose returned matrix is the prediction. `fresh` and `matrix` still describe the fit, for the whole-video pass.
- **Tests:**
  - the reviewer's case returns the new fit on the cut's first frame (with the section 14 guard it was 8 m off);
  - a cut the old view does not explain switches at once;
  - a wrong fit is not returned and is marked `predicted`;
  - a returned matrix does not change with later frames, whatever they are.
- **The next solve's start** (second reviewer, item 3) stays the rejected fit. Starting it from the returned prediction (`P-lastret-*`, valid) changes `final` on 189 frames (seed 0, up to 63 m) and 145 frames (G's, up to 248 m) (`results/lastret_vs_frozen_valid.json`), so it was not done.

### 15.3 Valid (development), the four sets of weights (`results/variance_table_g2.md`)

| weights | causal D1b p95 (m): frozen / section 14 / corrected | worst clip, causal D1b p95 (m): frozen / section 14 / corrected |
|---|---|---|
| seed 0 | 0.139 / 0.137 / 0.138 | 0.277 / 0.249 / 0.249 |
| seed 1 | 0.178 / 0.141 / 0.146 | 2.063 / 0.350 / 0.534 (SNGS-087) |
| seed 2 | 0.138 / 0.137 / 0.137 | 0.263 / 0.249 / 0.251 |
| G's | 0.141 / 0.136 / 0.138 | 0.451 / 0.244 / 0.271 |
| spread, seeds 0 to 2 | 0.039 / 0.005 / **0.009** | 1.80 / 0.10 / **0.29** |

- **Unchanged:** AUC5, p90, line accuracy and SN-Calib, to three decimals.
- **The first second after a cut** is unchanged: AUC5 0.866 on seed 0 and 0.851 on seed 1 (0.850 frozen) (`results/temporal_guard_g2.md`).
- **The four rows rerun on valid and calib-valid** (`compare_runs_*_recheck_b575890.json`):
  - `final` equals the frozen records on every frame;
  - `causal` changes on 21 frames (seed 0, t1) and 25 (G's);
  - nofilter is unchanged.
- **Every changed frame against the truth** (`results/guard_changes.md`, seed 0, second reviewer's item 6):
  - **Section 14 guard, 38 frames:** 20 replaced a wrong matrix, 8 hid a better one and 10 have no truth. The 136.75 m change (SNGS-084, frame 743) was a hidden better matrix: error 8.67 → 15.22 m.
  - **Corrected guard, 21 frames:** 17 replace a wrong matrix (up to 237 m → 0.26 m), 1 hides a slightly better one (SNGS-026, frame 687: 0.62 → 1.51 m) and 3 have no truth. The 136.75 m frame is no longer touched.

### 15.4 TS-WorldCup under the part 1 reading rule (`results/ts_worldcup/table_g2.md`)

Data already used once, for the first version of this rule; nothing tuned on it.

| weights | sequences changed | D1b p95 difference [95 %] | D1 p95 difference [95 %] | AUC5 / p90 difference | 1 / 2 / 3 | `final` identical |
|---|---|---|---|---|---|---|
| seed 0 | 1 | −0.0004 [−0.0012, 0] | +0.011 [0, +0.034] | 0.000 / +0.0004 | pass / pass / pass | yes |
| seed 1 | 0 | 0 | 0 | 0 / 0 | pass / pass / pass | yes |
| seed 2 | 0 | 0 | 0 | 0 / 0 | pass / pass / pass | yes |
| G's | 1 | −0.004 [−0.012, 0] | +0.009 [0, +0.028] | 0.000 / +0.0008 | pass / pass / pass | yes |

- The rule's conditions hold, but TS-WorldCup cannot judge this guard. It changes one sequence for two of the four sets of weights, so condition 1 cannot fail.
- On that sequence (`2014_Match_Highlights3_clip_00018-2`), jitter against the truth rose by 0.49 m (seed 0) and 0.40 m (G's), and p90 by 0.02 and 0.04 m. That sequence's truth jitters (`final` D1 p95 2.85 m).

### 15.5 The decision

**The corrected guard stays the default.** It can no longer hide a cut whose new view the fit explains better. On valid it keeps most of the robustness of section 14 (worst-clip spread 0.29 against 1.80 m frozen) and changes 21 frames, 17 of them for the better. Its evidence is development data: valid, and a TS-WorldCup that barely exercises it. It has no held-out numbers.

## 16. Third council review: the other items

1. **Merge of `master`** (`580855c`, a merge commit; parents `b88e79c` and `9c9deee`).
   - **What was merged.** The local `master` was `1f9c96f`, but the upstream `master` had moved to `9c9deee` (#52: maintainer scripts and the release procedure out of the public repository, Colab constraints for torch 2.14.1), which contains `1f9c96f`. The newer one was merged.
   - **Resolution, by the branch's decision to delete the pitch keypoint model.**
     - Dropped: the `yolo_pose` backend and its keypoint helpers; the square-input settings of the pitch keypoint model in the run files, in examples 03, 04 and 06, and in notebook builders 03 to 05; the pitch-model comment and frame range of the real-video pipeline test; the pose lines of the architecture notes; one pose line that merged into nb04 without a conflict.
     - Kept: the `resize` option and the `Resize` vocabulary for the Ultralytics detector (23 vocabularies now), `_trained_size`, the training progress bar and curves, live-log cells, the Hugging Face token steps, the overview notebook's release Colab link, and #52's CI and release changes.
     - Master's `resize` tests moved from the pose model to the detector.
     - Master's Colab-link test now takes the builder fixture: it only passed when an earlier test had imported the builders.
   - **After the merge:**
     - every gate of AGENTS.md passes: ruff, the fast suite (984), `-m model` (14), sam2 (1), `06_cli.sh`;
     - the notebook rebuild with `--execute` ran (all six);
     - the frozen rows were rerun (`compare_runs_*_merge_99163ed.json`): `final` equals the frozen records on every frame, and `causal` equals the corrected-guard recheck on every frame. The raw runs behind these comparisons were later overwritten: the no-guard recheck of section 17.3 (`compare_runs_*_noguard_ebd8de5.json`) ran into the same `*-merge` run directories. The committed comparisons keep what was measured.
2. **Condition 1 on TS-WorldCup could not fail**, and jitter against the truth rose for three of four sets of weights. Stated in `GUARD_RULE.md` part 2, in the section 14 note and in 15.4.
3. **A guarded frame is visible.** `HomographyFit.predicted` marks it (tested). The next solve still starts from the rejected fit; starting it from the returned prediction changes `final` (15.2), so that stays as it was, documented in ADR 0005.
4. **Stale lines corrected:** ADR 0005 (the guard, and "returns a rejected fit as it is" now in the past tense, as the frozen behaviour), `GLOSSARY.md` (`max_age_s`, 12 steps, the guard), and the filter paragraph of `docs/ARCHITECTURE.md`, rewritten.
5. **Tests:**
   - the causality test now checks that returned matrices stay unchanged whatever frames follow (three different futures);
   - a positive `max_age_s` or `backoff_max_s` below one frame now counts as one frame, with a test.
6. **Every changed causal frame against the truth:** 15.3 and `results/guard_changes.md`.
7. **`GUARD_RULE.md`** says where the guard lives now, in its dated part.
8. **`VIEW_RULE.md` counts.** 50 opposite and 2,282 main (the record and the ADR) are right for what the head was scored on: every image with an oracle matrix. 49 and 2,147 came from `by_camera.py`, which keeps only the images whose labels determine a homography. A dated correction is in `VIEW_RULE.md`.
9. **`ts_worldcup.py`:** the worst sequence is chosen with an explicit `None` check.
10. **`_pack` / `_unpack`:** the round trip (bit for bit) and the off-pattern fallback are tested.
11. **The README's 70 % and 93 %** come from `experiments/homography_bench/results/P-final/test/metrics.json` (`final`, `A1_success@0.5` 0.696, `A1_success@1` 0.934). The README now names that record.
12. **Notebooks with SAM2.**
    - Lab job `1114-010746` ran `uv run --extra sam2 python notebooks/build/build.py --execute 03 04 05` in a worktree without `external/`, so master's committed notebooks print "SAM2 is not available" too.
    - The missing piece was the link to `external/segment-anything-2-real-time` (with `checkpoints/sam2.1_hiera_tiny.pt`) from the main checkout.
    - With it, all six notebooks were rebuilt (`99163ed`): nb04 tracks with SAM2 (24 tracks, 23 masks in the last frame), and nb05 draws its masks.

**GPU ledger:** 12.49 GPU-hours in all (+1.40 h for the guard's evidence, the corrected guard's rows, the notebook rebuild and the reruns).

## 17. Fourth council review: the strict guard on fresh cuts, and its removal

### 17.1 A tie goes to the fit

The owner decided that a tie goes to the fit (`GUARD_RULE.md`, amendment before part 3 ran): the prediction only when it explains strictly more of the frame's points than the fit.

- **On valid** (`results/variance_table_strict.json`): the seed spread of causal D1b p95 falls from 0.039 to 0.009 m, and that of the worst clip from 1.80 to 0.31 m. Seed 1's SNGS-087 goes from 2.06 to 0.56 m. `final` equals the frozen records (`compare_runs_*_strict_f786dc3.json`).
- **Changed frames on valid, seed 0** (second reviewer, item 6; `results/guard_changes.md`). A cut pair replays frames of its two clips, so each source frame is counted once:

  | guard | distinct changed frames | wrong matrix replaced | better matrix hidden | no truth | change within noise (< 0.243 m) |
  |---|---|---|---|---|---|
  | part 1 | 30 | 14 | 7 | 9 | 1 |
  | part 2 (tie to the prediction) | 16 | 12 | 1 | 3 | 1 |
  | part 2, strict (tie to the fit) | 15 | 11 | 1 | 3 | 1 |

  Sections 15.3 and 15.5 counted 21 frames for part 2; that count included the replays.

### 17.2 Part 3: 85 real cuts from TS-WorldCup (`results/ts_worldcup/cuts.{md,json}`)

- **The cut set.** The rule was written first. Each TS-WorldCup sequence is followed by the next in sorted order (42 cuts) and by the 21st after it (43 cuts): 13 cuts within one source video, and 16 joining views less than 10 m apart.
- **The rows.** Four sets of weights with the strict guard and without it, plus B0. The no-guard rows equal the frozen runs on every frame of the single sequences.

| weights | `final` identical | first second after the cut, AUC5 / p90 (m), without → with | post-cut frames decided / prediction returned / hidden | away: clips changed | away: D1 p95 difference [95 %] | 1 / 2 / 3 |
|---|---|---|---|---|---|---|
| seed 0 | yes | 0.9466 / 0.460 → the same | 166 / 0 / 0 | 4 | +0.0118 [+0.0025, +0.0239] | pass / pass / **fail** |
| seed 1 | yes | 0.9470 / 0.450 → the same | 166 / 0 / 0 | 0 | 0 | pass / pass / pass |
| seed 2 | yes | 0.9476 / 0.447 → the same | 166 / 0 / 0 | 0 | 0 | pass / pass / pass |
| G's | yes | 0.9468 / 0.455 → the same | 166 / 0 / 0 | 0 | 0 | pass / pass / pass |

**Verdict by the rule: the guard is removed.**
- **At the 85 cuts it did nothing:** it returned the prediction on none of the frames it decided after a cut.
- **The failure is one frame.** The seed 0 failure of condition 3 is frame 76 of `2014_Match_Highlights3_clip_00018-2`. The recipe puts that sequence into four cut clips, and the bootstrap counts those four clips as independent: a hole in the rule found after the run, which does not change the verdict.
- **The guard's case on valid** is real (the worst-clip spread falls from 1.80 to 0.31 m), but it has no confirmation on data it was not designed on.

**`final` at the cuts** (pooled, the first second after the cut):
- P-final's `final` is as good as its causal track: AUC5 0.947, p90 0.46 m. The RTS pass does not smooth across a cut.
- B0's `final` drops to AUC5 0.813 and p90 2.71 m, against 0.901 and 1.18 m causal: its Savitzky-Golay pass smooths across the cut.

### 17.3 The guard removed (`ebd8de5`)

- **What went:** the rule, `HomographyFit.predicted`, the helper function `fit.inlier_share()`, `HomographyFilter.rejected` and the annotator label. The per-fit field `inlier_share` of `Fit` and `HomographyFit` is older than the guard, part of the frozen code, and stays. A rejected fit is returned as it is again, as the held-out run measured. `src` equals `caec83f` again, except that a positive `max_age_s` / `backoff_max_s` below one frame counts as one frame.
- **Tests now pin the frozen behaviour:** a rejected fit is returned as it is; the reviewer's straight-marking cut and a cut the old view does not explain both switch on their first frame; returned matrices do not change with later frames.
- **The four frozen rows on valid and calib-valid** equal their frozen records on both tracks, on every frame (`compare_runs_*_noguard_ebd8de5.json`).
- **The causal track's training-run sensitivity** is now a documented limit (ADR 0005, README).
- **The harness** logging rows compute rejection and support themselves; the `*-guard`, `*-g2` and `*-strict` row names now equal the plain rows, and their committed records keep what they measured.

### 17.4 Second reviewer's items 7 and 8

- **7.** The Ultralytics progress bar shows the box metric by name. The old `keys[-1]` would have shown a mask metric for a segmentation run. The pose wording in its docstring and tests is gone; the test fakes a detector metric and a mask metric after it.
- **8.** `HomographyFit.predicted` went with the guard, so there is nothing to export.

## 18. Fifth council review: corrections

- **`evaluate_lines`** smooths with the estimator's own filter settings. Without a filter (`temporal_filter=None`) it scores the per-frame matrices. The test compares the evaluation with an explicit `smooth_homographies` call on a non-default configuration.
- **The `inlier_share` docstring** says that after the gated second pass the share is of the points that passed the gate.
- **The README's time-base limit** gives the cost of a stride (causal AUC5 0.879 at stride 2, 0.850 at stride 5).
- **Record notes:**
  - `guard_evidence.py` ran at `2a861eb` and does not run at the head;
  - section 17.3 now says that only the helper function `fit.inlier_share()` went;
  - section 16 now says that the `*-merge` raw runs were overwritten by the no-guard recheck.

## 19. Fifth council review: the guard's last attempt (`GUARD_RULE.md` part 4)

- **The rule**, written before anything was fetched, trained or run, and the last for this guard: untouched footage (the GSR challenge split) judged against a reference made from the other trainings' accepted fits, with clip-clustered conditions on harm, benefit, stability, the cuts and power. A gate on the reference's quality, measured on valid, comes first.
- **Seeds 3 and 4** (development rows on valid, `results/variance_table_five.json`):

  | weights | causal AUC5 / p90 (m) / D1b p95 (m) | worst clip, causal D1b p95 (m) | final AUC5 / p90 (m) / D1b p95 (m) |
  |---|---|---|---|
  | seed 0 | 0.885 / 1.142 / 0.139 | SNGS-084 0.277 | 0.886 / 1.139 / 0.033 |
  | seed 1 | 0.884 / 1.140 / 0.178 | SNGS-087 2.063 | 0.885 / 1.138 / 0.044 |
  | seed 2 | 0.884 / 1.144 / 0.138 | SNGS-035 0.263 | 0.885 / 1.140 / 0.032 |
  | seed 3 | 0.884 / 1.144 / 0.141 | SNGS-035 0.266 | 0.885 / 1.139 / 0.032 |
  | seed 4 | 0.884 / 1.147 / **0.613** | **SNGS-029 27.580** | 0.885 / 1.141 / 0.033 |
  | G's | 0.884 / 1.143 / 0.141 | SNGS-087 0.451 | 0.885 / 1.141 / 0.033 |

  Over the five package-trained runs, `final` varies by 0.001 in AUC5 and 0.012 m in D1b. The causal track varies by 0.474 m in D1b p95, and its worst clip by 27.3 m: seed 4 puts a wrong fit on the causal track on SNGS-029.
- **The footage:** the GSR challenge split, from Hugging Face (the recorded share is gone), 36 clips, untouched.
- **The reference failed its gate:**
  - the reconstruction of the guard from per-frame logs is exact (0 frames differ from the recorded strict runs);
  - the reference covers 287 of 641 rejected frames on valid, and its distance to GSR's truth camera is median 0.57 m and p90 1.92 m, above the gate's 1.0 m.
- **The run is uninformative and the guard stays removed for good**, as the rule says. The challenge footage was not run.
- **Descriptively, on valid,** the reconstructed guard brings seed 4's worst clip from 27.58 to 0.48 m and seed 1's from 2.06 to 0.56 m. That case is real, but it has no confirmation on data the guard was not designed on.

## 20. Sixth council review: closing corrections

1. **The descriptive guard figures** are now the protocol's D1b p95 (`metrics.score_clip`), written by `guard_challenge.py descriptive` into `results/guard_part4_valid_descriptive.json`.
   - The first version left in the failed frames that have truth.
   - Only seed 0's two cells were wrong: 0.43 → 0.34 m now reads **0.277 → 0.249 m**, 0.15 m and 0.09 m lower.
   - The other cells hold: seed 1 2.063 → 0.555 m, seed 2 0.263 → 0.256 m, seed 3 0.266 → 0.267 m, seed 4 27.580 → 0.483 m, G's 0.451 → 0.270 m.
   - The truth-free variant used by the unrun challenge condition is now named `d1b_p95_truth_free`.
2. **`smooth_homographies` works from the saved result.**
   - `PipelineResult` records the filter settings the per-frame pass ran (`temporal_filter`, `temporal_filter_recorded`; `Pipeline.run` and `evaluate_lines` fill them), and the post-process uses them. An argument overrides one setting.
   - A result made without a filter keeps its per-frame homographies, with a warning, as `evaluate_lines` does. A backward pass of a filter that never ran would score a track the pipeline did not produce.
   - Run-file tests cover a non-default filter and the no-filter case. Both fail on the code before.
   - The four frozen rows, rerun on valid and calib-valid at `a57c7ad`, equal their frozen records on both tracks on every frame (`compare_runs_*_f6_a57c7ad.json`).
   - No notebook output changes: no notebook calls `smooth_homographies`.
3. **The evidence document** (candidate branch) and ADR 0005 now say that position error and line accuracy vary little over the five trainings, with the ranges (`final` p90 spread 3.4 mm, SN-Calib line accuracy@5 0.4656 to 0.4745). Record paths and the identity statement are corrected.
4. **The `inlier_share` docstring** names `FitConfig.inlier_px` (3 px by default).
5. **Records:**
   - `variance_table.py --out` writes `variance_table_five.{md,json}`, regenerated by it;
   - `GUARD_RULE.md` notes that `challenge.zip` came from SN-GSR-2025 and that equality with the 2024 share was checked for `train.zip` and `test.zip` only.

## 21. The published comparison (`LITERATURE_COMPARE.md`)

The literature's own metrics (KpSFR's code, vendored), computed for B0 and P-final on TS-WorldCup (test split and all frames, from the saved tracks) and on the WorldCup 2014 test images (single images), set beside the published tables of KpSFR, Maglo et al. and PnLCalib, with the asymmetries and what cannot be compared. Nothing in `src` changed.
