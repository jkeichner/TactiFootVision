# The guard on fresh data: the rule, fixed before any run on it

Written on 2026-11-16 and committed before any method ran on the data below. So far the data has been downloaded, and its truth converted and checked on its own (`ts_worldcup.py check`: contact sheet and white-line overlap). Nothing below changes after the first run.

## What would be adopted

The guard of `REPORT.md` section 13.3 (`hbench.methods.package._guarded_estimator`), as the package's default behaviour.
- **The rule it adds.** On a frame whose fit the filter rejects without a reset, the frame's own line points decide what is returned:
  - when at least half of them lie within the fit's `inlier_px` of their markings under the filter's prediction, the prediction is returned;
  - otherwise, the fit is returned, as now.
- **What it changes.** Only the causal track. The filter's state, gate, resets and RTS pass are unchanged, so `final` is identical by construction.
- **No tunable.** The distance is the fit's own and one half is the majority. Nothing is tuned on the data below.

## The fresh data: TS-WorldCup

- **What it is.** Chu et al., CVsports 2022, `github.com/ericsujw/KpSFR`: 43 broadcast sequences of the 2014 and 2018 World Cups, 80 to 95 frames each, 3,812 frames with a homography per frame. All 43 sequences are used (its train/test split is irrelevant here: nothing is trained on it). Source and sha256 are in `results/ts_worldcup/data.json`. Nothing in this project has read it before; other tournaments and broadcasters than SoccerNet's.
- **Conversion** (`ts_worldcup.py`):
  - frames are resized from 1280 × 720 to 1920 × 1080;
  - the truth becomes `diag(105 / 114.83, 68 / 74.37, 1) @ H @ diag(2/3, 2/3, 1)`: 1080p pixels to corner metres, near touchline at y = 68, the harness's convention.
  - Checked before this rule: on the contact sheet the markings sit on the pitch lines, and on 37 of 43 middle frames the truth's markings overlap the white pixels more than the same truth shifted by 2 m along or across (mean 0.48 against 0.18 and 0.28).
- **Frame rate.** Not stated by the dataset. 25 fps is assumed (one filter step per frame): consecutive frames move 8.0 px (median, D1 points, 1080p), against 9.0 px for GSR valid at 25 fps.
- **Scoring: the frozen `metrics.score_clip`, unchanged.** Each sequence's "people" are the points of the harness's pitch grid (`metrics.GRID`, 22 × 15) that the truth puts inside the frame.
  - **Position:** AUC5 and p90 (failed = 10 m) are the mean error of the visible grid points per frame. This is the `A3b_grid` statistic with failures counted.
  - **Jitter:** D1 p95 is jitter against the truth on consecutive frames; D1b p95 is truth-free jitter.
  - **Availability:** C1.
  - **Not scored:** line accuracy (no line-label truth) and the F metrics (no motion of people).
  - **Aggregation:** per sequence, then the mean over the 43 sequences (`METRICS.md`).

## Rows

All rows run live on the resized frames: once each, every frame, both tracks.

| Row | weights | behaviour |
|---|---|---|
| B0 | the keypoint model (`models/`), the detector for its line mask | the reference; runs from the checkout `hjoint-g-cost` (`20bffc2`), the last code that has the keypoint estimator |
| P-final, P-final-seed1, P-final-seed2, P-final-gweights | seeds 0, 1, 2, G's | the frozen behaviour (the current code, frame-identical to the freeze on valid) |
| P-final-guard, P-final-seed1-guard, P-final-seed2-guard, P-final-gweights-guard | the same four | with the guard |

A row that crashes on a sequence is fixed and rerun only if the fix cannot change any matrix; the crash is reported.

## Reading rule

For each set of weights w (seeds 0, 1, 2 and G's), the guard row against the frozen row with the same weights, on TS-WorldCup, **causal** track:

1. **Jitter not higher beyond noise.** Look at the difference guard − frozen of the mean over sequences, for D1b p95 and for D1 p95. Its 95 % paired bootstrap interval (2,000 draws over the 43 sequences, seed 0) must not lie entirely above 0.
2. **Position error not worse beyond the protocol's minimum effects** (point estimates of the mean over sequences):
   - AUC5 guard − frozen ≥ −0.020;
   - p90 guard − frozen ≤ +0.243 m.
3. **The worst sequence's jitter not worse.** The largest per-sequence causal D1b p95 with the guard is at most the largest without it, plus 0.005 m (rounding).

- **Sanity check, before anything is read.** The `final` tracks of each guard row and its frozen row must be identical on every frame. If they are not, the guard is not what is described above: stop, nothing is adopted, and the cause is reported.
- **Adopted** when conditions 1 to 3 hold for all four sets of weights. That includes the case where the guard only matches the frozen behaviour on TS-WorldCup, because what it is for is robustness to the training run. That robustness is shown on valid (`REPORT.md` 13.3):
  - the causal D1b p95 spread over seeds 0 to 2 falls from 0.039 to 0.005 m;
  - the spread of the worst clip falls from 1.80 to 0.10 m.

  Those valid records are fixed and are not rerun for this decision.
- **Rejected** when any set of weights fails condition 1, 2 or 3. Then `src` stays as it is, and the result is documented.

**What TS-WorldCup cannot test.** Its sequences are single shots, with no cuts. The guard's behaviour at a cut rests on valid (the 20 C5 pairs: first second after the cut unchanged, AUC5 0.866 with and without it) and on the tests that would come with it in `src`.

## Reported beside the decision, not part of it

These are the first numbers for this estimator on footage from other tournaments and broadcasters than SoccerNet's. They are reported plainly, whatever they show:
- B0 and P-final (seed 0, the frozen behaviour), both tracks: AUC5, p90, D1 p95, D1b p95 and availability;
- the same for the other rows.

This is an external check, not part of the protocol's verdict.

---

## Part 2, 2026-11-16: the guard corrected after the third council review (written before the corrected guard was run)

The text above is unchanged. This part records what was wrong, the evidence, and the corrected rule, written before the corrected guard was implemented or run.

### What was wrong

- **The rule of part 1 took majority support for the prediction as proof that the view had not changed.** It never compared that support with the fresh fit's.
- **The reviewer's counterexample.** Straight markings parallel to a camera shift keep fitting the old matrix after a real cut. With ideal points of the straight markings only, and a cut to the same camera moved 8 m along the pitch, the old prediction explains 0.565 of the new frame's points and the fit 1.000. The part 1 guard returned a matrix 8 m wrong on the first two frames after the cut.
- **The evidence shows it happens on real data too** (`guard_evidence.py`, `results/guard_evidence.json`). Over every frame the filter rejected without a reset on GSR valid, its 20 cut pairs included, the part 1 guard handed the prediction to 20 frames of a real change (a cut, or a fast camera change the filter lags).
- **Where that guard lived:** `HomographyEstimator.update` in `src/tactifoot_vision/pitch/homography.py` (since `ccf0ddb`), with `fit.inlier_share` and `HomographyFilter.rejected`. The harness subclass `hbench.methods.package._guarded_estimator`, cited in part 1, was deleted then.
- **Part 1's condition 1 could not fail on TS-WorldCup.** The guard changed one sequence of 43. A bootstrap draw leaves that sequence out with probability (42/43)^43 ≈ 0.36, so the lower bound of the 95 % interval is 0 by construction. On that sequence, jitter against the truth rose for three of the four sets of weights: seed 1 +0.35 m, seed 2 +0.05 m and G's +0.40 m; seed 0 fell by 0.02 m.

### The evidence

Every frame the filter rejected without a reset, the four sets of weights, GSR valid with its cut pairs and TS-WorldCup. Each row compares the share of the frame's own selected points that each matrix puts within `inlier_px` (same points, same distance), and each matrix's error against the truth (visible grid points).

| data | kind (by the truth) | frames | prediction's share, median | fit's share, median | fit explains more | equal | prediction explains more |
|---|---|---|---|---|---|---|---|
| valid | wrong fit (fit > 2 m off, prediction under half of that) | 64 | 0.898 | 0.563 | 2 | 0 | **62** |
| valid | change (prediction > 2 m off, fit under half of that) | 178 | 0.013 | 0.964 | **177** | 1 | 0 |
| valid | both within 2 m | 51 | 0.913 | 0.903 | 20 | 3 | 28 |
| valid | other (both off, or no truth) | 105 | 0.566 | 0.830 | 78 | 5 | 22 |
| TS-WorldCup | both within 2 m | 14 | 0.969 | 0.976 | 9 | 4 | 1 |
| synthetic (the reviewer's case) | change | 1 | 0.565 | 1.000 | 1 | 0 | 0 |

- **The two sides separate.** A wrong single fit explains its own frame's points worse than the prediction does (62 of 64; median difference −0.33). The first frames of a real change are explained better by the fit (177 of 178, and the reviewer's case).
- **The exceptions are marginal** and involve no cut:
  - one tie on a change frame (SNGS-093, seed 2), where the prediction is 2.05 m off and the fit 0.56 m;
  - two wrong fits the fit explains slightly better (SNGS-084, seed 1), where the prediction itself is 2.0 and 2.3 m off.

### The corrected rule (no tunable)

On a frame the filter rejects without a reset, the prediction is returned only when it explains at least as many of the frame's points as the fit does: the share within `FitConfig.inlier_px`, on the same selected points. Otherwise the fit is returned, as before the guard.
- **No tunable.** The comparison is between the two matrices on the same evidence, and the inlier distance is the fit's own. Part 1's majority condition is dropped: adding it changes no frame of the evidence above.
- **Ties go to the prediction.** When the evidence cannot tell the two apart, the filter's track is kept.
- **On the evidence above** (an evaluation on data already looked at, not a confirmation), the corrected rule:
  - replaces 62 of the 64 wrong fits (part 1: 63);
  - gives the prediction to 1 change frame, the tie (part 1: 20);
  - lowers the mean error of the returned matrix on rejected frames from 5.07 m (no guard) and 2.50 m (part 1) to 2.06 m.

### What it must satisfy (tests in `src`)

1. The reviewer's case returns B on the first frame after the cut (straight markings, an 8 m shift).
2. A cut where the old view explains nothing switches at once.
3. A wrong single fit in a steady view, which explains the frame's points no better than the prediction, is not returned.
4. Causality: changing a later frame moves no earlier output.

### How it is judged

- **The four rows on valid and calib-valid:**
  - `final` must equal the frozen records on every frame;
  - reported: the causal table over seeds 0, 1, 2 and G's, the worst clip included, and the first second after a cut.
- **TS-WorldCup under part 1's reading rule** (conditions 1 to 3 and the `final` identity), for the four sets of weights.
  - This is data already used once, for part 1. Nothing was tuned on it, and the corrected rule has no tunable, but it is not fresh any more.
  - Condition 1 is only informative if more than one sequence changes. The number of changed sequences is reported beside it.
- **Keep or drop.**
  - Kept as the package default if all four sets of weights pass on TS-WorldCup, and if valid still shows the seed spread of causal jitter closing.
  - Otherwise the options are a guard restricted to ties, or no guard with the training-run sensitivity of the causal track documented as a limit. The choice is then made with numbers.

**Where the guard lives** (2026-11-16, after part 2 was implemented at `7279383`): `HomographyEstimator.update` in `src/tactifoot_vision/pitch/homography.py`, using `fit.inlier_share` and `HomographyFilter.rejected`, marking such frames with `HomographyFit.predicted`. The results of part 2 are in `REPORT.md`, section 15.

---

## Part 3, 2026-11-16: the corrected guard at real cuts on fresh footage (written before any run on the cut set)

Parts 1 and 2 are unchanged.

**Where the part 2 rule came from.** It was derived from the frames the filter rejected on GSR valid, its 20 cut pairs included, and from the 14 rejected frames of TS-WorldCup's single sequences (all of them views within 2 m on both sides, with no cut). It has never seen a cut on footage it was not designed on. TS-WorldCup has none, but joining two of its sequences end to start makes a real hard cut with a truth homography on both sides.

### The cut set (fixed recipe, nothing left to choose)

- **Order.** The 43 sequences sorted by name (`ts_worldcup.sequences()`), s_0 to s_42.
- **Pass 1:** s_i followed by s_{i+1}, for i = 0 to 41: 42 cuts. Neighbours in sorted order often come from the same source video.
- **Pass 2:** s_i followed by s_{(i+21) mod 43}, for i = 0 to 42: 43 cuts, mostly between matches.
- **A cut clip** is every frame of the first sequence, then every frame of the second, at 25 fps, with the truth of each frame, scored exactly as in part 1.
- **Its make-up**, from the truth alone, before any run:
  - 85 cuts, 13 of them within one source video (the name before `_clip`);
  - 16 cuts join views whose pitch positions under the 15 D1 image points are less than 10 m apart on average (3 under 5 m; median 21.6 m). These are the cuts a guard could hide.
- **The first second after the cut** is the first 25 frames of the second sequence.

### Rows

Each runs live on every cut clip, both tracks:
- **The four sets of weights (seeds 0, 1, 2, G's) with the guard:** the package as it is. These run through the logging rows (`P-gdiag-*`), so every frame the filter rejects is listed with both matrices.
- **The same four without the guard** (`P-noguard-*`): a harness subclass that returns the rejected fit as the frozen behaviour did, wherever the package returned the prediction. It is checked first on TS-WorldCup's single sequences, where its causal track must equal the frozen runs (`P-final`, ... at `26f3d25`) on every frame.
- **B0, for reference** (from `hjoint-g-cost`, as before).

### Reading rule (per set of weights: with against without the guard, causal track)

1. **The first second after the cut**, pooled over all 85 cuts' post-cut frames (frame errors, failures at 10 m):
   - the guard's AUC5 is not below the no-guard run's by more than 0.005;
   - its p90 is not higher by more than 5 %.
2. **Hidden changes.** Among the post-cut frames on which the guard decided (frames the filter rejected without a reset), count those where it returned the prediction while the fit was better against the truth by more than 1 m. They must be at most 1 % of the decided post-cut frames. Every decided post-cut frame is listed with both errors.
3. **Away from the cuts nothing gets worse beyond part 1's conditions 1 to 3.** These are scored on each cut clip with its first second after the cut left out of the truth. The number of clips that change is reported beside condition 1: with few changed clips it cannot fail.

**Before anything is read:** `final` must be identical with and without the guard on every cut clip, as in part 1.

**Verdict:**
- **The guard stays** as the package's behaviour when 1 to 3 hold for all four sets of weights.
- **Otherwise it is removed from `src`.** The frozen behaviour returns, and the causal track's sensitivity to the training run becomes a documented limit.
- **Nothing is tuned.** This data has not been seen as cuts; the single sequences it is made of were used in parts 1 and 2.

**Reported beside the verdict:** `final` at the cuts, B0 included, on the first second after each cut (AUC5 and p90 pooled). The RTS pass must not smooth across a cut: a `final` that does would show a large error there.

### Amendment to parts 2 and 3, 2026-11-16 (the owner's decision after the fourth council review; before any part 3 run)

**A tie goes to the fit.** The prediction is returned only when it explains strictly more of the frame's points than the fit.

- **Why.** The behaviour without the guard is the one the held-out run measured, so the guard departs from it only when the frame's own evidence strictly favours the prediction.
- **On part 2's evidence** this loses none of the 64 wrong fits (none is a tie) and removes the one change frame the prediction was given (SNGS-093, frame 583, seed 2: a tie, prediction 2.05 m off, fit 0.56 m).
- **The promise becomes exact.** A change whose new view the fit explains at least as well as the prediction is never hidden.
- **Part 3 tests this strict rule.** No part 3 run had been made with the tie going to the prediction: the first batch was stopped while it ran the no-guard rows on the single sequences, which the rule does not affect. Part 3's text is otherwise unchanged.

### Part 3 result, 2026-11-16: the guard is removed

`guard_cuts.py`, `results/ts_worldcup/cuts.{json,md}`, strict rule.

- **`final` is identical** with and without the guard on all 85 cut clips, for all four sets of weights.
- **The no-guard rows equal the frozen runs** on every frame of the single sequences.
- **Condition 1 (the first second after the cut)** holds for all four sets of weights. The guard returned the prediction on none of the 166 post-cut frames it decided per set of weights, so pooled AUC5 and p90 are identical.
- **Condition 2 (hidden changes)** holds: 0 frames.
- **Condition 3 (away from the cuts)** fails for seed 0: D1 p95 +0.012 m, 95 % interval [+0.003, +0.024], entirely above 0. It holds for the other three sets of weights, which change nothing.
  - The seed 0 change is one frame, frame 76 of `2014_Match_Highlights3_clip_00018-2`. The recipe puts that sequence into four cut clips, and the bootstrap counts those four clips as independent.
  - That is a hole in this rule, found after the run. It does not change the verdict.

**Verdict by the rule: the guard is removed from `src`.** The frozen behaviour (a rejected fit returned as it is) is the package's again. The causal track's sensitivity to the training run is a documented limit (ADR 0005, README).

---

## Part 4, 2026-11-16: the strict guard on untouched footage (written before anything below was fetched, trained or run)

**This is the last rule for this guard in this work.** Whatever it gives is final: the guard returns to the package, or it stays out for good with its limit documented.

### What is tested

The strict guard of part 2 with the amendment. On a frame the filter rejects without a reset, the filter's prediction is returned only when it puts strictly more of the frame's own line points within `FitConfig.inlier_px` of their markings than the fit does; otherwise, a tie included, the fit is returned.

The guard changes nothing but the matrix returned on such a frame: the filter's state, the fits and the RTS pass do not depend on it. So its causal track is computed from a run of the package without it that logs, for every processed frame:
- the fit, when fresh;
- whether the filter rejected it without a reset;
- the prediction;
- both supports.

`final` and availability are therefore identical with and without the guard by construction.

**Check before the footage is run:** on GSR valid, the reconstructed guard track must equal the recorded `*-strict` causal tracks (seeds 0, 1, 2 and G's, `ce598bd`) on every frame. If it does not, the reconstruction is wrong and is fixed before anything else.

### The footage

- **What:** the challenge split of SoccerNet GSR (`gamestate-2024`, `challenge.zip`). It has the same broadcasts as the other splits and no labels, and nothing in this work has read it.
- **How it is fetched:** from the share the other splits came from (`data/SoccerNetGS/fetch_log.jsonl`), with at least 5 attempts and 10 to 30 s pauses, into the store's `external/gsr_challenge/`, keeping every frame and at least 40 GB free.
- **If it cannot be had,** the report names what broadcast video at full resolution and untouched can be had. If nothing can, the guard stays removed and this part ends.
- **The clips** are taken in sorted order, every frame, at 25 fps.
- **The cut set.** The sorted clips c_0, c_1, ... are joined into the disjoint pairs (c_0, c_1), (c_2, c_3), ... (a last odd clip is left out), each pair being every frame of the first clip, then every frame of the second. Each source clip occurs in one cut clip only.
- **The unit** of every interval is the source clip: a bootstrap over source clips (2,000 draws, seed 0).

### More training runs, before the footage is looked at

- **The runs:** seeds 3 and 4 of the declared recipe, trained through `tv.train` exactly as seeds 1 and 2.
- **Scored** on GSR valid and SN-Calib valid as development rows (`P-final-seed3`, `P-final-seed4`), so the variance table has five package-trained runs and G's.
- **All six sets of weights** run on the challenge footage.

### The reference (there is no truth on the footage)

The RTS track leans toward the prediction on rejected frames, so it cannot judge the guard. A wrong single fit is specific to one training run, so the other runs give an independent estimate.

- **Distance between two matrices:** the mean pitch distance of the 9 image points (x = 200, 960, 1720; y = 600, 800, 1000 at 1920 × 1080) under the two matrices.
- **The reference** for a frame that set w's filter rejected is built from the other five sets' fits on that frame that are fresh and that their own filter did not reject. Of those, take the ones within 1.0 m (the largest distance over the 9 points) of the coordinate-wise median of all of them.
  - A reference exists when at least 3 fits remain.
  - It is the coordinate-wise median of the remaining fits' 9 pitch points.
  - Coverage, the share of rejected frames with a reference, is reported per set of weights.
- **Its quality,** measured on GSR valid before the challenge run and entered into this part as a dated amendment before that run:
  - for the rejected frames of the six sets on valid that have a reference: the reference's distance to GSR's truth camera on the same 9 points (median, p90, share under 1 m);
  - **gate:** if that p90 exceeds 1.0 m, the reference cannot resolve the 1 m margin below, the run is uninformative, and the guard stays removed.

### Conditions (all on the challenge footage)

Let **P** be the frames on which the guard returns the prediction and a reference exists. For each, e_p is the prediction's distance to the reference and e_f the fit's.

1. **Harm.** A frame of P is harmful when e_p > e_f + 1.0 m.
   - Pooled over the six sets of weights: at most 5 % of P.
   - Per set of weights: at most 10 % of its frames in P, or at most 2 frames when it has fewer than 20.
2. **Benefit.** Pooled over P, the share of frames with e_p < e_f − 0.25 m, minus the share with e_p > e_f + 0.25 m (0.25 m: the protocol's minimum effect on p90, rounded), must be above 0 with the 95 % clip-clustered interval's lower bound above 0.
3. **Stability across trainings.** Per set of weights, take the largest per-clip causal D1b p95 (the worst clip) on the single clips, without and with the guard. Over the six sets, with the guard:
   - the spread (largest minus smallest) must not grow;
   - the mean must fall.
4. **At the cuts,** in the first 25 frames after each cut of the cut set:
   - every frame the filter rejects is listed, with what was returned and both distances to the reference;
   - among those in P, harmful frames (as in 1) are at most 5 %, or at most 1 frame when there are fewer than 20;
   - the frames on which the prediction was returned without a reference are counted and listed too.
5. **Power.** If P has fewer than 40 frames on the single clips, pooled, the run is uninformative and the guard stays removed.
6. **`final` and availability** are identical by construction (above); the reconstruction check on valid must hold.

### Verdict

- **All of 1 to 6 hold:** the strict guard returns to `src` as the default.
  - In `src`: a tie goes to the fit, `HomographyFit.predicted` marks a guarded frame, and tests cover both cut cases and the tie.
  - The four frozen rows are rerun on valid and calib-valid: `final` must equal the frozen records, and `causal` the `*-strict` rows.
  - ADR 0005, the README and the evidence document say which numbers belong to which behaviour.
  - The candidate branch gets the same code.
- **Any condition fails, or the run is uninformative:** the guard stays out, its limit stays documented, and the documents record this attempt in a few lines.
- **Nothing is tuned** on the challenge footage.

### Part 4 amendment and result, 2026-11-16 (before any run on the challenge footage)

- **The footage was fetched.** The share recorded in `fetch_log.jsonl` answers 404. The same files are on Hugging Face (`SoccerNet/SN-GSR-2025`), where `test.zip` and `train.zip` carry the sha256 that `fetch_log.jsonl` records. `challenge.zip` (sha256 `4368c1a5…`, 36 clips of 750 frames, no labels) is in `<store>/external/gsr_challenge/`, recorded in its `fetch_log.jsonl`.
- **Seeds 3 and 4 were trained** (38 minutes each) and scored on valid.
- **Reconstruction check** (`results/guard_part4_valid.json`): the guard track rebuilt from the `P-ref-*` logs equals the recorded `*-strict` causal tracks on every frame (0 of 60,500 frames differ, for each of seeds 0, 1, 2 and G's).
- **The reference's quality on valid:**
  - 641 frames rejected over the six sets of weights; 287 have a reference (coverage per set: seed 0 18/82, seed 1 77/145, seed 2 22/74, seed 3 33/87, seed 4 94/156, G's 43/97);
  - on the 263 of them that have a truth camera, the reference's distance to it is median 0.57 m and p90 1.92 m, with 68 % under 1 m.
  - (GSR's truth camera is itself rebuilt from player boxes, so part of that distance is the truth's own error; this run cannot separate the two.)
- **The gate fails:** the p90 of 1.92 m exceeds 1.0 m. The reference cannot resolve the 1 m harm margin, so the run is uninformative. **By this rule, the last for this guard, the guard stays removed.** The challenge footage was not run, and it stays untouched.

**For the record, deciding nothing** (`results/guard_part4_valid_descriptive.json`, valid, development): the reconstructed guard's worst-clip causal D1b p95 per set of weights, without → with:

| seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | G's |
|---|---|---|---|---|---|
| 0.277 → 0.249 m | 2.063 → 0.555 m | 0.263 → 0.256 m | 0.266 → 0.267 m | 27.580 → 0.483 m | 0.451 → 0.270 m |

*Corrected 2026-11-16 (sixth council review).* These figures are now the protocol's D1b p95 (`metrics.score_clip`, written by `guard_challenge.py descriptive`). The first version left the failed frames that have truth in, unlike `metrics.jitter`. Only seed 0's two cells were wrong: they read 0.43 → 0.34 m (0.15 m and 0.09 m too high). The other cells agree at the precision they gave.

*2026-11-16 (sixth council review).* Part 4 named `gamestate-2024`'s `challenge.zip`. The file fetched is `SoccerNet/SN-GSR-2025`'s `challenge.zip`, from the Hugging Face copy. Its equality with the 2024 share was checked by sha256 for `train.zip` and `test.zip` only; for `challenge.zip` there was no 2024 hash to compare with, since the share is gone. No run was made on it.
