# Homography hill climb: metrics and protocol (v1, frozen after council rounds M1 to M3)

What is scored: the 3 x 3 frame -> pitch matrix a consumer receives for each frame (`FrameResult.homography`), in a 105 x 68 m pitch. A camera model, distortion or a confidence a candidate keeps inside does not count unless it changes that matrix.

## Terms

- **Truth frame:** a frame with truth. GSR: a labelled frame with a camera and at least one person within 3 m of the pitch. For `lines`, on GSR and SN-Calib alike: at least 4 annotated line classes that run in at least two directions (below that the homography is not determined; SoccerNet's completeness uses the 4-class cut).
- **Failed frame:** no matrix, a non-finite or singular matrix, or a scored point beyond the matrix's horizon.
- **Frame error `e_f`:** mean distance in metres between the true pitch position of each scored point and where the matrix puts its pixel. A failed frame has no `e_f`; each metric says what it gets instead.
- **Point sets:**
  - `feet`: GSR ground-truth box bottom centres of people within 3 m of the pitch, against `bbox_pitch`; the ball is left out (it leaves the plane).
  - `grid`: 22 x 15 pitch points that GSR's camera shows in the frame.
  - `lines`: human-annotated line points, per SoccerNet line class. Goal posts and crossbars are left out (off the plane).
- **Which truth is independent.** GSR's `bbox_pitch` is the box bottom through GSR's annotated camera (pinhole plus radial distortion), and `grid` is that camera without the distortion. Both agree with the camera, not with the world. The line points are the human labels the camera was fitted to. So `feet` measures what consumers need (positions, in GSR's frame of reference), and `lines` is the independent check; both are headline numbers.
- **Aggregation.** Every number is computed per clip, then averaged over clips with equal weight. A percentile is the mean of the per-clip percentiles. A clip with fewer than 50 frames that did not fail takes 10 m in the conditional numbers (A3, diagnostics) instead of dropping out. SN-Calib: per image, then the mean over the images of a view, then the mean of the three views (H1).
- **Intervals.** Bootstrap over clips (GSR) or images (SN-Calib), 2,000 draws, seed 0. Candidate against baseline: paired bootstrap of the difference on the same clips. GSR valid holds too few games to resample games; the per-game table is reported beside every headline number instead.
- **Tracks.** `causal`: what `Pipeline.run` emits, frame t from frames <= t. `final`: after the post-processes a candidate declares, which may read the whole clip (ADR 0002). Each candidate is also scored as `causal` + the baseline's smoother, so an estimator is compared with an estimator and not with a smoother. The hill climb ranks on `final`; `causal` is a guardrail.

## Metrics

### A. Accuracy in metres (GSR)
- **A1 Success@t** for t = 0.5, 1, 2, 5 m: share of truth frames with `e_f < t`; a failed frame is a miss. On `feet`.
- **A2 AUC5:** mean over a clip's truth frames of `max(0, 1 - e_f / 5)`, failed = 0. Error and availability in one number. On `feet`.
- **A3 p90,** failed = 10 m, over all truth frames, on `feet`: the headline tail number. A candidate cannot improve it by dropping its worst frames. **A3b Conditional median and p90** of `e_f` over the frames that did not fail, on `feet` and on `grid` (diagnostic).
- **A4 Capped mean:** mean of `min(e_f, 10)`, failed = 10 m.
- **A5 Point tail:** p95 of single-point errors inside a frame, then the clip mean; failed = 10 m.
- **A6 Regions:** p90 of point errors on a 1 m grid inside the two penalty areas, and on a 2 m grid over the third of the pitch's width farthest from the camera (the side away from GSR's camera position). Pooled over the frames that show at least 5 such points; a failed frame gives each of its points 10 m.
- **A7 Bias** (diagnostic): mean signed error in x and in y on `feet`.
- **A8 Label consistency reference:** GSR's own camera, as the 3 x 3 matrix `_camera_homography` gives, scored on `feet`, `grid` and `lines` with the same code. A reference row in every table, nothing more: it is neither a floor nor a test of significance.
- **A9 Visible area:** over the pitch points of a 1 m grid, the IoU of two sets: the points GSR's camera matrix puts inside the frame and in front of the camera, and those the candidate's matrix does; failed = 0. What the bird's-eye view and the radar show. (The frame's four-corner outline is not used: it has no value whenever a corner is beyond the horizon.)

### B. Accuracy in the image (GSR lines, SN-Calib)
- **B1 Line accuracy@t** for t = 5, 10, 20 px at 960 x 540, ported from SoccerNet's calibration evaluation (`sn-calibration`), with the pitch model's elements projected by the inverse matrix and cut at the matrix's horizon before projection. Per line class: annotated, projected into the frame and every annotated point within t px of the projection: true positive; annotated and projected but a point is farther: false positive; annotated and not projected into the frame: false negative; projected into the frame and not annotated: false positive. Accuracy = TP / (TP + FN + FP), per frame for the headline and the bootstrap, and also summed over the dataset as SoccerNet reports it. A failed frame scores 0. Left and right classes are distinct, so a mirrored fit scores 0. The port is checked against the official code on 10 SN-Calib images.
- **B2 Line distance:** median px from the annotated points to their class's projected element, over frames that did not fail (diagnostic).
- Truth is the human annotation, never a mask a candidate fits to. If GSR's line points turn out to be labelled on key frames and interpolated in between, GSR B1 is scored on the key frames only; this is settled from the data before B0 is scored and recorded. The GSR reader has to be extended to read the pitch line annotations, and the map from SoccerNet's line classes to `SoccerPitch` elements (segments and the three circles, sampled) is written and tested once, before the baseline is scored.

### C. Failure behaviour
- **C1 Availability:** share of truth frames with a matrix. **C1b Fresh share** (`causal` only): share whose matrix comes from this frame's evidence, not a held one; every candidate flags it. **C1c Valid share:** share that did not fail.
- **C2 Gross errors:** share of truth frames with `e_f > 10 m` (flips, folds).
- **C3 Beyond horizon:** share of emitted frames with a scored point beyond the horizon.
- **C4 Longest outage:** the longest run of frames that failed or have `e_f > 5 m`, in seconds, per clip.
- **C5 Cut recovery:** on a frozen list of 20 pairs of GSR valid clips, the second clip's frames following the first clip's last 100. Frames from the cut to the first of 5 consecutive frames with `e_f < 2 m` (median and worst over the pairs; a pair that never recovers counts the second clip's length, 750 frames), and `e_f` p90 over the first 10 frames with failed = 10 m. C4 and C5 are scored on both tracks.
- **C6 Emission without a pitch** (diagnostic): share of SN-Calib images with fewer than 2 annotated line classes that get a matrix.

### D. Time (GSR, every frame)
- **D1 Jitter against the true camera:** fixed image points (a 5 x 3 grid over the lower 60% of the frame) go through the matrix and through GSR's camera matrix (points GSR's camera puts beyond its horizon are left out); the norm of the second difference, over three consecutive frames, of each point's error vector, in metres at 25 fps; median and p95 over points and frames. A triple with a failed frame has no value: **D1 coverage** is the share of triples with one, and a candidate is compared with B0 on the triples both have. The true camera's motion cancels, so real pans and zooms are not counted as jitter.
- **D1b Truth-free jitter:** the same second difference of the matrix's projection alone; also computed for GSR's camera. GSR's camera is itself fitted frame by frame, so D1 could reward copying its noise: a D1 gain counts only when the candidate's D1b is not worse than B0's. If, once B0 is scored, GSR's own D1b is at least half of B0's D1, D1b replaces D1 as the headline number, and the change is recorded.
- **D3 Motion lag:** `e_f` p90, failed = 10 m, on the fifth of truth frames with the fastest true image motion: the mean length, in pixels, of `H(t+5)^-1 H(t) p - p` over the D1 points `p`, with `H` GSR's camera matrix, which counts pan, tilt and zoom.

### E. Self-assessment (diagnostic, only if a candidate gives a confidence)
- AUROC of the confidence for `e_f > 2 m`, and the area under the risk-coverage curve. For the baseline: the line fit's inlier share.

### F. Downstream (GSR identities, ground-truth boxes through the matrix)
- Speed of an identity at frame t: `|x(t+2) - x(t-2)| / (4 / 25 s)`, defined where both frames have a position; the truth uses the same formula on `bbox_pitch`.
- **F1 Speed MAE** over the person-frames where both speeds are defined, m/s, and **F1b coverage:** the share of the truth's defined person-frames where the candidate's is defined too.
- **F2 Distance error:** per identity and clip, relative error of the path length over the frames both have.
- **F3 Implausible speed:** share of person-frames with a predicted speed above 12 m/s.

### G. Cost
- **G1 ms per frame, end to end:** from a decoded 1920 x 1080 BGR array to the matrix, batch 1, frames in order. Includes resizing, every network, RANSAC, masks, refinement, tracking; a whole-clip step is timed over the clip and divided by its frames, and reported separately as well. The pipeline's person boxes are free (the pipeline has them anyway); any other network is counted. Two settings on the GPU workstation (RTX 4070 Ti SUPER): `gpu` (CUDA synchronised before each timestamp) and `cpu` (no GPU, 4 threads). 50 warm-up frames, then the same 500 frames from 3 named clips, 5 runs; p50 and p95 of the median run, and the lowest and highest p50 of the five.
- **G2:** peak VRAM and RAM, weight size, start-up time, GPU-hours of training (at most 30 per candidate).

### H. Generality
- **H1** B1 on SN-Calib valid by view: images with 4, with 5 to 6, and with 7 or more annotated line classes; and the worst of the three.
- **H2** TS-WorldCup test (video, homography truth, 105 x 68 template): A3b on `grid`, and IoU_part as Claasen and de Villiers define it, on the A9 point sets. Reported for B0 and the final candidate; never used for a choice or for the confirmation.
- **H3** (diagnostic) one GSR valid clip at 720p against its 1080p result.

### I. Engineering (judged by the council, not measured)
- New dependencies, lines of code, number of tunables, and fit to the package (ADR 0001, 0002).
- Determinism is measured: 3 inference seeds (`cv2.setRNGSeed`, torch), spread of AUC5.

## What changes in today's evaluator
- `under_*`, median, p90 are over scored frames only, so abstaining on hard frames improves them: A1 to A5 count failed frames; A3b stays as the conditional view.
- `mean_error_m` drops infinite errors: replaced by A4.
- `jitter_m` has no time unit and counts steps across a held matrix or a cut: D1.
- `availability` counts a held matrix: C1b and C1c beside it.
- Frames are pooled, so clips with more scored frames weigh more: per-clip aggregation.
- A clip with calibration hides its people row: every point set is always scored.
- GSR's line annotations are not read: the reader is extended (B).

## Headline (on `final`, GSR valid unless stated)
1. **AUC5** (A2, `feet`), up.
2. **p90, failed = 10 m** (A3, `feet`), down.
3. **Line accuracy@5** (B1): the mean of GSR valid and of SN-Calib valid (itself the mean of the three views), up.
4. **Jitter p95** (D1, on the triples shared with B0; D1b under the rule above), down.
5. **ms per frame `gpu`, p50** (G1), down.

Numbers 1 to 4 are quality, number 5 is cost. Minimum effects: AUC5 +0.02; p90 -10% of B0's value, fixed once B0 is scored; line accuracy +2 points; jitter -20%; cost -20%. "Improves" means by at least the minimum effect, with the 95% interval of the paired difference excluding 0 (for cost: the candidate's highest p50 of five runs is below B0's lowest). "Worse" means the point estimate is worse by more than half the minimum effect.

A candidate beats the baseline when every guardrail holds and either
- (a) a quality number improves, no quality number is worse, and cost is at most 1.25 x B0; or
- (b) cost improves and no quality number is worse.

Among candidates that beat the baseline: the highest AUC5; candidates within 0.02 of it are ordered by cost.

## Guardrails (against B0, the baseline re-measured with this protocol)

Every limit is checked on B0 first. A fixed limit that B0 itself misses is replaced, before any candidate is scored, by "not worse than B0", and the change is recorded.

| Guardrail | Limit |
|---|---|
| Availability (C1), valid share (C1c), jitter coverage (D1), speed coverage (F1b) | no more than 1 point below B0 |
| Gross errors (C2) | no more than 0.3 points above B0 |
| Beyond horizon (C3) | at most 0.5% |
| Motion lag (D3) | at most 10% above B0 |
| Regions (A6), each | at most 10% above B0 |
| Visible area (A9) | no more than 2 points below B0 |
| Worst view, line accuracy@10 (H1) | no more than 2 points below B0 |
| Speed MAE (F1) | at most 5% above B0 |
| Implausible speed (F3) | no more than 0.1 point above B0 |
| Cut recovery (C5), `final` and `causal` | median within 0.5 s; the worst pair not worse than B0's |
| Cost `cpu` (G1) | at most 1.25 x B0 |
| Cost `gpu` (G1), VRAM | at most 40 ms per frame, 6 GB |
| `causal` track | AUC5 no more than 0.01 worse and p90 no more than 5% worse than B0's causal track; D3 within its limit above |
| Seeds | AUC5 spread over 3 seeds at most 0.005 |

## Protocol
- **Training:** GSR train, SN-Calib train and external data. Never GSR valid or test, SN-Calib valid or test, TS-WorldCup test, or images of their games where the game can be identified; the training manifest (file list and hash) is saved with the weights. Published weights whose training data is not known to exclude those sets are a reference row only: a candidate built on them is retrained here before it can be chosen. B0's keypoint model was trained here on GSR train and SN-Calib train (its manifest is beside the weights).
- **Development and every choice:** GSR valid (58 clips, every frame) and SN-Calib valid.
- **Held out:** GSR test and SN-Calib test, plus TS-WorldCup test as an outside report (H2). Scored for B0 now and for the final candidate once. The final candidate is confirmed when it beats B0 on GSR test and SN-Calib test by the same rule; otherwise the result is reported as not confirmed, and no other candidate is chosen from the held-out numbers.
- **Evaluator self-test:** on the synthetic clip the true matrices score 0 on every error in metres and pixels (A3, A4, A5, A6, B2, D1) and 1 on A1, A2, A9 and B1; a known offset scores that offset; a mirrored matrix scores 0 on B1.
- **Same inputs for every candidate:** one cached set of decoded frames and of the package detector's boxes. Line refinement and any person mask use those boxes, never the ground-truth boxes; scoring uses the ground-truth boxes.
- **B0** is today's best configuration, frozen in a file before it is scored, with the commit and the weights' hash: keypoint model `pitch_yolo11m_pose.pt` at 960 on a square canvas, keypoint threshold 0.3, RANSAC 2 m, `smoothing_window=1` (the smoother cannot undo the estimator's causal average), `max_age=50`, line refinement with its default thresholds, and `smooth_homographies` with its defaults on `final`. Two reference rows beside it: B0-kp (keypoints only) and B0-default (the package defaults: `smoothing_window=3`, no refinement, no post-process).

## Traps and the check for each
| Trap | Check |
|---|---|
| Abstaining on hard frames, or failing whole clips | A1 to A5 count failures; D1 on shared triples with a coverage guardrail; C1 |
| Holding a stale matrix | C1b, D3, C5 (D1 does not see a frozen matrix on a steady pan) |
| Over-smoothing | D3 beside D1; the shared-smoother score |
| Good where players stand, wrong near goals or the far side | A6, A9, B1 |
| Mirrored or flipped fits that still match the lines | B1 with left and right classes, C2 |
| Agreeing with GSR's camera instead of the world | B1 on human line points, SN-Calib, H2, A8 |
| Tuning on valid across many candidates | held out scored once, with a confirmation rule |
| Future frames in the causal track | tracks kept apart |
| Cost hidden in batching, the GPU or a cache | G1 end to end, batch 1, `cpu` |
| Gains on the main camera, losses on close-ups | H1 worst view |
| A score from a better mask or box, not a better matrix | one cached detector output for all |
| A guess on an undetermined frame | `lines` truth frames need 4 line classes in two directions; C6 |

## Council record

| Reviewer | M2 (draft 1) | M3 (draft 2) |
|---|---|---|
| GPT Sol (gpt-6.1-sol) | 6/10 | 7/10 |
| Claude Opus (claude-opus-5-5) | 6.5/10 | 7.5/10 |
| Grok (grok-4.7, standing in for GLM: Cursor's GLM quota is used up until 2026-12-01) | 6/10 | 7/10 |

v1 applies the M3 findings: the unconditional p90 as headline 2, jitter on shared triples with a coverage guardrail and the D1b rule, the visible-area IoU on grid points, B1 ported from the official evaluation with exact TP / FP / FN, the key-frame rule for GSR lines, a full B0 configuration with `smoothing_window=1`, the rule for published weights, cost over five runs, and the wording fixes. Three rounds is the council's limit, so v1 was not scored again.
