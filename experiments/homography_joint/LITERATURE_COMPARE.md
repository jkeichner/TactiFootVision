# Our homography against the published sports-field registration results

Asked by the owner: which published results our numbers can be set against. This file computes the literature's own metrics for B0 and P-final, using the literature's own code, on the two public datasets the papers report: TS-WorldCup and WorldCup 2014. It also lists what cannot be compared. Nothing in `src` changed, and the candidate branch was not touched.

Script: `literature_compare.py` (commands `tswc`, `tswc-recheck`, `wc14-check`, `wc14-run`, `wc14-score`, `table`). Records: `results/literature/{tswc.json, tswc_recheck.json, wc14.json, wc14_data.json, wc14_conversion_check.jpg, table.md}`. Per-frame TS-WorldCup values: `<store>/joint/literature_tswc_per_frame.npz`.

## Summary

- **TS-WorldCup test (887 frames).** P-final has never seen World Cup footage. It matches or beats the best published rows that were fine-tuned on TS-WorldCup train:
  - IoU_part 98.6 / 98.9;
  - IoU_whole 96.6 / 97.2;
  - projection error 0.22 / 0.18 under KpSFR's convention, or 0.20 / 0.17 under NBJW's;
  - one exception: its reprojection error, 0.0058 / 0.0052, is slightly worse than PnLCalib's 0.005 / 0.005.

  Against the only published rows not trained on TS-WorldCup (KpSFR's block trained on WorldCup 2014), the projection error is half theirs: 0.22 against 0.45. B0 is also at the published level (0.26 / 0.21).
- **TS-WorldCup, all 3,812 frames.** P-final gives the same numbers as on the test split (0.22 / 0.18). B0 drops (0.43 / 0.24). No published row exists here, because the papers train on the other 2,925 frames.
- **WorldCup 2014 test (186 single images, no temporal help).** P-final answers 185 of the 186 images. On those it is level with PnLCalib SV+PnL, the best published row, which was fine-tuned on WorldCup 2014:

  | Metric | P-final | PnLCalib SV+PnL |
  |---|---|---|
  | IoU_part | 96.9 / 98.1 | 97.0 / 98.2 |
  | IoU_whole | 93.7 / 95.6 | 93.4 / 95.5 |
  | Projection (NBJW convention) | 0.56 / 0.38 | 0.60 / 0.42 |
  | Reprojection | 0.014 / 0.010 | 0.014 / 0.010 |

  B0 answers 180 of the 186 and is clearly worse on single images (projection error 1.75 / 0.61 under KpSFR's convention).
- **A difference in the second decimal is not a ranking.**
  - The published rows give no intervals.
  - The truth annotations of both datasets carry errors of their own. Claasen & de Villiers re-annotated them (CARWC) for this reason.
  - The projection error samples random points.
- **The asymmetries cut both ways** (section 4).
  - Against us: the published methods trained on the target distribution, and we did not.
  - For us: on TS-WorldCup P-final uses past frames (`causal`) or the whole sequence (`final`). The published rows are per-frame estimates. The WorldCup 2014 rows have no temporal help on either side.

All values below are mean / median. Projection errors are in each paper's own "metres" (section 1). Reprojection errors are a fraction of the image height.

## 1. The metrics, checked against the code

All four papers say they use the metric definitions of Chu et al. (KpSFR):

- PnLCalib: "we adopt the approach outlined in [8]", with a 115 × 74 yd template.
- Maglo et al.: "We use the publicly available implementation of Chu et al. … The size of the soccer pitch … is 100 by 60 m".
- Claasen & de Villiers: KpSFR's definitions, with changes.

The implementation followed is **KpSFR's `metrics.py` at commit 3d4b796**, vendored in `reference/kpsfr_metrics_3d4b796.py` (MIT licence). The only changes are to arguments: the image and template pictures, which fed only the visualisation, are removed, and an option returns the projection points. The same four functions are in `model/metrics.py` of NBJW (commit bd993b3) and of PnLCalib (commit 4208886). A diff shows them identical to each other, and their computational core identical to KpSFR's.

**Matrix form.** Truth and prediction are 3 × 3 matrices from 1280 × 720 image pixels to the template in yards: 114.83 × 74.37, origin at a corner, near touchline at y = 74.37.
- Our matrices map 1080p pixels to corner metres. They are converted by `H = inv(diag(105/114.83, 68/74.37, 1)) @ M @ diag(1.5, 1.5, 1)`.
- `tswc` asserts that the TS-WorldCup truth survives the round trip exactly.
- WorldCup 2014 truth files are in the same convention. `wc14-check` draws the markings under the converted truth on six images (`results/literature/wc14_conversion_check.jpg`). On 149 of the 186 images, the truth beats both a 2 m shift along the pitch and a 2 m shift across it on white-pixel overlap.

**The metrics**, per frame:

- **IoU_part**: the image area warped into a 115 × 74 one-yard raster by the truth and by the prediction; intersection over union.
- **IoU_whole**: KpSFR's `calc_iou_whole_with_poly`. The image corners go through the truth, then back through the inverse of the prediction, and the result is compared with the image rectangle by polygon IoU. Claasen & de Villiers point out that this is not the IoU of the whole pitch the name suggests. All three TS-WorldCup / WorldCup 2014 tables use this code, so it is the number to compare.
- **Projection error**: 2,500 random pixels inside the truth's visible pitch, mapped to the template by both matrices. Points that either matrix puts outside the field are dropped, and the result is the mean distance. Python's `random` is seeded per frame by its index: KpSFR does not seed it, and the seeding gives every row and track the same points on the same frame. The papers' "metres" are of two kinds, and we give both, plus true metres:
  - **KpSFR convention** (KpSFR, Maglo, and rows copied from them): the template is scaled to 100 × 60 (`diag(100/115, 60/74)`) and the distance is printed as metres. This is 0.870 × yards along the pitch and 0.811 × yards across it.
  - **NBJW convention** (PnLCalib's own rows): the public evaluation scripts of PnLCalib and NBJW (`scripts/eval_tswc.py`, `eval_wc14.py`) print the KpSFR value × 0.9144.
  - **True metres**: the same points' distance in yards × 0.9144 (114.83 yd = 105 m). The KpSFR convention reads about 9 % below true metres, and the NBJW convention about 17 % below.

  In PnLCalib's Table III, its own rows (NBJW convention) sit beside rows copied from KpSFR and Maglo (KpSFR convention). Read across that table, the conventions are mixed.
- **Reprojection error**: the 13 × 7 template grid mapped into the image by the inverses of both matrices. Points inside the 1280 × 720 frame for both are kept; the result is the mean pixel distance divided by 720.

**Aggregation.**
- KpSFR's evaluation takes `np.nanmean` / `np.nanmedian` over frames, with a failed frame as NaN, so failures are left out.
- The NBJW and PnLCalib scripts skip missed frames and print completeness beside the metrics, but the papers' tables do not report completeness.
- We do the same: mean and median over answered frames, with the answered share beside them. No metric was undefined on any answered frame.
- For WorldCup 2014, which has failures, a second line counts them in: IoU 0 and an infinite error, so only medians are given for errors.

## 2. TS-WorldCup

**Inputs.**
- The data is TS-WorldCup (Chu et al. 2022): 43 sequences, 3,812 frames.
- The test split is `test.txt`: 10 sequences, **887 frames**, matching the paper's 2,925 / 887 split.
- Our rows are the saved TS-WorldCup tracks of B0 (from `hjoint-g-cost`, commit 20bffc2) and P-final (seed 0 weights, commit 26f3d25), both tracks, from `ts_worldcup.py run`. No new inference was run for the table.
- `tswc-recheck` reran P-final with the code at 1492a5a on every ninth sequence (5 of the 43). Both tracks are bit-identical to the saved ones (`tswc_recheck.json`).

Every frame has a matrix (answered 100 %). B0's causal track holds a previous matrix on 0.1 % of all frames and on none of the test frames. P-final's causal track is fresh on every frame.

### Test split (887 frames): ours beside the published rows

| Row | Trained on | IoU_part % | IoU_whole % | Proj. KpSFR conv. | Proj. NBJW conv. | Reproj. |
|---|---|---|---|---|---|---|
| **P-final causal** | SoccerNet only | **98.6 / 98.9** | **96.6 / 97.2** | **0.22 / 0.18** | **0.20 / 0.17** | 0.0058 / 0.0052 |
| **P-final final** | SoccerNet only | 98.6 / 98.9 | 96.6 / 97.3 | 0.22 / 0.18 | 0.20 / 0.17 | 0.0058 / 0.0053 |
| **B0 causal** | SoccerNet only | 98.5 / 98.8 | 96.3 / 97.1 | 0.26 / 0.21 | 0.23 / 0.19 | 0.0076 / 0.0069 |
| **B0 final** | SoccerNet only | 98.5 / 98.8 | 96.4 / 97.2 | 0.25 / 0.20 | 0.23 / 0.19 | 0.0074 / 0.0068 |
| *Not trained on TS-WC (KpSFR Table 2, upper block; trained on WC14)* | | | | | | |
| Jiang et al. | WC14 | 94.8 / 95.0 | 88.1 / 90.7 | 1.07 / 0.91 | – | 0.040 / 0.040 |
| Chen & Little | WC14 | 96.8 / 97.6 | 89.0 / 92.2 | 0.65 / 0.47 | – | 0.020 / 0.017 |
| Nie et al. | WC14 | 96.6 / 97.4 | 90.1 / 92.8 | 0.57 / 0.51 | – | 0.015 / 0.012 |
| KpSFR (Chu et al.) | WC14 | 97.6 / 97.7 | 93.2 / 94.3 | 0.45 / 0.41 | – | 0.012 / 0.011 |
| *Fine-tuned on TS-WC train* | | | | | | |
| Chen & Little (KpSFR T2) | + TS-WC | 96.8 / 97.4 | 90.7 / 94.1 | 0.54 / 0.38 | – | 0.016 / 0.013 |
| Nie et al. (KpSFR T2) | + TS-WC | 97.4 / 97.8 | 92.5 / 94.2 | 0.43 / 0.38 | – | 0.011 / 0.010 |
| KpSFR (KpSFR T2) | + TS-WC | 98.1 / 98.2 | 94.8 / 95.4 | 0.36 / 0.33 | – | 0.009 / 0.008 |
| Maglo et al. (T4) | TS-WC | 98.3 / 98.5 | 95.7 / 96.2 | 0.26 / 0.23 | – | 0.008 / 0.006 |
| Oo et al. (via PnLCalib T III) | + TS-WC | 98.5 / 98.7 | 95.8 / 96.7 | 0.26 / 0.21 ¹ | | 0.007 / 0.006 |
| PnLCalib SV (T III) | SN + TS-WC | 98.2 / 98.4 | 94.6 / 95.8 | – | 0.28 / 0.24 | 0.007 / 0.006 |
| PnLCalib SV+PnL (T III) | SN + TS-WC | 98.6 / 98.9 | 96.3 / 96.8 | – | 0.23 / 0.20 | 0.005 / 0.005 |

¹ Copied by PnLCalib from Oo et al. We did not read Oo et al.'s paper or code, so the convention of this projection error is not known.

Our values in true metres (test split):

| Row | Causal | Final |
|---|---|---|
| P-final | 0.24 / 0.20 | 0.24 / 0.20 |
| B0 | 0.28 / 0.23 | 0.28 / 0.23 |

### All 3,812 frames (ours only; the papers train on 2,925 of them)

| Row | IoU_part % | IoU_whole % | Proj. KpSFR conv. | Proj. NBJW conv. | Proj. true m | Reproj. |
|---|---|---|---|---|---|---|
| P-final causal | 98.5 / 98.8 | 96.2 / 97.1 | 0.22 / 0.18 | 0.20 / 0.17 | 0.24 / 0.20 | 0.0066 / 0.0060 |
| P-final final | 98.5 / 98.8 | 96.2 / 97.1 | 0.22 / 0.18 | 0.20 / 0.17 | 0.24 / 0.20 | 0.0066 / 0.0059 |
| B0 causal | 97.2 / 98.4 | 93.6 / 96.2 | 0.43 / 0.24 | 0.39 / 0.22 | 0.47 / 0.27 | 0.0135 / 0.0088 |
| B0 final | 97.2 / 98.4 | 93.7 / 96.3 | 0.42 / 0.24 | 0.39 / 0.22 | 0.46 / 0.26 | 0.0133 / 0.0086 |

P-final holds its test-split numbers across all 43 sequences. Over all frames, B0's mean projection error rises from 0.26 to 0.43 while its median moves only from 0.21 to 0.24, so its extra error sits in a few sequences outside the test split. This matches the harness view of TS-WorldCup in `REPORT.md` section 14.4 (grid p90: P-final 0.34 m, B0 0.69 m).

## 3. WorldCup 2014 test (186 single images)

**Availability.**
- The data is the test set of Homayounfar et al. (CVPR 2017): `soccer_data.tar.gz`, 59 MB, from nhoma.github.io, fetched on the first attempt; sha256 in `wc14_data.json`.
- It holds 186 images of 1280 × 720, each with a `.homographyMatrix` file.

**Runs.**
- Each image runs as a one-frame clip, resized to 1920 × 1080 like TS-WorldCup: no previous matrix, no filter, no track.
- P-final runs from the code at 1492a5a with the seed 0 weights.
- B0 runs from `hjoint-g-cost` (20bffc2), with the GPU under the lock.
- The scored matrix is the frame's own estimate (`causal`). B0's `final` re-smooths even a single frame (its `finish`), so it differs on 178 images. It is stored beside the scored matrix (`<store>/joint/wc14/runs/B0-final.npz`) and not scored.

**Failures.** P-final returns no matrix on 1 image (181). B0 fails on 6 (1, 177, 179, 180, 182, 185).

| Row | Trained on | Answered | IoU_part % | IoU_whole % | Proj. KpSFR conv. | Proj. NBJW conv. | Reproj. |
|---|---|---|---|---|---|---|---|
| **P-final** | SoccerNet only | 185 / 186 | **96.9 / 98.1** | **93.7 / 95.6** | **0.61 / 0.41** | **0.56 / 0.38** | 0.0139 / 0.0096 |
| **B0** | SoccerNet only | 180 / 186 | 91.9 / 97.0 | 83.7 / 92.5 | 1.75 / 0.61 | 1.60 / 0.56 | 0.0360 / 0.0147 |
| Jiang et al. (KpSFR T1) | WC14 | – | 95.1 / 96.7 | 89.8 / 92.9 | 1.21 / 0.74 | – | 0.017 / 0.012 |
| Nie et al. (KpSFR T1) | WC14 | – | 95.9 / 97.1 | 91.6 / 93.4 | 0.84 / 0.65 | – | 0.019 / 0.014 |
| KpSFR (Chu et al., T1) | WC14 | – | 96.0 / 97.0 | 91.2 / 93.1 | 0.81 / 0.63 | – | 0.019 / 0.014 |
| Maglo et al. (T3) | WC14 | – | 96.3 / 97.4 | 92.0 / 94.1 | 0.74 / 0.55 | – | 0.018 / 0.014 |
| Shi et al. (PnLCalib T III) | WC14 | – | 96.6 / 97.8 | 93.1 / 94.8 | – | – | – |
| Oo et al. (PnLCalib T III) | WC14 | – | 96.9 / 97.9 | 92.9 / 94.6 | 0.65 / 0.46 ¹ | | 0.016 / 0.012 |
| PnLCalib SV (T III) | SN + WC14 | – | 96.4 / 97.9 | 92.4 / 94.8 | – | 0.65 / 0.44 | 0.015 / 0.011 |
| PnLCalib SV+PnL (T III) | SN + WC14 | – | 97.0 / 98.2 | 93.4 / 95.5 | – | 0.60 / 0.42 | 0.014 / 0.010 |

"Answered" is unknown for the published rows: KpSFR's evaluation leaves failures out, and the tables give no completeness. The P-final and B0 lines above follow the same convention.

**Failures counted** (IoU 0 and an infinite error for each failure):

| Row | IoU_part % | IoU_whole % | Proj. KpSFR conv. (median) | Proj. NBJW conv. (median) | Proj. true m (median) | Reproj. (median) |
|---|---|---|---|---|---|---|
| P-final | 96.4 / 98.1 | 93.2 / 95.6 | 0.41 | 0.38 | 0.46 | 0.0096 |
| B0 | 89.0 / 96.9 | 81.0 / 92.2 | 0.64 | 0.58 | 0.71 | 0.0154 |

P-final's mean projection error in true metres on the answered images is 0.68 m, against 0.24 m on TS-WorldCup. Two things contribute: the WorldCup 2014 truth is known to be rougher (Claasen & de Villiers, figure 2), and every image here is a single image with no temporal help.

## 4. The asymmetries

1. **Training data.**
   - Every published row was trained on the target dataset's training split: WorldCup 2014 train for WorldCup 2014, and TS-WorldCup train (2,925 frames from the same two tournaments and broadcasts as the test frames) for the fine-tuned TS-WorldCup rows. PnLCalib also pre-trains on SoccerNet.
   - KpSFR's upper TS-WorldCup block was trained on WorldCup 2014 only. That is still World Cup broadcast footage, but it is the closest published setting to ours.
   - Our line network and B0's keypoint model were trained on SoccerNet GSR train and SN-Calib train only, and never saw World Cup footage. Every number of ours above is cross-dataset.
2. **Temporal information.**
   - On TS-WorldCup, P-final's `causal` uses past frames through the Kalman filter, and `final` uses the whole sequence through the RTS pass. The published rows are per-frame estimates.
   - The two tracks score almost the same, but both use the filter, and its share of the TS-WorldCup numbers is not measured here. It can help: the filter also bridges a bad single frame.
   - The WorldCup 2014 rows have no temporal help on either side. They show the per-frame estimator alone.
3. **Camera model.**
   - Ours is a plane homography with no lens distortion.
   - PnLCalib fits a full camera (with distortion where it applies) and reduces it to the ground-plane homography for these tables.
   - The metrics compare a homography with a homography truth, so nothing here rewards or penalises distortion.
4. **Resolution.** Our networks see the 1280 × 720 frames upscaled to 1920 × 1080, then downscaled to their 640 × 360 input. This adds no information.
5. **Frame rate.** The TS-WorldCup frame rate is not stated. 25 fps is assumed for the filter (`ts_worldcup.py`), and it changes only `causal` and `final`, not single images.
6. **Metric conventions.** Projection errors are in three conventions (section 1), and PnLCalib's Table III mixes two of them. Compare our KpSFR column with the KpSFR and Maglo rows, and our NBJW column with PnLCalib's own rows.
7. **Truth quality.** Both datasets' annotations have errors (CARWC, Claasen & de Villiers). Every row is scored against the same truth, so this sets a common floor, not an advantage.

## 5. What cannot be compared

- **SoccerNet camera calibration challenge** (JaC_γ / Acc@5, completeness, PnLCalib's CR and FS).
  - The challenge scores a full camera by projecting every annotated field element, including goal posts and crossbars, which are off the pitch plane. Some views are fisheye shots from behind the goal, with strong distortion.
  - A plane homography cannot project an element off the plane. Turning it into a camera would need assumed intrinsics and no distortion, so the score would measure those assumptions.
  - Its test labels are held by the organisers, and `calib-test` is closed to this work by the standing rules.
- **GS-HOTA** (SoccerNet Game State Reconstruction).
  - It scores the whole pipeline: detection, tracking, team, role and jersey number, and pitch position.
  - The homography is one input to it, so a GS-HOTA number would mostly measure the other modules.
  - The pitch-position part is what the harness's A metrics already isolate. GSR test is also closed.
- **Temporal stability.**
  - No paper on these datasets publishes a jitter or smoothness metric. Every published value is a per-frame mean or median.
  - Our D1 and D1b jitter (`METRICS.md`) therefore have no published counterpart.
- **Claasen & de Villiers' Table 2** (not used above). It is scored on CARWC, a re-annotated truth, with 105 × 68 m, a corrected IoU_entire and the reprojection error in percent. Its KpSFR row (0.42 / 0.37 m) is therefore not on the same scale as anything above. CARWC was not fetched.

## 6. Reproduce

`shapely`, which the reference metrics need, is not a project dependency. Adding it would change `pyproject.toml` and `uv.lock`, and the candidate branch must stay identical to this one on those files. It is installed outside the venv with `uv pip install --target <store>/joint/litcmp/pydeps shapely==2.0.7 --no-deps` and put on `PYTHONPATH`.

```
export PYTHONPATH=<store>/joint/litcmp/pydeps
python experiments/homography_joint/literature_compare.py tswc                 # CPU, 4 workers, ~11 min
python experiments/homography_joint/gpu_job.py "…" -- python experiments/homography_joint/literature_compare.py tswc-recheck
python experiments/homography_joint/literature_compare.py wc14-check
python experiments/homography_joint/gpu_job.py "…" -- python experiments/homography_joint/literature_compare.py wc14-run P-final
PYTHONPATH=<hjoint-g-cost>/src:$PYTHONPATH python experiments/homography_joint/gpu_job.py "…" -- \
  python experiments/homography_joint/literature_compare.py wc14-run B0 --checkout <hjoint-g-cost>
python experiments/homography_joint/literature_compare.py wc14-score
```

Sources of the published rows:
- KpSFR, CVPRW 2022, Tables 1–2;
- Maglo et al., Sensors 23(18):7938, 2023, Tables 3–4 (PMC10534887);
- PnLCalib, arXiv 2404.08401, Table III;
- Claasen & de Villiers, arXiv 2311.10361, Table 2.
