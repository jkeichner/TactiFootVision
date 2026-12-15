# Homography hill climb: chosen approaches (part 2)

Sources: `literature/L1` to `L5` (five Sonnet 5.5 reviews, 2026-11-14). Numbers below are the sources', not ours.

## What the literature says

- Since 2023 the gains do not come from a better per-frame keypoint detector. They come from (a) line and circle evidence optimised together with the keypoints, and (b) a physical camera model tracked over time.
  - Broadcast2Pitch (KIST, GSR 2025 winner, WACV 2026), same detector: keypoints + RANSAC GS-HOTA 48.23; lines + circle 56.39; all three 58.51. SN-GSR test JaC5 69.38, completeness 100%.
  - BroadTrack (WACV 2025): SN-GSR test JaC5 56.88 at 100% completeness against 37.14 at 93.67% for per-frame NBJW. Its ablation: radial distortion and the pan / tilt / zoom model with a fixed camera position carry the gain (42.09 -> 54.1 -> 56.88); optical flow adds about 2 points.
- Ready weights exist only for PnLCalib / NBJW (two HRNet-W48, 265 MB each, 164 to 439 ms per frame), TVCalib and Spiideo. NBJW scores 37 JaC5 on GSR, so published weights are a reference, not a shortcut.
- No learned video model for field registration was found (2025 to 2026), and no published temporal-stability metric: our jitter metric is our own.
- Our weak spots match these findings: 14.5% of GSR test frames without a homography (few landmarks in view), 8 free parameters per frame fitted independently, a slow CPU line fit against a hand-made white mask, smoothing over matrix entries.

## Approaches

### A. `ptz`: a camera model instead of a free matrix
Per clip: one camera position (and lens distortion if it helps). Per frame: pan, tilt, roll, focal length. Fitted to the keypoints we already detect, then smoothed in pan / tilt / log-focal (Kalman / RTS) instead of over matrix entries; the line refinement, where kept, moves 3 or 4 parameters instead of 8.
- Why: BroadTrack's ablation; frames with 2 or 3 landmarks become solvable; jitter falls at its source.
- Needs: no training. numpy / scipy.
- Risk: not every camera is a tripod (cable cam, behind-goal); a wrong fixed position biases every frame; the consumer still gets a 3 x 3 matrix, so distortion can only help the fit, not the output.

### B. `flow`: detect on key frames, propagate in between
The keypoint network runs every N frames or when confidence drops; between them the homography is carried by frame-to-frame motion of background points (pyramidal LK or a fast matcher, players masked), with a confidence gate and a cut detector that force re-detection.
- Why: cost (the owner's first complaint); used by BroadTrack and two GSR 2025 entries; also gives matrices on frames where the detector sees too few landmarks.
- Needs: no training. OpenCV; optionally XFeat or LightGlue.
- Risk: drift on plain grass and during fast zooms; cuts; the gain in accuracy is small in the literature (about 2 JaC5 points).

### C. `joint`: learned line evidence and one joint fit
A network predicts line (and circle) evidence beside the keypoints; one Levenberg-Marquardt fit minimises keypoint, line and circle residuals together. It replaces the white-line mask and the chamfer fit.
- Why: the largest single-frame gain reported (Broadcast2Pitch's ablation; PnLCalib's WC14 JaC5 77.6 -> 85.9 with its points-and-lines refinement).
- Needs: training on GSR train + SN-Calib train (line annotations exist), at most 30 GPU-hours; PnLCalib's weights serve as a reference row and to test the joint fit before our own network exists.
- Risk: the heaviest to build; a line head costs inference time; our refinement already uses lines, so the gain may be smaller than the papers'.

## Not chosen
- BroadTrack itself: C++ under a proprietary licence, 16 fps on two RTX 4090, numbers not reproduced by a later paper. Its ideas are in A and B.
- A denser keypoint set alone (Sportlight's 57 points): a retraining with no change to the estimator; it can be folded into C.
- TVCalib-style gradient descent with distortion: completeness fell from 92.3 to 78.3 on SoccerNet in its own paper.
- Camera-parameter regression (Constructor.Tech): no code or weights, a new network and training set for an unquantified gain.
- Foundation models (VGGT, MASt3R, DINO): no football field registration result exists; cost goes the wrong way.

## Order of work
1. Benchmark harness and baseline B0 (the GPU workstation), by `metrics.md`.
2. A, B and C, each on its own branch from the harness branch, three council rounds each.
3. The best one is developed further; it may absorb the others' parts (A and B combine naturally).
