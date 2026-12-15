# The temporal filter's setting: the rule, fixed before the 58-clip runs

Written and committed before any run of the candidates below on all of GSR valid. The control experiment (`research/homography-ptz` 676b12a, `REPORT_control.md`) chose accel 0.05 / meas 0.3 on 20 of the 58 clips, by a rule it changed once. Its numbers on the 20 clips are known to me. Its numbers on the other 38 are not, and neither are the 58-clip numbers of any setting.

## Candidates

- **off**: no causal filter (`causal` = G's own matrices).
- The control's grid: acceleration noise `accel_m` in {0.02, 0.05, 0.15} m/frame², times measurement noise `meas_m` in {0.3, 1.0} m.
- Fixed, not tuned: gate χ² 60, reset after 3 rejects in a row, reset after a gap of 12 frames, the four image points.
- One setting serves both tracks: `causal` is the filter, `final` is its RTS pass.

## Data

GSR valid, all 58 clips and the 20 C5 cut pairs, as the harness runs `valid`. Cached G evidence: the filter does not change the evidence. SN-Calib valid holds single images, which the filter leaves as they are, so it plays no part.

## Rule

Against G raw (`G-r18s2w640`'s `causal` track), a candidate qualifies when, on `causal`:

1. GSR line accuracy@5 on key frames (B1) is at most **1.0 point** below G raw's. This is stricter than the control's 2 points: the 1.6-point loss at the control's setting is the reviewers' point (b).
2. AUC5 (A2) is at most 0.005 below G raw's.
3. p90 (A3) is at most 2% above G raw's.

And on `final` (RTS) against G + Savitzky-Golay (`G-r18s2w640`'s `final`):

4. AUC5 is not lower by more than 0.002, and GSR line accuracy@5 is not lower by more than 0.5 point.

Among the qualifying candidates, the one with the lowest `causal` D1b p95 wins. Within 0.005 m of it, the larger `accel_m` wins (less smoothing), then the smaller `meas_m`. If only **off** qualifies, the package has no causal filter and `final` is the RTS pass at the control's setting.
