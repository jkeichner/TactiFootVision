# The held-out run: confirmed

The single held-out session of the frozen configuration (`FREEZE.md`), run on the owner's word on 2026-11-16. It ran from a clean checkout of the freeze commit `a6a0f1d` (code `2fd6084`): the four declared rows on GSR test (49 clips, every frame) and SN-Calib test, once each. No row crashed and nothing was rerun. Every run carries `a6a0f1d` without `-dirty`.

- **The checkout's venv.** The checkout used this machine's project venv with `PYTHONPATH` on its own `src` instead of `uv run`, which would have built a second venv. The code is the same.
- **The verdict.** `compare.py B0 P-final --held-out` ran in the freeze checkout first. There the verdict was `incomplete`, only because P-final's cost records were committed after the freeze (`deeaa0c`, window r4d). `FREEZE.md` carries cost, VRAM and seeds over from valid, so the comparison was run again on this branch with those records. Its output is `experiments/homography_bench/results/compare/P-final_vs_B0_heldout.{md,json}`.

## Verdict

**Confirmed.** `compare.py B0 P-final --held-out` gives `beats_baseline = True`. Every guardrail holds and none is unmeasured; rules a and b both hold.

### The primary row against B0 (GSR test + SN-Calib test, `final`; difference with its 95 % interval)

| Number | B0 | P-final | difference [95 %] | min effect | verdict |
|---|---|---|---|---|---|
| AUC5 | 0.830 | 0.898 | +0.068 [+0.039, +0.107] | 0.020 | improves |
| p90 (m) | 2.921 | 1.102 | −1.820 [−2.891, −0.896] | 0.243 | improves |
| line accuracy@5 (mean of GSR and SN-Calib) | 0.485 | 0.642 | +0.157 [+0.138, +0.182] | 0.020 | improves |
| jitter D1b p95 (m) | 0.185 | 0.039 | −0.147 [−0.285, −0.069] | 0.037 | improves |
| cost `gpu` p50 (ms per frame) | 84.6 | 6.16 | | | improves |

### Guardrails (all hold)

| Guardrail | B0 | P-final | limit |
|---|---|---|---|
| availability C1 | 0.995 | 0.999 | ≥ B0 − 1 point |
| valid share C1c | 0.950 | 0.999 | ≥ B0 − 1 point |
| jitter coverage D1 | 0.950 | 0.999 | ≥ B0 − 1 point |
| speed coverage F1b | 0.944 | 0.999 | ≥ B0 − 1 point |
| gross errors C2 | 0.70 % | 0.33 % | ≤ B0 + 0.3 points |
| beyond horizon C3 | 0.63 % | 0.00 % | ≤ 0.5 % |
| motion lag D3 p90 (m) | 2.89 | 1.34 | ≤ 1.1 × B0 |
| penalty area A6 p90 (m) | 1.41 | 0.99 | ≤ 1.1 × B0 |
| far side A6 p90 (m) | 3.36 | 1.21 | ≤ 1.1 × B0 |
| speed MAE F1 | 1.39 | 1.05 | ≤ 1.05 × B0 |
| visible area A9 IoU | 0.909 | 0.966 | ≥ B0 − 2 points |
| SN worst view, lines@10 H1 | 0.052 | 0.215 | ≥ B0 − 2 points |
| implausible speed F3 | 1.26 % | 0.76 % | ≤ B0 + 0.1 point |
| causal track (AUC5, p90, D3) | 0.830, 2.92, 2.93 | 0.897, 1.11, 1.35 | AUC5 ≥ B0 − 0.01, p90 ≤ 1.05 × B0, D3 ≤ 1.1 × B0 |
| cost `cpu` / `gpu` (ms), VRAM (GB) | 407 / 84.6 / 0.42 | 119 / 6.16 / 0.23 | ≤ 1.25 × B0 / ≤ 84.6 / ≤ 6 |
| seeds (AUC5 spread) | – | 0.0 | ≤ 0.005 |

C5, the cut pairs, is a valid-only guardrail: the held-out sets have no frozen cut pairs.

### All rows, both tracks

GSR lines@5 is on key frames. SN columns are line accuracy@5, the worst view at 10 px, and availability.

| Row | split | track | AUC5 | p90 m | GSR lines@5 | D1b p95 m | gross | SN lines@5 | SN worst@10 | SN avail. |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | test | causal | 0.830 | 2.921 | 0.674 | 0.473 | 0.66 % | 0.298 | 0.052 | 0.839 |
| B0 | test | final | 0.830 | 2.921 | 0.672 | 0.187 | 0.70 % | 0.298 | 0.052 | 0.839 |
| **P-final** | test | causal | 0.897 | 1.109 | 0.813 | 0.175 | 0.33 % | 0.469 | 0.215 | 0.771 |
| **P-final** | **test** | **final** | **0.898** | **1.102** | **0.815** | **0.038** | 0.33 % | 0.469 | 0.215 | 0.771 |
| P-final-gweights (diagnostic) | test | causal | 0.892 | 1.258 | 0.811 | 0.456 | 0.30 % | 0.468 | 0.214 | 0.766 |
| P-final-gweights (diagnostic) | test | final | 0.894 | 1.237 | 0.814 | 0.049 | 0.29 % | 0.468 | 0.214 | 0.766 |
| P-final-nofilter (diagnostic) | test | causal = final | 0.897 | 1.108 | 0.815 | 0.329 | 0.33 % | 0.469 | 0.215 | 0.771 |
| P-final-t1 (diagnostic) | test | causal | 0.885 | 1.469 | 0.803 | 0.205 | 0.60 % | 0.455 | 0.181 | 0.764 |
| P-final-t1 (diagnostic) | test | final | 0.886 | 1.464 | 0.805 | 0.040 | 0.60 % | 0.455 | 0.181 | 0.764 |

The diagnostic rows decide nothing (`FREEZE.md`).

## Held-out against valid: how much of the valid result was optimism

The primary row's `final` track:

| Number | valid | test | change | B0 valid → test | P-final − B0, valid → test |
|---|---|---|---|---|---|
| AUC5 | 0.886 | 0.898 | +0.012 | 0.819 → 0.830 | +0.067 → +0.068 |
| p90 (m) | 1.139 | 1.102 | −0.037 | 2.428 → 2.921 | −1.29 → −1.82 |
| GSR lines@5 | 0.867 | 0.815 | **−0.052** | 0.661 → 0.672 | +0.206 → **+0.143** |
| SN lines@5 | 0.472 | 0.469 | −0.003 | 0.285 → 0.298 | +0.187 → +0.171 |
| lines@5, mean of both | 0.670 | 0.642 | −0.028 | 0.473 → 0.485 | +0.197 → +0.157 |
| jitter D1b p95 (m) | 0.033 | 0.038 | **+15 %** | 0.264 → 0.187 | −0.228 → −0.147 |
| SN worst view @10 | 0.228 | 0.215 | −0.013 | 0.046 → 0.052 | |
| SN availability | 0.774 | 0.771 | −0.003 | 0.842 → 0.839 | |

- **Position error was not optimistic.** AUC5 and p90 hold or improve on test, and so does the margin over B0.
- **Jitter was optimistic by about 15 %:** 0.033 m on valid, 0.038 m on test. B0's jitter fell on test, so the margin shrinks from −0.228 to −0.147 m. Relative to B0, P-final's jitter is 13 % of B0's on valid and 20 % on test. That fits the filter's setting being chosen on valid, at the edge of its grid.
- **GSR line accuracy dropped 5.2 points while B0's rose 1.1.** The margin over B0 shrinks from +20.6 to +14.3 points.
  - Test has more clips with few clear lines: 9 of 49 below 0.7, against 5 of 58 on valid. B0 is low on the same clips, for example SNGS-124 (0.449 against B0's 0.409) and SNGS-142 (0.528 against 0.448).
  - The line network was not tuned on valid. The drop looks like the clips, not overfitting, but this run cannot separate the two.
- **SN-Calib barely moves** (lines −0.3 points, availability −0.3 points).

## Per clip against B0 (GSR test, `final`)

AUC5 is below B0 on 3 of 49 clips, all by small amounts:

- SNGS-124: 0.822 against 0.829 (−0.007);
- SNGS-188: 0.878 against 0.882 (−0.005);
- SNGS-194: 0.937 against 0.939 (−0.001).

Line accuracy@5 is below B0 on SNGS-188 (0.942 against 0.943) and SNGS-192 (0.877 against 0.896).

## Surprises

- **G's weights jitter badly on three test clips with the causal filter.** P-final-gweights' causal D1b p95 is 6.0 m on SNGS-139, 3.8 m on SNGS-140 and 3.4 m on SNGS-144, against P-final's 0.14, 0.11 and 0.16 m. Its causal p90 is 1.26 against 1.11 m. RTS repairs most of it (`final` 0.049 m). On valid the two weights were equal; on test the weights trained through the package are the better ones.
- **One template costs more on test than on valid.** P-final-t1 has p90 1.46 m (valid 1.16 m), gross errors 0.60 % and SN worst view 0.181, against 1.10 m, 0.33 % and 0.215 for three templates. The three-template choice made on valid holds up on test.
- **The causal filter matters more on test.** Without it, causal jitter is 0.329 m; with it, 0.175 m. AUC5 and p90 are the same.
- **B0 itself scores better on test than on valid** (AUC5 0.830 against 0.819). Test is not a harder split by position error, only by line visibility.
