# Freeze: the homography configuration for the single held-out run

Written before the held-out run. Nothing in it changes after that run.

## What is frozen

- **Code:** commit `2fd6084` on `research/homography-final` (the package `src/tactifoot_vision` and the harness adapter `experiments/homography_bench/hbench/methods/package.py`). The freeze commit is the one that adds this file; its hash is in `signals/final-freeze.done`. It adds only the rebuilt notebooks, records, docs and this file to `2fd6084`; `git diff 2fd6084 <freeze> -- src experiments/homography_bench/hbench` is empty.
- **Configuration:** the package defaults of `tv.pitch.HomographyEstimator` and `tv.pipeline.smooth_homographies` (ADR 0005):
  - line points of probability ≥ 0.3, at most 24 per marking;
  - the joint fit (`FitConfig()`): three camera templates, `max_uncertainty_m` 2 m;
  - the cut restart at half that limit (1 m);
  - hold of 50 frames and template back-off up to 32;
  - the temporal filter: accel 0.15 m per step², meas 0.3 m, gate χ² 60, reset after 3, gap 12, steps of 1/25 s;
  - `final` = the RTS pass.
- **Weights of the primary row:** `<storage>/homography_bench/joint/package_runs/lines-r18s2w640/weights/final.pt`.
  - sha256 `12f1ccccd1453154e4635cdc816a9587bacbdc8b15cbff39c122d76ce399ba43`;
  - trained through `tv.train("lines", ...)` at `7fc7c9a` with the declared recipe: 20 epochs, batch 12, lr 6e-4, seed 0, ResNet-18, stride 2, width 640;
  - data: the v2 index's 16,866 train images, valid = SN-Calib valid for the loss only;
  - its `manifest.json` is beside it, and a copy is in `models/pitch_lines_r18s2w640_tvtrain.{pt,json}`.
  - That manifest predates the sample list (`samples.jsonl`) that the code at `2fd6084` writes. It holds the counts and the sha256 of both splits: train `4237fc2c…`, valid `ce36a447…`.
- **Weights of `P-final-gweights`:** `<storage>/homography_bench/joint/weights/r18s2w640.pt`, sha256 `8bdc510c1c23170fe1da921c91c226da407e84a83d0fb05db2032caf6e2fadc4`. These are G's weights, trained by the research script at `8997897` on the same index.

## Rows of the held-out session

| Row | Role | What it is |
|---|---|---|
| `P-final` | **primary: it alone decides** | the package code with the weights trained through `tv.train` (what a user gets) |
| `P-final-gweights` | diagnostic | the same code with G's weights |
| `P-final-nofilter` | diagnostic | the filter off (`final` = `causal`) |
| `P-final-t1` | diagnostic | one camera template instead of three |

The diagnostic rows are declared here, before the run, and decide nothing. B0's held-out records already exist; they were scored before any candidate.

## Exclusions

`LEAKAGE_RULE.md`, committed before the check, has the rule. `results/leakage_heldout.json` has the result: nothing in GSR test or SN-Calib test reaches the thresholds.

- GSR test against SN-Calib train: best cosine 0.957, thumbnail correlation 0.930.
- SN-Calib test against GSR train: 0.962 and 0.946.

So nothing is excluded. The four GSR valid frames that the thumbnail threshold flagged are other games: shadow patterns, checked on `results/leakage_heldout.jpg`'s sources. They are valid frames and do not concern the held-out sets.

## The held-out commands (one session, run once, on the owner's word)

From a clean checkout of the freeze commit, with the GPU lock, and the data and storage of this machine:

```bash
for m in P-final P-final-gweights P-final-nofilter P-final-t1; do
  for s in test calib-test; do
    uv run python experiments/homography_bench/run.py --method $m --split $s --workers 4
    uv run python experiments/homography_bench/score.py --method $m --split $s --workers 4
  done
done
uv run python experiments/homography_bench/compare.py B0 P-final --held-out
```

## Reading rule

- **The decision** is `compare.py B0 P-final --held-out`, the rule of `METRICS.md`:
  - the headline numbers on `final` (AUC5, p90, line accuracy@5, jitter D1b p95) with their intervals and minimum effects;
  - rules a and b;
  - every guardrail that can be scored on the held-out sets (cost, VRAM and seeds carry over from valid: they do not depend on the split).
- **Confirmed** means `beats_baseline = True` on GSR test and SN-Calib test together. Anything else is reported as **not confirmed**, with the numbers. No other row or configuration is then chosen from the held-out numbers.
- **The numbers to quote** are the held-out numbers of `P-final`. The valid numbers are development numbers, because the following were chosen on valid:
  - three templates;
  - the 1 m restart threshold;
  - accel 0.15, the edge of its grid;
  - the hold policy;
  - `max_uncertainty_m`.

  Jitter is the valid number most affected.

## Final as they are

The valid-tuned choices are final as they stand: accel 0.15 / meas 0.3, the restart at 1 m, three templates, the hold policy (50 frames, prediction up to 12 steps) and `max_uncertainty_m` 2 m. Nothing is adjusted on valid after the held-out run, SNGS-036 included. The lower SN-Calib availability (0.773 against B0's 0.842) is accepted behaviour: a fit the evidence leaves undetermined is refused, not guessed. It is not something to patch after seeing test numbers. One held-out session scores the primary row, which alone decides, and the three declared diagnostic rows, which decide nothing.

## Valid records of the frozen rows (from `2fd6084`)

GSR valid with its 20 cut pairs, and SN-Calib valid. Development numbers, see the reading rule.

| Row | track | AUC5 | p90 (m) | GSR lines@5 | D1b p95 (m) | gross | SN lines@5 | SN worst view @10 |
|---|---|---|---|---|---|---|---|---|
| B0 | final | 0.819 | 2.428 | 0.661 | 0.264 | 1.2 % | 0.285 | 0.046 |
| P-final | causal | 0.885 | 1.142 | 0.865 | 0.139 | 0.1 % | 0.472 | 0.228 |
| **P-final** | **final** | **0.886** | **1.139** | **0.867** | **0.033** | 0.1 % | 0.472 | 0.228 |
| P-final-gweights | final | 0.885 | 1.141 | 0.870 | 0.033 | 0.1 % | 0.469 | 0.222 |
| P-final-nofilter | causal (= final) | 0.885 | 1.143 | 0.867 | 0.282 | 0.1 % | 0.472 | 0.228 |
| P-final-t1 | final | 0.884 | 1.162 | 0.867 | 0.033 | 0.1 % | 0.461 | 0.201 |

- **`compare.py B0 P-final`:** AUC5 +0.067 [0.046, 0.089], p90 −1.29 m, lines +0.197, jitter −0.228 m. Every scored guardrail holds, and the seed spread is 0.0. Cost and VRAM are taken from P-final's own records once measured. P-lines, the same estimator code before the review fixes, measured 6.07 ms (GPU) and 106 ms (CPU) against B0's 84.6 ms and 407 ms.
- **The runs:** every run of the four rows carries commit `2fd6084` without `-dirty`.


## Addendum, 2026-11-16 (after the held-out run; the text above is unchanged)

Corrections and additions from the second council review. None changes the frozen code, configuration, weights or rows.

- **Availability.** "Final as they are" quotes SN-Calib availability 0.773; that is `P-final-gweights` on valid. The primary row `P-final` has 0.774 on SN-Calib valid and 0.771 on SN-Calib test, against B0's 0.842 and 0.839.
- **Cost.** "Valid records" says cost and VRAM come from P-final's records once measured. They were measured in window r4d (`deeaa0c`): 6.16 ms per frame on the GPU, 119.4 ms on the CPU (p95 128.8), VRAM 0.23 GB. The owner's idle repeat (window r4e) gave 118.1 ms on the CPU (p95 127.2).
- **The primary weights' sample list.** `experiments/homography_joint/reconstruct_samples.py` loads the training data with the code of `a6a0f1d` from the checkout the training ran in. It reproduces both split hashes of the manifest: train `4237fc2cd7da8ba07d2cc4a56c61171e96ddfb480e2f15e7bd9c3fa6dec8f3f4` (16,866 samples) and valid `ce36a447b1df6a63137c74d02fea33bdc0f8c2b6c015d0a210492e5ecf3fc77e` (3,209). The list is now beside the weights, as `package_runs/lines-r18s2w640/samples.jsonl`. It has 20,075 lines and sha256 `ffd3fc048c53d14ba4668e8fd2321f62058264207813d7fe7592a432d535a602`. The record is `results/samples_primary.json`.
  - The training ran in the checkout `hjoint-pkg`, not in this one. The split hashes cover each image's absolute path, so the same data loaded from another checkout gives other hashes: train `0489b0f8…`, valid `89ba4736…` from this branch's checkout.
  - The lists of the seed 1 and seed 2 runs equal this one line for line once the checkout path is replaced.
- **Signals.** The first section points at `signals/final-freeze.done`, which lives on this machine's storage. Copies of it and of `final-heldout.done` are in `results/signals/`. `signals.json` there gives the modification times: `final-freeze.done` holds `a6a0f1d` (2026-11-16 04:48:07 +01:00), and `final-heldout.done` holds `54f7381` (2026-11-16 05:18:40 +01:00).
