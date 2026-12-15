# Decisions METRICS.md leaves to the baseline

Fixed on GSR valid and SN-Calib valid with B0 scored, before any candidate. Machine-readable copy: `DECISIONS.json` (read by `compare.py`). Numbers from `B0/valid/metrics.json`, `keyframes_valid.json`, `B0/cost_gpu.json`.

## 1. GSR line labels: key frames, interpolated in between

- In 35,387 of the 43,380 GSR valid frames that can be tested (81.6%), every line point labelled in the frames before and after lies on a straight line in time between them (second difference below 0.01 px at 1080p). Real hand labels would not do that; linear interpolation does.
- The other 8,109 of 43,500 frames (18.6%) are where the motion bends: the key frames. Median gap between key frames 5 frames (p10 1, p90 10); 19% of gaps are 1 frame (fast camera motion labelled frame by frame). Per clip 43 to 349 key frames.
- Within a frame the labels are also densified: inner points are exact midpoints of their neighbours.
- The `sn-gamestate` README and the search results on the GSR paper say nothing about how the lines were labelled; the decision rests on the data.
- **Decision:** GSR B1 and B2 are scored on key frames only: labelled frames whose line points are not on a straight line in time (`hbench.data.key_frames`; the first and last labelled frames count as key frames), and which are `lines` truth frames (at least 4 annotated classes in both directions). That is 7,064 frames of GSR valid.

## 2. Fixed guardrail limits B0 misses

- C3 beyond horizon, at most 0.5%: B0 0.33% (`final`) and 0.22% (`causal`). Holds; the limit stays 0.5%.
- Cost `gpu` at most 40 ms per frame: **B0 misses it** (p50 96.4 ms; the CPU line refinement alone takes 77 ms and the masks 21 ms). Replaced by "not worse than B0": at most 96.4 ms (`gpu_ms_limit` in `DECISIONS.json`). That value is B0's under `gpu-v1` (CPU pools uncapped). From 2026-11-15 `compare.py` reads the limit from B0's `gpu` record under the candidate's protocol (40 ms, or B0's value when B0 misses it); under `gpu-v2` it is B0's `gpu-v2` value: **84.6 ms** (measured 2026-11-16, background load 1.35, within the load rule).
- VRAM at most 6 GB: B0 0.42 GB (reserved). Holds; stays 6 GB.
- Cost `cpu`, at most 1.25 x B0 (a relative limit, nothing to replace): B0 under `cpu-v2` 407.2 ms, so at most 509 ms (2026-11-15; under the superseded `cpu-v1`, 277.2 ms and 347 ms).
- Seeds, AUC5 spread at most 0.005: not measured here (no seed runs); left as written.
- Every other guardrail is relative to B0 already.

## 3. Jitter headline: D1b replaces D1

- GSR's camera matrix is itself jittery: its D1b p95 is 1.87 m (clip mean; 1.85 m pooled), against B0's D1 p95 of 1.95 m (`final`). The rule's threshold is half of B0's D1, 0.98 m; GSR's D1b is above it.
- The jitter is in GSR's labels, not in the rebuild: on SNGS-030 the rebuilt matrix fits `bbox_pitch_raw` with 0.0 px residual, and `bbox_pitch_raw` itself has a median second difference of 0.28 m per frame there.
- **Decision:** the jitter headline is D1b p95 (truth-free), on the triples both methods have. B0's D1b p95: 0.264 m (`final`), 1.102 m (`causal`). The minimum effect is 20% of B0's value on the shared triples. D1 stays in every table as a diagnostic.

## 4. p90 minimum effect

- B0's A3 p90 (failed = 10 m, `final`, GSR valid): 2.428 m [1.645, 3.438].
- **Decision:** the p90 minimum effect is 0.243 m (10%).

## 5. Frozen lists (seeded shuffles, chosen before any score)

`FROZEN.json`; GSR valid clips sorted by name.
- C5 cut pairs: consecutive pairs of `numpy.random.default_rng(0).permutation(58)`, first 40 clips: SNGS-037+094, 049+029, 093+051, 089+025, 082+058, 031+023, 087+041, 044+081, 032+055, 039+048, 024+022, 045+038, 042+056, 021+027, 040+083, 043+092, 047+057, 086+095, 053+046, 091+030. Each is scored on the second clip's 750 frames after the first clip's last 100.
- Cost clips: the first 3 of `default_rng(1).permutation(58)`: SNGS-027, SNGS-049, SNGS-079 (167, 167 and 166 frames, from frame 50 of SNGS-027 after the 50 warm-up frames).
