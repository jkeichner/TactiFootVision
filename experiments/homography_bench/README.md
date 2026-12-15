# Homography benchmark

The harness for `METRICS.md` (v1). Code in `hbench/`, scripts beside this file, small result tables in `results/`; caches, runs and per-frame details in `/mnt/storage/tactifoot_research/homography_bench/` (`HBENCH_STORAGE` overrides it).

## Run, score, compare

```bash
E=experiments/homography_bench
uv run python $E/run.py --method NAME --split valid           # also test, calib-valid, calib-test
uv run python $E/score.py --method NAME --split valid         # results/NAME/valid/metrics.{json,md}
uv run python $E/run.py --method NAME --split calib-valid && uv run python $E/score.py --method NAME --split calib-valid
nice -n 10 uv run python $E/seeds.py --method NAME --workers 4   # results/NAME/seeds.json
uv run python $E/cost.py --method NAME --device gpu           # GPU lock first: agent-state gpu busy ...
uv run python $E/cost.py --method NAME --device cpu
uv run python $E/compare.py B0 NAME                           # results/compare/NAME_vs_B0.{json,md}
```

- `compare.py` needs both methods run and scored on `valid` and `calib-valid` (`--held-out`: `test` and `calib-test`). A run on `valid` without `--clips` also runs the 20 frozen C5 cut pairs (`results/FROZEN.json`).
- The verdict is `beats_baseline: True` or `False` only when every headline number and every guardrail is measured. Otherwise it is `incomplete`, and `missing` lists what to run: cost `gpu`, cost `cpu`, VRAM (from the `gpu` cost run), seeds, the C5 pairs. Failed guardrails are listed either way.
- `seeds.py` runs the method on GSR valid with seeds 0, 1, 2 and records the AUC5 spread (guardrail: at most 0.005). Scoring runs read cached network outputs, so the seeds vary only the method's own random steps; OpenCV's RANSAC ignores `cv2.setRNGSeed`, so the package estimator gives 0.
- `cost.py` records the 1-minute load average before and during its runs and the CPU each run uses itself (process CPU time over wall time, children included). A run whose background load (load minus its own CPU) went above 3 is not accepted: re-run it on a quiet machine. `accept_cost.py --method NAME --device D --by WHO --reason WHY` accepts a record by hand (an `acceptance` field: who, why, when), e.g. a record of the older cost.py whose check subtracted a nominal 4 threads although the run kept about 7 busy.
- Thread protocols (`hbench/threads.py`, described in `hbench/costrecord.py`). `cpu-v2` and `gpu-v2` keep at most 4 CPU threads at work: torch 4 and inter-op 1, OpenCV 4, BLAS 1, passive OpenMP, set again after the warm-up and before each run (Ultralytics' first CPU predict resets torch to 8 threads, its import OpenCV to 1) and checked after each run; `gpu-v2` runs the networks on the GPU. `compare.py` compares two cost records only under the same protocol; records without one are `cpu-v1` (about 7 cores busy) or `gpu-v1` (CPU pools uncapped, up to every core).
- **From now on METRICS.md's rule uses `cpu-v2` and `gpu-v2` records** (METRICS.md itself is unchanged). `cpu`: B0 407.2 ms, so the `cpu` guardrail is at most 509 ms (1.25 x B0); the superseded `cpu-v1` values were 277.2 ms (B0) and 190.0 ms (B0-kp). `gpu`: B0 84.6 ms under `gpu-v2` (B0-kp 11.8 ms); B0 misses METRICS.md's 40 ms, so the `gpu` limit is "not worse than B0": at most 84.6 ms, read by `compare.py` from B0's `gpu-v2` record. The superseded `gpu-v1` values were 96.4 ms (B0) and 12.1 ms (B0-kp); a `gpu-v1` candidate record is incomparable with B0's `gpu-v2` one.
- A candidate's cost wrapper follows the protocol through `hbench.threads`: `prepare_env(device)` before numpy, scipy, cv2 and torch are imported, then `cost.main()`, which calls `apply(device)` after the warm-up and before each run, `check(device)` after each run, and writes the `threads` field. A wrapper that sets pools itself drifts and fails `check`. `cost.py --out DIR` writes the record elsewhere (diagnostics).
- `tables.py` puts several methods side by side.

## Add a method

1. Write `hbench/methods/<name>.py` with a frozen config dataclass and a subclass of `hbench.method.Method`; `hbench/methods/b0.py` is the example.
2. `start(info)`: reset per clip. `info.inputs.keypoints(index, frame)` gives the keypoint model's first instance (32 `xy`, `conf`, `instance_conf`), cached in scoring runs and computed live in the cost run.
3. `step(frame, boxes, index) -> Step(matrix or None, fresh, confidence)`: causal, frame -> pitch (105 x 68 m, corner origin). `frame` is `None` unless the class sets `needs_frame = True`; `boxes` are the detector's people boxes (xyxy).
4. `finish(steps)`: the `final` track (whole clip allowed), or `None` for the causal matrices.
5. Register: `register("NAME", MyMethod, MyConfig(...))`, and import the module in `hbench/methods/__init__.py`.
6. Run `run.py` and `score.py` on `valid` and `calib-valid`, `seeds.py`, `cost.py` on `gpu` and `cpu`, then `compare.py B0 NAME`.

## Truth

GSR v1.3 ships no camera: GSR's camera matrix (A8, `grid`, A6, A9, D1, D3) is rebuilt per frame from `bbox_pitch_raw` (see `hbench/data.py`). `results/BASELINE.md` and `results/DECISIONS.md` record this and the other choices.
