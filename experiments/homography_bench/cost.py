"""G1/G2 cost of a method: ``cost.py --method NAME --device gpu|cpu [--runs 5]``.

From a decoded 1920 x 1080 BGR array to the matrix, batch 1, frames in order:
50 warm-up frames, then the same 500 frames from the 3 frozen GSR valid clips
(``results/FROZEN.json``), 5 runs. The keypoint network runs for real; the
person boxes come from the cache (the pipeline has them anyway). ``gpu``
synchronises CUDA before each timestamp; ``cpu`` hides the GPU. Both keep
at most 4 CPU threads at work (protocols ``cpu-v2`` and ``gpu-v2``,
``hbench.threads``: torch intra-op 4 and inter-op 1, OpenCV 4, every BLAS
pool 1, OpenMP threads sleeping when idle; set again after the warm-up and
before each run, since Ultralytics resets torch to 8 threads and OpenCV to
1, and checked after each run). A whole-clip step (``finish``) is timed over its clip, divided by
its frames and added to each of them, and reported separately. Stages are
timed by wrapping the package functions: network (keypoints, square canvas
included), RANSAC (``HomographyEstimator._fit``), masks (``line_masks``),
refinement (``LineRefiner.refine`` without its masks), smoothing
(``finish``). The 1-minute load average is recorded at the start and end
of each run (``runs[i].load_1min``) and once before anything is loaded
(``summary.load_before_1min``); each run also records the CPU it used
itself (``own_cpu_threads``: process CPU time over wall time, children
included). The background load is the larger of the first value and, per
run, its load minus its own CPU; compare.py does not accept a run whose
background load went above 3, so run it on a quiet machine.
Writes ``results/<method>/cost_<device>.json``.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ARGS = argparse.ArgumentParser(description=__doc__)
ARGS.add_argument("--method", required=True)
ARGS.add_argument("--device", required=True, choices=("gpu", "cpu"))
ARGS.add_argument("--runs", type=int, default=5)
ARGS.add_argument("--frames", type=int, default=500)
ARGS.add_argument("--warmup", type=int, default=50)
ARGS.add_argument(
    "--out",
    type=Path,
    help="folder for the record (default results/<method>; a diagnostic writes elsewhere)",
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hbench import threads  # noqa: E402  (imports nothing heavy)

if __name__ == "__main__":
    _args = ARGS.parse_args()
    threads.prepare_env(
        _args.device
    )  # before numpy, scipy, cv2 and torch load their pools


import cv2  # noqa: E402
import numpy as np  # noqa: E402

from hbench import cache, data, frozen, networks, paths  # noqa: E402
from hbench.method import ClipInfo, Inputs, get  # noqa: E402

STAGES = ("network", "ransac", "masks", "refinement", "smoothing", "other")


class Timers:
    def __init__(self, sync) -> None:
        self.sync = sync
        self.reset()

    def reset(self) -> None:
        self.current = dict.fromkeys(STAGES, 0.0)

    def wrap(self, owner, attr: str, stage: str, minus: str | None = None):
        original = getattr(owner, attr)
        timers = self

        def wrapped(*a, **k):
            before = dict(timers.current)
            timers.sync()
            start = time.perf_counter()
            out = original(*a, **k)
            timers.sync()
            spent = time.perf_counter() - start
            if minus is not None:  # time of an inner stage counted on its own
                spent -= timers.current[minus] - before[minus]
            timers.current[stage] += spent
            return out

        setattr(owner, attr, wrapped)


def frames_of(clips: list[str], total: int, warmup: int):
    """Warm-up frames (first clip) and the measured frames, split evenly over the clips, decoded."""
    per = [
        total // len(clips) + (1 if i < total % len(clips) else 0)
        for i in range(len(clips))
    ]
    measured = []
    for clip, count in zip(clips, per, strict=True):
        frame_paths = data.gsr_frame_paths("valid", clip)
        start = warmup if clip == clips[0] else 0
        measured.append(
            (
                clip,
                start,
                [cv2.imread(str(p)) for p in frame_paths[start : start + count]],
            )
        )
    warm = [
        cv2.imread(str(p)) for p in data.gsr_frame_paths("valid", clips[0])[:warmup]
    ]
    return warm, measured


def _wrap_b0_stages(timers) -> None:
    """B0's package stages (RANSAC, masks, refinement), where the package still has them.

    The package's line-model estimator (ADR 0005) replaced them; a run of a
    commit after that port records these three stages as 0.
    """
    import importlib

    import tactifoot_vision.pitch.homography as ph

    if not hasattr(ph.HomographyEstimator, "_fit"):
        return
    pl = importlib.import_module("tactifoot_vision.pitch.lines")
    timers.wrap(ph.HomographyEstimator, "_fit", "ransac")
    timers.wrap(pl, "line_masks", "masks")
    timers.wrap(pl.LineRefiner, "refine", "refinement", minus="masks")


def main() -> None:
    args = _args
    load_before = os.getloadavg()[0]  # before this process adds its own load
    import torch

    gpu = args.device == "gpu"
    if gpu and not torch.cuda.is_available():
        raise SystemExit("no GPU")
    threads.apply(args.device)  # inter-op 1 has to be set before any inter-op work
    sync = torch.cuda.synchronize if gpu else (lambda: None)
    clips = frozen.load()["cost_clips"]
    warm, measured = frames_of(clips, args.frames, args.warmup)

    started = time.perf_counter()
    nets = networks.Networks("cuda" if gpu else "cpu", detector=False)
    startup_s = time.perf_counter() - started

    timers = Timers(sync)
    timers.wrap(networks.Networks, "keypoints", "network")
    _wrap_b0_stages(timers)

    def run_clip(
        clip: str, offset: int, frames: list
    ) -> tuple[list[float], list[dict], float]:
        cached = cache.load("valid", clip)
        method = get(args.method)
        info = ClipInfo(
            "valid",
            clip,
            len(frames),
            data.WIDTH,
            data.HEIGHT,
            data.FPS,
            Inputs(nets=nets),
        )
        method.start(info)
        steps, times, stages = [], [], []
        for i, frame in enumerate(frames):
            timers.reset()
            sync()
            t0 = time.perf_counter()
            steps.append(method.step(frame, cached.people(offset + i), i))
            sync()
            times.append(time.perf_counter() - t0)
            stages.append(dict(timers.current))
        sync()
        t0 = time.perf_counter()
        method.finish(steps)
        finish = time.perf_counter() - t0
        return times, stages, finish

    run_clip(clips[0], 0, warm)
    threads.apply(args.device)  # Ultralytics reset them in its first predict
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    runs = []
    for _ in range(args.runs):
        threads.apply(args.device)
        load_start = os.getloadavg()[0]
        cpu_start, wall_start = threads.cpu_seconds(), time.perf_counter()
        times, stages, finishes = [], [], []
        for clip, offset, frames in measured:
            t, s, f = run_clip(clip, offset, frames)
            share = f / len(frames)
            times += [x + share for x in t]
            for st in s:
                st["smoothing"] = share
                st["other"] = 0.0
            stages += s
            finishes.append(f)
        ms = np.array(times) * 1000
        stage_ms = {
            k: float(np.median([st[k] for st in stages]) * 1000) for k in STAGES
        }
        stage_mean = {
            k: float(np.mean([st[k] for st in stages]) * 1000) for k in STAGES
        }
        stage_mean["other"] = float(
            ms.mean() - sum(v for k, v in stage_mean.items() if k != "other")
        )
        runs.append({"p50": float(np.median(ms)), "p95": float(np.percentile(ms, 95)), "mean": float(ms.mean()),
                     "stage_median_ms": stage_ms, "stage_mean_ms": stage_mean,
                     "finish_s": finishes, "load_1min": [load_start, os.getloadavg()[0]],
                     "own_cpu_threads": (threads.cpu_seconds() - cpu_start) / (time.perf_counter() - wall_start),
                     "threads": threads.check(args.device)})  # fmt: skip
    import resource

    p50s = [r["p50"] for r in runs]
    median_run = runs[int(np.argsort(p50s)[len(p50s) // 2])]
    summary = {
        "p50": median_run["p50"],
        "p95": median_run["p95"],
        "lowest_p50": min(p50s),
        "highest_p50": max(p50s),
        "stage_mean_ms": median_run["stage_mean_ms"],
        "smoothing_whole_clip_s": median_run["finish_s"],
        "vram_gb": torch.cuda.max_memory_reserved() / 1e9 if gpu else 0.0,
        "vram_allocated_gb": torch.cuda.max_memory_allocated() / 1e9 if gpu else 0.0,
        "ram_peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "weights_mb": paths.KEYPOINT_WEIGHTS.stat().st_size / 1e6,
        "startup_s": startup_s,
        "training_gpu_hours": 0.0,
        "load_before_1min": load_before,
        "max_load_1min": max(x for r in runs for x in r["load_1min"]),
        "own_threads": max(r["own_cpu_threads"] for r in runs),
        "own_threads_source": "measured: process CPU time over wall time per run, children included",
    }
    # each run's load (start and end) minus the CPU the run itself used
    summary["max_background_load_1min"] = max(
        load_before, *(max(r["load_1min"]) - r["own_cpu_threads"] for r in runs)
    )
    record = {
        "method": args.method,
        "device": args.device,
        "clips": clips,
        "frames": args.frames,
        "warmup": args.warmup,
        "commit": paths.git_commit(),
        "gpu_name": torch.cuda.get_device_name(0) if gpu else None,
        "summary": summary,
        "threads": {"protocol": threads.PROTOCOL[args.device], **threads.state()},
        "runs": runs,
        "note": "ram_peak_gb includes the decoded frames held in memory (about 3.4 GB for 550 1080p frames)",
    }
    out = args.out or paths.TABLES / args.method
    out.mkdir(parents=True, exist_ok=True)
    (out / f"cost_{args.device}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    if summary["max_background_load_1min"] > 3:
        print(
            f"background load reached {summary['max_background_load_1min']:.1f} (> 3): "
            "compare.py will not accept this run"
        )


if __name__ == "__main__":
    main()
