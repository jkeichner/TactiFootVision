"""Run a method over a split's clips (or SN-Calib images) on the cached network outputs, in parallel processes."""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from hbench import cache, data, frozen, paths
from hbench.method import ClipInfo, Inputs, Step, get

CALIB_CHUNK = 100  # SN-Calib images per task


def run_dir(method: str, split: str) -> Path:
    return paths.RUNS / method / split


def as_array(matrices: list) -> np.ndarray:
    out = np.full((len(matrices), 3, 3), np.nan)
    for i, m in enumerate(matrices):
        if m is not None:
            out[i] = m
    return out


def run_frames(method, info: ClipInfo, frames, boxes) -> dict[str, np.ndarray]:
    """``frames(i)`` -> the decoded frame or None, ``boxes(i)`` -> people boxes. Returns the clip's tracks."""
    from hbench.smooth import smooth

    method.start(info)
    steps: list[Step] = []
    for i in range(info.n_frames):
        steps.append(
            method.step(frames(i) if method.needs_frame else None, boxes(i), i)
        )
    causal = [s.matrix for s in steps]
    final = method.finish(steps)
    if final is None:
        final = causal
    if len(final) != info.n_frames:
        raise ValueError(
            f"{method.name}.finish returned {len(final)} matrices for {info.n_frames} frames"
        )
    shared = (
        smooth(causal, info.fps, (info.width, info.height))
        if info.n_frames > 1
        else causal
    )
    return {
        "causal": as_array(causal),
        "final": as_array(final),
        "shared": as_array(shared),
        "fresh": np.array([s.fresh for s in steps], bool),
        "confidence": np.array(
            [np.nan if s.confidence is None else s.confidence for s in steps]
        ),
    }


REFERENCE = "A8"  # GSR's own camera matrix (rebuilt from the labels): a reference row, not a method


def _reference_tracks(split: str, clip: str) -> dict[str, np.ndarray]:
    camera = as_array(data.read_gsr(split, clip).camera)
    present = np.isfinite(camera).all((1, 2))
    return {"causal": camera, "final": camera, "shared": camera, "fresh": present,
            "confidence": np.full(len(camera), np.nan)}  # fmt: skip


def concat(a: cache.CachedClip, b: cache.CachedClip) -> cache.CachedClip:
    """Clip ``a`` followed by clip ``b``, as one clip (the C5 cuts)."""
    return cache.CachedClip(
        np.concatenate([a.kp_xy, b.kp_xy]),
        np.concatenate([a.kp_conf, b.kp_conf]),
        np.concatenate([a.kp_instance, b.kp_instance]),
        np.concatenate([a.box_offsets[:-1], b.box_offsets + a.box_offsets[-1]]),
        np.concatenate([a.boxes, b.boxes]),
        np.concatenate([a.box_conf, b.box_conf]),
    )


def tail(c: cache.CachedClip, frames: int) -> cache.CachedClip:
    start = len(c) - frames
    lo = c.box_offsets[start]
    return cache.CachedClip(c.kp_xy[start:], c.kp_conf[start:], c.kp_instance[start:],
                            c.box_offsets[start:] - lo, c.boxes[lo:], c.box_conf[lo:])  # fmt: skip


def _gsr_task(args) -> tuple[str, float]:
    import cv2

    method_name, split, clip, out = args
    cv2.setNumThreads(1)
    started = time.perf_counter()
    if method_name == REFERENCE:
        np.savez_compressed(out / f"{clip}.npz", **_reference_tracks(split, clip))
        return clip, time.perf_counter() - started
    method = get(method_name)
    if "+" in clip:  # a C5 cut: the first clip's last frames, then the second clip
        first, second = clip.split("+")
        cached = concat(
            tail(cache.load(split, first), frozen.CUT_TAIL), cache.load(split, second)
        )
        frame_paths = data.gsr_frame_paths(split, first)[
            -frozen.CUT_TAIL :
        ] + data.gsr_frame_paths(split, second)
    else:
        cached = cache.load(split, clip)
        frame_paths = data.gsr_frame_paths(split, clip, len(cached))
    info = ClipInfo(
        split, clip, len(cached), data.WIDTH, data.HEIGHT, data.FPS, Inputs(cached)
    )
    tracks = run_frames(
        method, info, lambda i: cv2.imread(str(frame_paths[i])), cached.people
    )
    np.savez_compressed(out / f"{clip}.npz", **tracks)
    return clip, time.perf_counter() - started


def _calib_task(args) -> tuple[int, dict, float]:
    import cv2

    method_name, split, start, names = args
    cv2.setNumThreads(1)
    started = time.perf_counter()
    method = get(method_name)
    cached = cache.load(split, "images")
    root = paths.calib_root(split)
    parts = []
    for k, name in enumerate(names):
        index = start + k
        info = ClipInfo(
            split, name, 1, 960, 540, data.FPS, Inputs(cached).with_offset(index)
        )
        parts.append(
            run_frames(
                method, info, lambda i, n=name: cv2.imread(str(root / f"{n}.jpg")),
                lambda i, j=index: cached.people(j),
            )
        )  # fmt: skip
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return start, merged, time.perf_counter() - started


def run(
    method_name: str, split: str, clips: list[str] | None = None, workers: int = 14
) -> dict:
    """Run ``method_name`` on ``split``; returns the run record (also ``run.json``)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if method_name == REFERENCE and split not in paths.GSR_SPLITS:
        raise SystemExit("A8 (GSR's camera) exists on GSR only")
    method = get(method_name) if method_name != REFERENCE else None
    out = run_dir(method_name, split)
    out.mkdir(parents=True, exist_ok=True)
    started, clock = datetime.now(UTC), time.perf_counter()
    seconds: dict[str, float] = {}
    with ProcessPoolExecutor(workers) as pool:
        if split in paths.GSR_SPLITS:
            names = clips or data.gsr_clips(split)
            if split == "valid" and not clips and method_name != REFERENCE:
                names = names + ["+".join(p) for p in frozen.load()["cut_pairs"]]
            # the cuts first: they are the longest tasks
            names = sorted(names, key=lambda c: "+" not in c)
            tasks = [(method_name, split, c, out) for c in names]
            for clip, s in pool.map(_gsr_task, tasks):
                seconds[clip] = round(s, 2)
        else:
            names = data.calib_names(split)
            chunks = [
                (method_name, split, i, names[i : i + CALIB_CHUNK])
                for i in range(0, len(names), CALIB_CHUNK)
            ]
            results = sorted(pool.map(_calib_task, chunks), key=lambda r: r[0])
            merged = {
                k: np.concatenate([r[1][k] for r in results]) for k in results[0][1]
            }
            np.savez_compressed(out / "images.npz", names=np.array(names), **merged)
            seconds = {f"chunk{r[0]}": round(r[2], 2) for r in results}
    record = {
        "method": method_name,
        "config": repr(method.config)
        if method
        else "GSR camera rebuilt from bbox_pitch_raw",
        "split": split,
        "clips": clips,
        "commit": paths.git_commit(),
        "weights": _weights_record(method),
        "cache_manifest": json.loads(
            (cache.cache_dir(split) / "manifest.json").read_text()
        )
        | {"built": "..."},
        "started": started.isoformat(timespec="seconds"),
        "wall_seconds": round(time.perf_counter() - clock, 1),
        "workers": workers,
        "task_seconds": seconds,
    }
    (out / "run.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def _weights_record(method) -> dict | None:
    """The live weights file of a method that has one (``config.weights``): its path and sha256."""
    weights = getattr(getattr(method, "config", None), "weights", None)
    if not isinstance(weights, str | Path) or not Path(weights).is_file():
        return None
    import hashlib

    return {
        "path": str(weights),
        "sha256": hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
    }


def load_tracks(method: str, split: str, clip: str) -> dict[str, np.ndarray]:
    with np.load(run_dir(method, split) / f"{clip}.npz") as f:
        return {k: f[k] for k in f.files}
