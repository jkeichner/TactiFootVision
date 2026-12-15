"""Run the line network over a split and store the decoded points: ``cache_lines.py --weights W --tag T --split S``.

One ``.npz`` per GSR clip (or ``images.npz`` for SN-Calib) under
``<joint>/cache/<tag>/<split>/``: ``offsets`` (frames + 1), ``cls``, ``xy``
(frame pixels), ``prob`` (float32), with ``manifest.json`` naming the
weights' hash and the settings, written first: a run resumes only into a
folder of the same weights and settings. Batch 1 by default, as the live
run (``check_cache.py`` compares the two). The scoring runs read these; the cost run calls
the network on each frame instead. Uses the GPU: run under ``gpu_job.py``.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

from hbench import cache, data, paths  # noqa: E402
from hjoint.infer import LineModel  # noqa: E402
from hjoint.paths import JOINT  # noqa: E402


def _batches(frames, size: int):
    batch = []
    for frame in frames:
        batch.append(frame)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def cache_dir(tag: str, split: str) -> Path:
    return JOINT / "cache" / tag / split


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--split", required=True, choices=paths.SPLITS)
    p.add_argument("--batch", type=int, default=1, help="1 = as the live (cost) run")
    p.add_argument("--threshold", type=float, default=0.2)
    args = p.parse_args()
    if "test" in args.split:
        raise SystemExit("held-out splits are not run during development")
    out = cache_dir(args.tag, args.split)
    out.mkdir(parents=True, exist_ok=True)
    model = LineModel(Path(args.weights), threshold=args.threshold)
    record = {"weights": str(Path(args.weights).resolve()), "sha256": cache.sha256(Path(args.weights)),
              "batch": args.batch, "prob_dtype": "float32", **model.settings}  # fmt: skip
    manifest = out / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if any(
            old.get(k) != record[k]
            for k in (
                "sha256",
                "threshold",
                "bin",
                "decoder_version",
                "batch",
                "prob_dtype",
            )
        ):
            raise SystemExit(
                f"{out} holds points of other weights or settings; use a new tag"
            )
    elif any(out.glob("*.npz")):
        raise SystemExit(f"{out} has points but no manifest; use a new tag")
    manifest.write_text(
        json.dumps(record | {"commit": paths.git_commit()}, indent=1) + "\n"
    )
    for unit, frame_paths in data.cache_units(args.split).items():
        target = out / f"{unit}.npz"
        if target.exists():
            continue
        started = time.perf_counter()
        offsets, cls, xy, prob = [0], [], [], []
        for batch in _batches(cache.read_frames(frame_paths), args.batch):
            for pts in model.points(batch):
                cls.append(pts.cls.astype(np.uint8))
                xy.append(pts.xy)
                prob.append(pts.prob.astype(np.float32))
                offsets.append(offsets[-1] + len(pts.cls))
        tmp = target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, offsets=np.asarray(offsets, np.int64), cls=np.concatenate(cls),
                            xy=np.concatenate(xy), prob=np.concatenate(prob))  # fmt: skip
        tmp.rename(target)
        print(
            f"{args.split}/{unit}: {len(offsets) - 1} frames, {time.perf_counter() - started:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
