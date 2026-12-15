"""Seed spread of a method (METRICS.md I): ``seeds.py --method NAME [--workers 4]``.

Runs the method on every GSR valid clip (the C5 cut pairs left out) three
times, with inference seeds 0, 1 and 2: before each clip ``random``,
``numpy``, ``cv2.setRNGSeed`` and ``torch.manual_seed`` get the seed. Scores
the ``final`` track's AUC5 (A2) per clip and writes the three means and
their spread (max - min) to ``results/NAME/seeds.json``, which
``compare.py`` reads for the seeds guardrail (spread at most 0.005).

The runs read the cached network outputs, like every scoring run, so the
seeds vary RANSAC and any other random step of the method, not the networks
(whose inference is deterministic on the cached frames). OpenCV's
``findHomography`` RANSAC draws from its own fixed-seed generator and does
not follow ``cv2.setRNGSeed``, so B0 and B0-kp (keypoint RANSAC, then a
deterministic least-squares line fit) have a spread of 0 by construction;
a method with its own random steps (numpy, torch, ``random``) is varied.

Single-threaded workers (OpenMP, MKL, OpenBLAS, OpenCV and torch at 1
thread); run it under ``nice -n 10`` on a shared machine. Each finished
clip goes to ``<storage>/seed_progress/NAME.jsonl``; a rerun resumes from
it (``--fresh`` starts over), and the file is removed once seeds.json is
written.
"""

import argparse
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from hbench import cache, data, metrics, paths, runner  # noqa: E402
from hbench.method import ClipInfo, Inputs, get  # noqa: E402
from hbench.seeding import seed_everything, single_thread  # noqa: E402

SEEDS = (0, 1, 2)
PROGRESS = paths.STORAGE / "seed_progress"


def _task(args) -> tuple[int, str, dict]:
    import cv2

    method_name, seed, clip = args
    seed_everything(seed)
    method = get(method_name)
    cached = cache.load("valid", clip)
    frame_paths = data.gsr_frame_paths("valid", clip, len(cached))
    info = ClipInfo(
        "valid", clip, len(cached), data.WIDTH, data.HEIGHT, data.FPS, Inputs(cached)
    )
    tracks = runner.run_frames(
        method, info, lambda i: cv2.imread(str(frame_paths[i])), cached.people
    )
    truth = metrics.clip_truth(data.read_gsr("valid", clip))
    values, _ = metrics.score_clip(truth, tracks["final"], None, None)
    return seed, clip, {k: values[k] for k in ("A2_auc5", "A3_p90")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--fresh", action="store_true", help="discard the progress file and start over"
    )
    args = parser.parse_args()
    get(args.method)  # fails early on an unknown name
    clips = data.gsr_clips("valid")
    started, clock = datetime.now(UTC), time.perf_counter()
    per_clip: dict[int, dict[str, dict]] = {seed: {} for seed in SEEDS}
    # Every finished clip is appended to a progress file, so an interrupted
    # run resumes where it stopped; the file goes once seeds.json is written.
    progress = PROGRESS / f"{args.method}.jsonl"
    progress.parent.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        progress.unlink(missing_ok=True)
    for line in progress.read_text().splitlines() if progress.exists() else []:
        row = json.loads(
            line
        )  # a torn last line from a crash raises here: delete it or use --fresh
        per_clip[row["seed"]][row["clip"]] = row["values"]
    tasks = [(args.method, s, c) for s in SEEDS for c in clips if c not in per_clip[s]]
    with (
        ProcessPoolExecutor(args.workers, initializer=single_thread) as pool,
        open(progress, "a") as log,
    ):
        for future in as_completed([pool.submit(_task, t) for t in tasks]):
            seed, clip, values = future.result()
            per_clip[seed][clip] = values
            log.write(json.dumps({"seed": seed, "clip": clip, "values": values}) + "\n")
            log.flush()
            os.fsync(log.fileno())
    auc5 = {
        str(s): float(np.mean([v["A2_auc5"] for _, v in sorted(per_clip[s].items())]))
        for s in SEEDS
    }
    p90 = {
        str(s): float(np.mean([v["A3_p90"] for _, v in sorted(per_clip[s].items())]))
        for s in SEEDS
    }
    record = {
        "method": args.method,
        "split": "valid",
        "track": "final",
        "seeds": list(SEEDS),
        "auc5": auc5,
        "spread": max(auc5.values()) - min(auc5.values()),
        "a3_p90": p90,
        "note": (
            "Scoring runs read the cached network outputs, so the seeds (random, numpy, "
            "cv2.setRNGSeed, torch.manual_seed, set before each clip) vary RANSAC and any "
            "other random step of the method, not the networks. OpenCV's findHomography "
            "RANSAC uses its own fixed-seed generator and does not follow cv2.setRNGSeed, "
            "so the package estimator (B0, B0-kp) is deterministic by construction. GSR valid "
            "clips without the C5 cut pairs; AUC5 of the final track, mean over clips."
        ),
        "commit": paths.git_commit(),
        "started": started.isoformat(timespec="seconds"),
        "wall_seconds": round(time.perf_counter() - clock, 1),
        "workers": args.workers,
        "per_clip": {str(s): per_clip[s] for s in SEEDS},
    }
    out = paths.TABLES / args.method
    out.mkdir(parents=True, exist_ok=True)
    (out / "seeds.json").write_text(json.dumps(record, indent=1) + "\n")
    progress.unlink()
    print(
        json.dumps(
            {k: record[k] for k in ("method", "auc5", "spread", "wall_seconds")},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
