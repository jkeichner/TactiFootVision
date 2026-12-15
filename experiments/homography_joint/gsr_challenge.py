"""The SoccerNet GSR challenge split for ``GUARD_RULE.md`` part 4: ``gsr_challenge.py run [--cuts] ROW ...``.

36 clips of 750 frames at 1920 x 1080, 25 fps, with no labels, from
``SoccerNet/SN-GSR-2025`` (``challenge.zip``, sha256 ``4368c1a5...``; the fetch is
recorded in ``<store>/external/gsr_challenge/fetch_log.jsonl``). Nothing in
this work had read it before part 4.

``run`` runs harness rows live on every clip (``--cuts``: on the disjoint cut
pairs (c_0, c_1), (c_2, c_3), ... of the sorted clips, every frame of the first
clip then every frame of the second), split names ``challenge`` and
``challenge-cuts``; tracks go to the harness's run folders
(``runs/<row>/<split>/<clip>.npz``) with ``run.json``.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

ROOT = Path(
    "/mnt/storage/tactifoot_research/homography_bench/external/gsr_challenge/challenge"
)
WIDTH, HEIGHT, FPS = 1920, 1080, 25.0


def clips() -> list[str]:
    return sorted(p.name for p in ROOT.glob("SNGS-*") if p.is_dir())


def frame_paths(clip: str) -> list[Path]:
    return sorted((ROOT / clip / "img1").glob("*.jpg"))


def length(clip: str) -> int:
    return len(frame_paths(clip))


def cut_pairs() -> list[tuple[str, str]]:
    c = clips()
    return [(c[i], c[i + 1]) for i in range(0, len(c) - 1, 2)]


def cut_name(a: str, b: str) -> str:
    return f"{a}+{b}"


def run(rows: list[str], cuts: bool) -> None:
    import cv2

    from hbench import paths, runner
    from hbench.method import ClipInfo, Inputs

    split = "challenge-cuts" if cuts else "challenge"
    units = (
        [(cut_name(a, b), frame_paths(a) + frame_paths(b)) for a, b in cut_pairs()]
        if cuts
        else [(c, frame_paths(c)) for c in clips()]
    )
    for row in rows:
        method = runner.get(row)
        out = runner.run_dir(row, split)
        out.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        for name, paths_ in units:
            info = ClipInfo(
                split, name, len(paths_), WIDTH, HEIGHT, FPS, Inputs(nets=object())
            )
            boxes = [np.zeros((0, 4), np.float32)] * len(paths_)
            tracks = runner.run_frames(
                method,
                info,
                lambda i, p=paths_: cv2.imread(str(p[i])),
                boxes.__getitem__,
            )
            np.savez_compressed(out / f"{name}.npz", **tracks)
        record = {"method": row, "config": repr(method.config), "split": split, "commit": paths.git_commit(),
                  "weights": runner._weights_record(method), "units": len(units),
                  "wall_seconds": round(time.perf_counter() - started, 1)}  # fmt: skip
        (out / "run.json").write_text(json.dumps(record, indent=1) + "\n")
        print(row, split, record["wall_seconds"], "s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("run",))
    p.add_argument("rows", nargs="+")
    p.add_argument("--cuts", action="store_true")
    args = p.parse_args()
    run(args.rows, args.cuts)


if __name__ == "__main__":
    main()
