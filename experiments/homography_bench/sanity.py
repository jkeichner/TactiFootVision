"""One-off check: the old pitch-keypoints evaluation's GSR test numbers, recomputed with the new code.

The old evaluation (``pitchkp_gsr_eval.py``, ``kp03_r2_refined``) fitted
each frame on its own (no history, no smoothing), on every 5th frame (1, 6,
11, ...), and pooled the frames of all clips: ``availability`` = share of
frames with a person on the pitch that get a matrix; ``median_m`` and
``p90_m`` of the per-frame error (the median over the frame's people, feet
beyond the horizon at 125 m) over the frames with a matrix. It ran at 720p;
this run is at 1080p. ``sanity.py --method B0-single --split test`` prints and
writes ``results/sanity.json``.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from hbench import data, geometry, paths, runner  # noqa: E402

CAP_M = float(np.hypot(105, 68))
OLD = {"availability": 0.855, "median_m": 0.46, "p90_m": 1.47}


def frame_errors(method: str, split: str, track: str) -> tuple[list, list]:
    has, errors = [], []
    for clip in data.gsr_clips(split):
        gsr = data.read_gsr(split, clip)
        matrices = runner.load_tracks(method, split, clip)[track]
        for t in range(0, gsr.n, 5):
            if not gsr.labelled[t]:
                continue
            rows = gsr.people(t)
            pitch = gsr.person_pitch[rows]
            good = np.isfinite(pitch).all(1)
            good[good] = data.on_pitch(pitch[good])
            if not good.any():
                continue
            m = matrices[t]
            ok_matrix = geometry.usable(m)
            has.append(ok_matrix)
            if not ok_matrix:
                continue
            box = gsr.person_box[rows[good]]
            feet = np.column_stack([(box[:, 0] + box[:, 2]) / 2, box[:, 3]])
            xy, ok = geometry.to_pitch(m, feet, (gsr.width, gsr.height))
            e = np.where(ok, np.minimum(np.hypot(*(xy - pitch[good]).T), CAP_M), CAP_M)
            errors.append(float(np.median(e)))
    return has, errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="B0-single")
    parser.add_argument("--split", default="test")
    parser.add_argument("--track", default="causal")
    args = parser.parse_args()
    has, errors = frame_errors(args.method, args.split, args.track)
    new = {
        "frames": len(has),
        "availability": float(np.mean(has)),
        "median_m": float(np.median(errors)),
        "p90_m": float(np.percentile(errors, 90)),
    }
    record = {
        "method": args.method,
        "split": args.split,
        "track": args.track,
        "new": new,
        "old": OLD,
    }
    out = paths.TABLES / "sanity.json"
    previous = json.loads(out.read_text()) if out.exists() else []
    previous = [
        r
        for r in previous
        if (r["method"], r["split"], r["track"])
        != (args.method, args.split, args.track)
    ]
    out.write_text(json.dumps([*previous, record], indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
