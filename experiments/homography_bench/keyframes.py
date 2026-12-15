"""How GSR's line labels move from frame to frame: key frames and interpolation (``results/keyframes.json``).

For every clip of a split: the share of frames whose labelled line points
lie on a straight line in time between their neighbours (second difference
below ``data.KEY_FRAME_PX``, i.e. interpolated), the key frames, the gaps
between key frames, and the ``lines`` truth frames B1 is scored on.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from hbench import data, lines, paths  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="valid")
    args = parser.parse_args()
    per_clip, gaps = {}, []
    for clip in data.gsr_clips(args.split):
        gsr = data.read_gsr(args.split, clip)
        key = gsr.key_frames & gsr.labelled
        idx = np.flatnonzero(key)
        gaps += np.diff(idx).tolist()
        determined = np.array([lines.determined(x) for x in gsr.lines])
        per_clip[clip] = {
            "labelled": int(gsr.labelled.sum()),
            "key_frames": int(key.sum()),
            "line_truth_frames": int((key & determined).sum()),
            "determined_frames": int((determined & gsr.labelled).sum()),
            "camera_frames": int(sum(m is not None for m in gsr.camera)),
            "camera_residual_px_median": float(np.nanmedian(gsr.camera_residual)),
        }
    totals = {
        k: int(sum(v[k] for v in per_clip.values()))
        for k in (
            "labelled",
            "key_frames",
            "line_truth_frames",
            "determined_frames",
            "camera_frames",
        )
    }
    gaps = np.array(gaps)
    record = {
        "split": args.split,
        "threshold_px": data.KEY_FRAME_PX,
        "totals": totals,
        "key_share": totals["key_frames"] / totals["labelled"],
        "gap_frames": {
            "median": float(np.median(gaps)),
            "p10": float(np.percentile(gaps, 10)),
            "p90": float(np.percentile(gaps, 90)),
            "share_gap_1": float(np.mean(gaps == 1)),
        },  # fmt: skip
        "per_clip": per_clip,
    }
    out = paths.TABLES / f"keyframes_{args.split}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "per_clip"}, indent=1))


if __name__ == "__main__":
    main()
