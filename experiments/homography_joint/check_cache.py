"""Cached line points against a live run: ``check_cache.py --tag T --method M [--frames 50]`` (GPU: run under ``gpu_job.py``).

On ``--frames`` frames (half GSR valid, from clips spread over the split,
half SN-Calib valid; seeded), the points the scoring runs read from the
cache are compared with those the network gives live, on the GPU (as the
cache was built: fp16 autocast, batch 1) and on the CPU (float32). For each
pair: whether the kept point sets (probability >= the solver's 0.3) are the
same, the largest probability difference among shared points, and the
distance on the pitch between the two resulting matrices over the lower
frame (``solver.lower_frame``), each solved with METHOD's settings on the
frame alone (``check_live.py`` checks the runs with their state); a frame
where both fail is counted as such, not as a match. Writes
``results/check_cache_<tag>_<method>.json``.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

from hbench import data, paths  # noqa: E402
from hjoint import evidence as E  # noqa: E402
from hjoint import solver as S  # noqa: E402
from hjoint.infer import LineModel  # noqa: E402
from hjoint.paths import JOINT, WEIGHTS  # noqa: E402
from hjoint.points import LinePoints  # noqa: E402

MIN_PROB = 0.3


def cached(tag: str, split: str, unit: str, index: int) -> LinePoints:
    with np.load(JOINT / "cache" / tag / split / f"{unit}.npz") as f:
        lo, hi = f["offsets"][index], f["offsets"][index + 1]
        return LinePoints(
            f["cls"][lo:hi].astype(np.int64), f["xy"][lo:hi], f["prob"][lo:hi]
        )


def matrix(points: LinePoints, size, config) -> np.ndarray | None:
    """The matrix the method's own settings (``config``: a ``JointConfig``) give for one frame, without state."""
    ev = E.add_points(S.Evidence(size), points.cls, points.xy, points.prob, min_prob=config.min_prob,
                      per_class=config.per_class)  # fmt: skip
    return S.solve(ev, config.solver).matrix


def pitch_gap(a, b, size) -> float | None:
    """Largest pitch distance over the lower frame; None when both failed (counted apart), inf when one did."""
    if a is None or b is None:
        return None if a is None and b is None else np.inf
    px = S.lower_frame(size)
    h = np.column_stack([px, np.ones(len(px))])
    pa, pb = h @ a.T, h @ b.T
    return float(
        np.linalg.norm(pa[:, :2] / pa[:, 2:] - pb[:, :2] / pb[:, 2:], axis=1).max()
    )


def compare(a: LinePoints, b: LinePoints, match_px: float = 1.0) -> dict:
    """Kept points (probability >= 0.3) matched by class within ``match_px``: unmatched counts and probability gaps."""
    unmatched, gaps, kept = 0, [0.0], 0
    for first, second in ((a, b), (b, a)):
        for c, xy, prob in zip(first.cls, first.xy, first.prob, strict=True):
            if prob < MIN_PROB:
                continue
            kept += first is a
            same = second.cls == c
            d = (
                np.hypot(*(second.xy[same] - xy).T)
                if same.any()
                else np.array([np.inf])
            )
            j = int(np.argmin(d))
            if d[j] > match_px or second.prob[same][j] < MIN_PROB:
                unmatched += 1
            else:
                gaps.append(abs(float(prob) - float(second.prob[same][j])))
    return {
        "same_kept_set": unmatched == 0,
        "unmatched": unmatched,
        "kept": kept,
        "max_prob_diff": max(gaps),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument(
        "--method",
        required=True,
        help="the registered method whose settings solve the frames",
    )
    p.add_argument("--frames", type=int, default=50)
    args = p.parse_args()
    from hbench.method import METHODS, get

    get("B0")
    config = METHODS[args.method].config
    rng = np.random.default_rng(0)
    clips = data.gsr_clips("valid")
    picks = [
        ("valid", c, int(rng.integers(750)))
        for c in rng.choice(clips, args.frames // 2, replace=False)
    ]
    names = data.calib_names("calib-valid")
    picks += [
        ("calib-valid", "images", int(i))
        for i in rng.choice(len(names), args.frames - len(picks), replace=False)
    ]
    gpu = LineModel(WEIGHTS / f"{args.tag}.pt", "cuda")
    cpu = LineModel(WEIGHTS / f"{args.tag}.pt", "cpu")
    rows = []
    for split, unit, i in picks:
        path = (
            data.gsr_frame_paths(split, unit)[i]
            if split == "valid"
            else paths.calib_root(split) / f"{names[i]}.jpg"
        )
        frame = cv2.imread(str(path))
        size = (frame.shape[1], frame.shape[0])
        c, g, u = (
            cached(args.tag, split, unit, i),
            gpu.points([frame])[0],
            cpu.points([frame])[0],
        )
        mc, mg, mu = (
            matrix(c, size, config),
            matrix(g, size, config),
            matrix(u, size, config),
        )
        rows.append({"frame": f"{split}/{unit}/{i}", "cache_vs_gpu": compare(c, g) | {"pitch_m": pitch_gap(mc, mg, size)},
                     "cache_vs_cpu": compare(c, u) | {"pitch_m": pitch_gap(mc, mu, size)}})  # fmt: skip
    summary = {}
    for k in ("cache_vs_gpu", "cache_vs_cpu"):
        both_failed = sum(r[k]["pitch_m"] is None for r in rows)
        gaps = np.array([r[k]["pitch_m"] for r in rows if r[k]["pitch_m"] is not None])
        summary[k] = {
            "frames_same_kept_set": int(sum(r[k]["same_kept_set"] for r in rows)),
            "max_prob_diff": max(r[k]["max_prob_diff"] for r in rows),
            "frames_both_failed": int(both_failed),
            "frames_one_failed": int(np.isinf(gaps).sum()),
            "pitch_m_max": float(gaps.max()) if len(gaps) else None,
            "pitch_m_median": float(np.median(gaps)) if len(gaps) else None,
            "frames": len(rows),
        }
    out = HERE / "results" / f"check_cache_{args.tag}_{args.method}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "tag": args.tag,
                "method": args.method,
                "summary": summary,
                "frames": rows,
            },
            indent=1,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
