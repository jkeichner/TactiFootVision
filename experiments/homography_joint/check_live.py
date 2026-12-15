"""A live, uncached run of a method against its cached scoring run: ``check_live.py run|compare --method M``.

``run --device cached|gpu|cpu``: runs ``METHOD`` through the benchmark's
adapter, frame by frame with its state (``runner.run_frames``, as a scoring
run), on ``CLIPS`` of GSR valid: from the cached line points (``cached``),
or with the line network live on the decoded frames on the GPU (``gpu``,
take the GPU lock) or the CPU (``cpu``: run it with CUDA hidden; torch at
4 threads). Tracks go to ``<joint>/live_check/METHOD/<device>/<clip>.npz``.

``compare``: per clip and per frame, the live tracks against the cached
one: both have a matrix (the largest pitch distance over the lower frame),
one failed, or both failed (counted as such, never as a match); and the
clip's AUC5 and p90 (``final`` track) for each. Writes
``results/live_check_METHOD.json``.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

# SNGS-035 opens on a view with three line classes, SNGS-029 goes through the symmetric fit after a
# dropped hold; the other four are seeded (default_rng(3)) from GSR valid.
CLIPS = ("SNGS-035", "SNGS-029")
DEVICES = ("cached", "gpu", "cpu")


def clips() -> list[str]:
    from hbench import data

    # the four seeded clips are drawn as in the first check (SNGS-035 left out of the pool), so they stay the same
    others = [c for c in data.gsr_clips("valid") if c != "SNGS-035"]
    seeded = np.random.default_rng(3).choice(others, 4, replace=False).tolist()
    return list(CLIPS) + sorted(c for c in seeded if c not in CLIPS)


def out_dir(method: str, device: str) -> Path:
    from hjoint.paths import JOINT

    return JOINT / "live_check" / method / device


class _Live:
    """Stands in for the networks of a live run: the lines-only method reads no keypoints."""

    def keypoints(self, frame):
        raise RuntimeError("a lines-only method does not read keypoints")


def run(method_name: str, device: str) -> None:
    import cv2

    from hbench import cache, data, runner
    from hbench.method import ClipInfo, Inputs, get

    if device == "cpu":
        import torch

        if torch.cuda.is_available():
            raise SystemExit("run the cpu check with CUDA_VISIBLE_DEVICES=''")
        torch.set_num_threads(4)
    out = out_dir(method_name, device)
    out.mkdir(parents=True, exist_ok=True)
    for clip in clips():
        method = get(method_name)
        cached = cache.load("valid", clip)
        inputs = Inputs(cached) if device == "cached" else Inputs(nets=_Live())
        info = ClipInfo(
            "valid", clip, len(cached), data.WIDTH, data.HEIGHT, data.FPS, inputs
        )
        paths = data.gsr_frame_paths("valid", clip, len(cached))
        tracks = runner.run_frames(
            method, info, lambda i, p=paths: cv2.imread(str(p[i])), cached.people
        )
        np.savez_compressed(out / f"{clip}.npz", **tracks)
        print(device, clip, flush=True)


def _gap(a: np.ndarray, b: np.ndarray, px: np.ndarray) -> float:
    pa, pb = px @ a.T, px @ b.T
    return float(
        np.linalg.norm(pa[:, :2] / pa[:, 2:] - pb[:, :2] / pb[:, 2:], axis=1).max()
    )


def compare(method_name: str) -> None:
    from hbench import data, metrics
    from hjoint.solver import lower_frame

    px = np.column_stack([lower_frame((data.WIDTH, data.HEIGHT)), np.ones(20)])
    record = {"method": method_name, "clips": {}}
    for clip in clips():
        tracks = {
            d: dict(np.load(out_dir(method_name, d) / f"{clip}.npz")) for d in DEVICES
        }
        truth = metrics.clip_truth(data.read_gsr("valid", clip))
        row = {}
        for d in DEVICES:
            values, _ = metrics.score_clip(
                truth, tracks[d]["final"], tracks[d]["fresh"], None
            )
            row[d] = {"auc5": values["A2_auc5"], "p90_m": values["A3_p90"]}
        for d in ("gpu", "cpu"):
            a, b = tracks["cached"]["causal"], tracks[d]["causal"]
            ok_a, ok_b = np.isfinite(a).all((1, 2)), np.isfinite(b).all((1, 2))
            both = ok_a & ok_b
            gaps = np.array([_gap(a[i], b[i], px) for i in np.flatnonzero(both)])
            row[f"cached_vs_{d}"] = {
                "frames": len(a),
                "both_matrix": int(both.sum()),
                "one_failed": int((ok_a ^ ok_b).sum()),
                "both_failed": int((~ok_a & ~ok_b).sum()),
                "identical": int((gaps == 0).sum()) if len(gaps) else 0,
                "pitch_gap_m_max": float(gaps.max()) if len(gaps) else None,
                "pitch_gap_m_p99": float(np.percentile(gaps, 99))
                if len(gaps)
                else None,
                "pitch_gap_m_median": float(np.median(gaps)) if len(gaps) else None,
                "largest_gap_frame": int(np.flatnonzero(both)[int(np.argmax(gaps))])
                if len(gaps)
                else None,
            }
        record["clips"][clip] = row
    out = HERE / "results" / f"live_check_{method_name}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("run", "compare"))
    p.add_argument("--method", required=True)
    p.add_argument("--device", choices=DEVICES)
    args = p.parse_args()
    from hbench.method import get

    get("B0")  # registers the methods
    if args.mode == "run":
        run(args.method, args.device)
    else:
        compare(args.method)


if __name__ == "__main__":
    main()
