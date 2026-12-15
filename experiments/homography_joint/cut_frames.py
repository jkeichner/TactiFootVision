"""What G's fit does in the first second after a cut: ``cut_frames.py METHOD [--workers 4]``.

Runs ``METHOD`` (an adapter of ``hbench.methods.joint``) on the 20 frozen C5
cut pairs from the cached line points, as a scoring run does, and records
for the 25 frames after the cut (the second clip's frames 0-24): whether the
frame's matrix is fresh, the winning start, the reason a fit was refused,
whether the templates ran, the inlier share, the frame's error against GSR's
camera (``metrics.score_clip``: ``feet`` frames, failed = no matrix or above
10 m), and the same fit redone without the previous matrix (templates on),
for comparison. Writes ``results/cut_frames_METHOD.json`` and prints a
summary: how the frames after the cut were solved and their AUC5 term.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]
AFTER = 25


def _pair(args) -> dict:
    method_name, pair = args
    import cv2

    cv2.setNumThreads(1)
    from hbench import cache, data, frozen, metrics, runner
    from hbench.method import ClipInfo, Inputs, get
    from hbench.methods import joint
    from hjoint.solver import solve

    first, second = pair
    cached = runner.concat(
        runner.tail(cache.load("valid", first), frozen.CUT_TAIL),
        cache.load("valid", second),
    )
    info = ClipInfo(
        "valid",
        f"{first}+{second}",
        len(cached),
        data.WIDTH,
        data.HEIGHT,
        data.FPS,
        Inputs(cached),
    )
    method = get(method_name)
    fits = []
    original = joint.solve

    def spy(ev, config, previous=None, *, templates=True):
        fit = original(ev, config, previous, templates=templates)
        fresh = (
            solve(ev, config, None, templates=True) if previous is not None else None
        )
        fits.append((fit, previous is not None, fresh))
        return fit

    joint.solve = spy
    method.start(info)
    matrices = []
    for i in range(len(cached)):
        matrices.append(method.step(None, cached.people(i), i).matrix)
    joint.solve = original
    truth = metrics.clip_truth(data.read_gsr("valid", second))
    n = truth.clip.n
    after = runner.as_array(matrices)[frozen.CUT_TAIL : frozen.CUT_TAIL + n]
    _, detail = metrics.score_clip(truth, after, None, None)
    e = np.full(n, np.nan)
    failed = np.zeros(n, bool)
    e[detail["frames"]] = detail["e_f"]
    failed[detail["frames"]] = detail["failed"]
    rows = []
    for t in range(AFTER):
        fit, had_previous, without = fits[frozen.CUT_TAIL + t]
        rows.append({
            "t": t, "truth_frame": bool(t in set(detail["frames"].tolist())),
            "fresh": fit.matrix is not None, "start": fit.start, "reason": fit.reason,
            "templates": fit.tried_templates, "inliers": round(float(fit.inlier_share), 3),
            "had_previous": had_previous, "error_m": None if np.isnan(e[t]) else round(float(e[t]), 3),
            "failed": bool(failed[t]),
            "without_previous": None if without is None else {
                "fresh": without.matrix is not None, "start": without.start, "reason": without.reason,
                "inliers": round(float(without.inlier_share), 3), "cost": float(without.cost)},
            "cost": float(fit.cost),
        })  # fmt: skip
    return {"pair": f"{first}+{second}", "frames": rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    from hbench import frozen

    pairs = [tuple(x) for x in frozen.load()["cut_pairs"]]
    with ProcessPoolExecutor(args.workers) as pool:
        out = list(pool.map(_pair, [(args.method, x) for x in pairs]))
    frames = [f for r in out for f in r["frames"] if f["truth_frame"]]
    term = lambda f: 0.0 if f["failed"] else max(0.0, 1 - f["error_m"] / 5)  # noqa: E731
    kinds: dict = {}
    for f in frames:
        kind = ("fresh " + f["start"]) if f["fresh"] else ("held/none: " + f["reason"])
        kinds.setdefault(kind, []).append(term(f))
    summary = {
        "method": args.method,
        "truth_frames": len(frames),
        "auc5": float(np.mean([term(f) for f in frames])),
        "by_kind": {k: {"frames": len(v), "auc5": float(np.mean(v))} for k, v in sorted(kinds.items())},
    }  # fmt: skip
    (HERE / "results" / f"cut_frames_{args.method}.json").write_text(
        json.dumps({"summary": summary, "pairs": out}, indent=1) + "\n"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
