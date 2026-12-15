"""How often the solver's expensive paths run, and how long each call takes: ``template_calls.py METHOD [--workers 4]``.

Runs ``METHOD`` exactly as a scoring run does (the adapter, its state, the
cached line points) on every GSR valid clip, the 20 C5 cut pairs and every
SN-Calib valid image, and counts per frame whether the template start
(``template_starts``) ran,
with the wall time of each call and of the whole ``solve``. Writes
``results/template_calls_<METHOD>.json``: per GSR clip (and cut pair) the
frames where each path ran, and the distribution (p50, p95, p99, max) of
``solve``'s time per frame on GSR valid and per image on SN-Calib valid.

The times are single-threaded (OMP/MKL/OpenBLAS at 1) and only as good as
the machine is quiet; the counts do not depend on it.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]


def _instrument():
    from hbench.methods import joint
    from hjoint import solver as S

    log = {"template": [], "solve": []}
    t_orig, solve_orig = S.template_starts, joint.solve

    def timed(fn, key):
        def wrapped(*a, **k):
            t0 = time.perf_counter()
            out = fn(*a, **k)
            log[key].append(time.perf_counter() - t0)
            return out

        return wrapped

    S.template_starts = timed(t_orig, "template")
    joint.solve = timed(solve_orig, "solve")
    return log


def _clip(args) -> dict:
    method_name, split, unit = args
    import cv2

    cv2.setNumThreads(1)
    from hbench import cache, data, frozen, runner
    from hbench.method import ClipInfo, Inputs, get

    log = _instrument()
    method = get(method_name)
    if split == "calib-valid":
        cached = cache.load(split, "images")
        names = data.calib_names(split)
        per = []
        for i, name in enumerate(names):
            before = {k: len(v) for k, v in log.items()}
            info = ClipInfo(
                split, name, 1, 960, 540, data.FPS, Inputs(cached).with_offset(i)
            )
            runner.run_frames(
                method, info, lambda j: None, lambda j, k=i: cached.people(k)
            )
            per.append({k: len(log[k]) - before[k] for k in log})
        return {"unit": "images", "per_image": per, "solve_s": log["solve"], "template_s": log["template"]}  # fmt: skip
    if "+" in unit:
        first, second = unit.split("+")
        cached = runner.concat(
            runner.tail(cache.load(split, first), frozen.CUT_TAIL),
            cache.load(split, second),
        )
    else:
        cached = cache.load(split, unit)
    frames_with = {"template": []}
    info = ClipInfo(
        split, unit, len(cached), data.WIDTH, data.HEIGHT, data.FPS, Inputs(cached)
    )
    method.start(info)
    for i in range(len(cached)):
        before = {k: len(log[k]) for k in frames_with}
        method.step(None, cached.people(i), i)
        for k in frames_with:
            if len(log[k]) > before[k]:
                frames_with[k].append(i)
    return {"unit": unit, "frames": len(cached), "frames_with": frames_with, "solve_s": log["solve"],
            "template_s": log["template"]}  # fmt: skip


def _stats(seconds: list[float]) -> dict:
    ms = np.asarray(seconds) * 1000
    if not len(ms):
        return {"calls": 0}
    return {"calls": len(ms), "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
            "p99_ms": float(np.percentile(ms, 99)), "max_ms": float(ms.max()), "mean_ms": float(ms.mean())}  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    from hbench import data, frozen

    units = [("valid", c) for c in data.gsr_clips("valid")]
    units += [("valid", "+".join(pair)) for pair in frozen.load()["cut_pairs"]]
    with ProcessPoolExecutor(args.workers) as pool:
        gsr = list(pool.map(_clip, [(args.method, s, u) for s, u in units]))
        calib = pool.submit(_clip, (args.method, "calib-valid", "images")).result()
    clips = [r for r in gsr if "+" not in r["unit"]]
    cuts = [r for r in gsr if "+" in r["unit"]]
    record = {
        "method": args.method,
        "gsr_valid": {
            "frames": sum(r["frames"] for r in clips),
            "frames_with_template": sum(len(r["frames_with"]["template"]) for r in clips),
            "clips_with_template_after_frame_0": [r["unit"] for r in clips if any(f > 0 for f in r["frames_with"]["template"])],
            "solve": _stats([s for r in clips for s in r["solve_s"]]),
            "template": _stats([s for r in clips for s in r["template_s"]]),
        },
        "cut_pairs": {
            "template_at_or_after_cut": {r["unit"]: [f for f in r["frames_with"]["template"] if f >= 100] for r in cuts},
        },
        "calib_valid": {
            "images": len(calib["per_image"]),
            "images_with_template": sum(x["template"] > 0 for x in calib["per_image"]),
            "solve": _stats(calib["solve_s"]),
            "template": _stats(calib["template_s"]),
        },
        "per_clip": {r["unit"]: r["frames_with"] for r in gsr},
        "note": "times single-threaded and indicative only (machine shared); counts exact",
        "load_1min": os.getloadavg()[0],
    }  # fmt: skip
    out = HERE / "results" / f"template_calls_{args.method}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(
        json.dumps(
            {k: v for k, v in record.items() if k not in ("per_clip", "cut_pairs")},
            indent=1,
        )
    )
    print(json.dumps(record["cut_pairs"])[:600])


if __name__ == "__main__":
    main()
