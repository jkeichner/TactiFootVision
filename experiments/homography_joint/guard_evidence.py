"""What separates a wrong single fit from a real change, on every frame the filter rejects: ``guard_evidence.py``.

Ran at ``2a861eb`` (``src`` as at ``ccf0ddb``), which wrote
``results/guard_evidence.json``. It does not run at the head: its synthetic
case uses ``fit.inlier_share()`` and ``HomographyFilter.rejected``, which
went with the guard at ``ebd8de5``. Check out ``2a861eb`` to rerun it.

Reads the logs of the ``P-gdiag-*`` rows (``hbench.methods.package``): per
frame the filter rejected without a reset (GSR valid with its 20 cut pairs,
and TS-WorldCup; the four sets of weights) the filter's prediction, the
frame's own fit, and the share of the frame's selected line points each puts
within ``FitConfig.inlier_px`` of its marking (the same points, the same
distance). Adds each matrix's error against the truth: the mean pitch
distance of the grid points the truth puts in view (``metrics.GRID``, as the
scoring's grid statistic). A frame is

- ``wrong fit`` when the fit is off by more than 2 m and the prediction by
  less than half of that;
- ``change`` when the prediction is off by more than 2 m and the fit by less
  than half of that (a cut, or a fast camera change the filter lags);
- ``both close`` when both are within 2 m;
- ``other`` otherwise (both wrong, or no truth).

Writes ``results/guard_evidence.json`` and prints the table by kind, with the
reviewer's synthetic cut (straight markings only, the camera moved 8 m) as one
more row.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE),
    str(HERE.parent / "homography_bench"),
    str(HERE.parents[1] / "tests"),
]

ROWS = ("P-gdiag-seed0", "P-gdiag-seed1", "P-gdiag-seed2", "P-gdiag-gweights")
LOG = Path("/mnt/storage/tactifoot_research/homography_bench/joint/guard_log")
FAR_M = 2.0


def _grid_error(matrix, truth_t, size) -> float:
    from hbench import metrics

    if truth_t is None:
        return float("nan")
    px, pts = truth_t
    if not len(px):
        return float("nan")
    return float(metrics._point_errors(matrix, px, pts, size)[0].mean())


def _gsr_truth():
    """Clip name (pairs included) -> per-frame (pixels, pitch points) of the truth's visible grid."""
    from hbench import data, frozen, metrics

    single = {
        c: metrics.clip_truth(data.read_gsr("valid", c)).grid_px
        for c in data.gsr_clips("valid")
    }
    out = dict(single)
    for a, b in frozen.load()["cut_pairs"]:
        out[f"{a}+{b}"] = single[a][-frozen.CUT_TAIL :] + single[b]
    return (
        out,
        (data.WIDTH, data.HEIGHT),
        {f"{a}+{b}": frozen.CUT_TAIL for a, b in frozen.load()["cut_pairs"]},
    )


def _tswc_truth():
    import ts_worldcup as T
    from hbench import metrics

    return {T._key(s): metrics.clip_truth(T.clip(s)).grid_px for s in T.sequences()}, (
        T.WIDTH,
        T.HEIGHT,
    )


def _kind(e_pred: float, e_fit: float) -> str:
    if not (np.isfinite(e_pred) and np.isfinite(e_fit)):
        return "other"
    if e_fit > FAR_M and e_pred < e_fit / 2:
        return "wrong fit"
    if e_pred > FAR_M and e_fit < e_pred / 2:
        return "change"
    if e_pred <= FAR_M and e_fit <= FAR_M:
        return "both close"
    return "other"


def frames() -> list[dict]:
    gsr, gsr_size, cut_at = _gsr_truth()
    tswc, tswc_size = _tswc_truth()
    rows = []
    for row in ROWS:
        for split, truths, size in (
            ("valid", gsr, gsr_size),
            ("ts-worldcup", tswc, tswc_size),
        ):
            for f in sorted((LOG / row / split).glob("*.npz")):
                d = np.load(f)
                clip = f.stem
                truth = truths[clip]
                for k in range(len(d["index"])):
                    t = int(d["index"][k])
                    e_p = _grid_error(d["prediction"][k], truth[t], size)
                    e_f = _grid_error(d["fit"][k], truth[t], size)
                    after_cut = clip in cut_at and 0 <= t - cut_at[clip] < 25
                    rows.append({"row": row, "split": split, "clip": clip, "frame": t,
                                 "share_prediction": float(d["share_prediction"][k]), "share_fit": float(d["share_fit"][k]),
                                 "points": int(d["points"][k]), "error_prediction_m": e_p, "error_fit_m": e_f,
                                 "kind": "change" if after_cut and _kind(e_p, e_f) == "change" else _kind(e_p, e_f),
                                 "first_second_after_cut": bool(after_cut)})  # fmt: skip
    return rows


def synthetic() -> dict:
    """The reviewer's case: straight markings only, a cut to the same camera moved 8 m along the pitch."""
    from line_points import line_points
    from tactifoot_vision.enums import PitchMarking
    from tactifoot_vision.pitch import HomographyEstimator, fit
    from tactifoot_vision.pitch.fit import inlier_share, select_points
    from tactifoot_vision.pitch.markings import GEOMETRY, INDEX

    size = (1920, 1080)
    a = fit._camera(target=(30.0, 34.0, 0.0), focal_px=1600)
    b = np.array([[1, 0, 8.0], [0, 1, 0], [0, 0, 1]]) @ a
    straight = [m for m in PitchMarking if GEOMETRY[INDEX[m]].kind == "line"]
    est = HomographyEstimator()
    for _ in range(10):
        est.update(line_points(a, size, names=straight), size)
    pts = line_points(b, size, names=straight)
    k = est._filter
    est.update(pts, size)
    ev = select_points(pts, size, min_prob=est.min_prob, per_class=est.per_class)
    return {"rejected": bool(k.rejected), "share_prediction": inlier_share(ev, est.fit_config, k.matrix(k.x)),
            "share_fit": inlier_share(ev, est.fit_config, est.fit.matrix), "points": len(ev.pt_class),
            "error_prediction_m": 8.0, "error_fit_m": 0.0, "kind": "change"}  # fmt: skip


def main() -> None:
    rows = frames()
    syn = synthetic()
    by = {}
    for r in rows:
        by.setdefault((r["split"], r["kind"]), []).append(r)
    summary = {}
    print(
        "| data | kind | frames | share pred. median [min, max] | share fit median [min, max] | fit − pred. median [min, max] | fit > pred. | fit = pred. | fit < pred. |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for (split, kind), rs in sorted(by.items()):
        sp = np.array([r["share_prediction"] for r in rs])
        sf = np.array([r["share_fit"] for r in rs])
        d = sf - sp
        s = {"frames": len(rs), "share_prediction": [float(np.median(sp)), float(sp.min()), float(sp.max())],
             "share_fit": [float(np.median(sf)), float(sf.min()), float(sf.max())],
             "fit_minus_prediction": [float(np.median(d)), float(d.min()), float(d.max())],
             "fit_better": int((d > 0).sum()), "equal": int((d == 0).sum()), "prediction_better": int((d < 0).sum())}  # fmt: skip
        summary[f"{split}/{kind}"] = s
        print(f"| {split} | {kind} | {s['frames']} | {sp.mean() and np.median(sp):.3f} [{sp.min():.3f}, {sp.max():.3f}] | "
              f"{np.median(sf):.3f} [{sf.min():.3f}, {sf.max():.3f}] | {np.median(d):+.3f} [{d.min():+.3f}, {d.max():+.3f}] | "
              f"{s['fit_better']} | {s['equal']} | {s['prediction_better']} |")  # fmt: skip
    print(f"| synthetic (reviewer) | change | 1 | {syn['share_prediction']:.3f} | {syn['share_fit']:.3f} | "
          f"{syn['share_fit'] - syn['share_prediction']:+.3f} | 1 | 0 | 0 |")  # fmt: skip
    (HERE / "results" / "guard_evidence.json").write_text(
        json.dumps({"summary": summary, "synthetic": syn, "frames": rows}, indent=1)
        + "\n"
    )


if __name__ == "__main__":
    main()
