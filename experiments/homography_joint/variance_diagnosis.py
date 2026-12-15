"""Why G's weights jitter under the causal filter on three test clips: ``variance_diagnosis.py``.

Part 1 reads the existing held-out records only: the run files of
``P-final`` and ``P-final-gweights`` on GSR test, written by the single
held-out run. Nothing on ``test`` or ``calib-test`` is run again. For every
clip it counts:

- the frames whose causal matrix is more than 2 m from the RTS track over a
  grid of the lower frame;
- causal jumps of more than 2 m from one frame to the next, and those that
  come back within 3 frames (an alternation between two solutions);
- the error against GSR's truth on those frames, on both tracks.

It does the same for GSR valid as the comparison.

Part 2 is development only. On GSR valid it runs the package's estimator on
G's cached line points (CPU, the same points the scoring runs read) and
records, per frame, the filter's decision: a measurement used, a measurement
rejected and passed through as the frame's own fit, a reset, a prediction
without a fit. It does this for the clips where Part 1 finds the effect on
valid.

Writes ``results/variance_diagnosis.json``.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

GRID = np.array([[x, y, 1.0] for x in (200, 960, 1720) for y in (600, 800, 1000)])
ROWS = ("P-final", "P-final-gweights")


def _proj(m: np.ndarray) -> np.ndarray:
    out = np.full((len(m), len(GRID), 2), np.nan)
    ok = np.isfinite(m).all((1, 2))
    p = np.einsum("nij,kj->nki", m[ok], GRID)
    out[ok] = p[..., :2] / p[..., 2:]
    return out


def _records(split: str) -> dict:
    from hbench import data, metrics, runner

    out = {}
    for clip in data.gsr_clips(split):
        truth = metrics.clip_truth(data.read_gsr(split, clip))
        for row in ROWS:
            t = runner.load_tracks(row, split, clip)
            err = {}
            for track in ("causal", "final"):
                _, d = metrics.score_clip(truth, t[track], None, None)
                e = np.full(truth.clip.n, np.nan)
                e[d["frames"]] = np.where(d["failed"], np.inf, d["e_f"])
                err[track] = e
            c, f = _proj(t["causal"]), _proj(t["final"])
            with np.errstate(invalid="ignore"):
                off = np.nanmax(np.linalg.norm(c - f, axis=-1), axis=1) > 2.0
                jump = (
                    np.nanmax(np.linalg.norm(np.diff(c, axis=0), axis=-1), axis=1) > 2.0
                )
            big = np.flatnonzero(jump)
            back = sum(
                any(np.nanmax(np.linalg.norm(c[k + 1] - c[i], axis=-1)) < 1.0 for k in range(i + 1, min(i + 4, len(c) - 1)))
                for i in big
            )  # fmt: skip
            sel = off & np.isfinite(err["causal"])
            out.setdefault(clip, {})[row] = {
                "frames": int(truth.clip.n),
                "fresh_share": float(np.mean(t["fresh"])),
                "causal_off_rts_frames": int(off.sum()),
                "causal_jumps_over_2m": int(len(big)),
                "jumps_back_within_3": int(back),
                "causal_error_on_off_frames_median_m": float(np.nanmedian(err["causal"][sel])) if sel.any() else None,
                "final_error_on_off_frames_median_m": float(np.nanmedian(err["final"][sel])) if sel.any() else None,
                "causal_frames_over_5m": int(np.sum(err["causal"] > 5)),
                "final_frames_over_5m": int(np.sum(err["final"] > 5)),
            }  # fmt: skip
    return out


def _decisions(clip: str) -> dict:
    """The package estimator on G's cached valid points, with each filter decision logged."""
    import tactifoot_vision as tv

    from hbench import data
    from hbench.method import ClipInfo, Inputs
    from hbench.methods.joint import G_R18S2W640, _cached_points

    points_of = _cached_points(
        G_R18S2W640.net_tag,
        ClipInfo(
            "valid", clip, 750, data.WIDTH, data.HEIGHT, data.FPS, Inputs(nets=object())
        ),
    )
    estimator = tv.pitch.HomographyEstimator()
    log = []
    for i in range(750):
        p = points_of(i)
        points = tv.pitch.LinePoints(p.cls, p.xy, p.prob)
        kalman = estimator._filter
        before = (kalman.rejects, kalman.x is None) if kalman is not None else (0, True)
        estimator.update(points, (data.WIDTH, data.HEIGHT))
        k = estimator._filter
        fresh = estimator.fit.fresh
        if not fresh:
            kind = "no fit"
        elif before[1]:
            kind = "segment start"
        elif k.rejects > before[0]:
            kind = "rejected, own fit emitted"
        elif before[0] >= k.config.reset_after - 1 and k.rejects == 0:
            kind = "reset"
        else:
            kind = "measurement used"
        log.append(kind)
    kinds, counts = np.unique(log, return_counts=True)
    rejected = [i for i, k in enumerate(log) if k == "rejected, own fit emitted"]
    return {
        "counts": {str(k): int(c) for k, c in zip(kinds, counts, strict=True)},
        "rejected_frames": rejected[:60],
    }


def main() -> None:
    record = {"heldout_records": {}, "valid_records": {}, "valid_decisions": {}}
    for split, key in (("test", "heldout_records"), ("valid", "valid_records")):
        per = _records(split)
        record[key] = {
            "clips_with_effect": {row: sorted((c for c in per if per[c][row]["causal_off_rts_frames"]), key=lambda c: -per[c][row]["causal_off_rts_frames"])
                                  for row in ROWS},
            "total_off_frames": {row: sum(per[c][row]["causal_off_rts_frames"] for c in per) for row in ROWS},
            "per_clip": per,
        }  # fmt: skip
    for clip in ("SNGS-087", "SNGS-028"):
        record["valid_decisions"][clip] = _decisions(clip)
    out = HERE / "results" / "variance_diagnosis.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    for key in ("heldout_records", "valid_records"):
        print(key, record[key]["total_off_frames"])
        for row in ROWS:
            top = record[key]["clips_with_effect"][row][:4]
            print("  ", row, [(c, record[key]["per_clip"][c][row]) for c in top[:3]])
    print(json.dumps(record["valid_decisions"], indent=1))


if __name__ == "__main__":
    main()
