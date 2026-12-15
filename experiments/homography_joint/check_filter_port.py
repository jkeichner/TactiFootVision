"""The package's temporal filter against the research filter it was ported from: ``check_filter_port.py [--accel 0.05] [--meas 0.3]``.

The reference is ``reference/plainkf_676b12a.py``, a verbatim copy of
``experiments/homography_ptz/plainkf.py`` at ``research/homography-ptz``
676b12a (sha256 in the record). Both filters get the same input: G's raw
per-frame matrices (``G-r18s2w640``'s ``causal`` track, the fresh frames as
measurements, the others as ``None``) of every GSR valid clip and the 20 cut
pairs. The record compares their causal outputs (``step``) and their RTS
passes (``smoothed``) frame by frame, by the largest pitch distance over a
grid of the lower frame. Frames where the two differ are listed with what
the filter's records looked like there.

Writes ``results/filter_port_a{accel}_m{meas}.json``.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

GRID = np.array([[x, y, 1.0] for x in (200, 960, 1720) for y in (600, 800, 1000)])


def _distance(a, b) -> float:
    if a is None or b is None:
        return 0.0 if a is None and b is None else np.inf
    pa, pb = GRID @ np.asarray(a).T, GRID @ np.asarray(b).T
    return float(np.linalg.norm(pa[:, :2] / pa[:, 2:] - pb[:, :2] / pb[:, 2:], axis=1).max())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--accel", type=float, default=0.05)
    p.add_argument("--meas", type=float, default=0.3)
    args = p.parse_args()
    from hbench import data, frozen, runner
    from reference.plainkf_676b12a import KFConfig, PlainKF

    from tactifoot_vision.pitch.temporal import FilterConfig, HomographyFilter

    units = list(data.gsr_clips("valid")) + ["+".join(x) for x in frozen.load()["cut_pairs"]]
    frames = 0
    worst = {"causal": 0.0, "final": 0.0}
    differing = []
    for unit in units:
        tracks = runner.load_tracks("G-r18s2w640", "valid", unit)
        fresh = tracks["fresh"]
        raw = [m if f and np.isfinite(m).all() else None for m, f in zip(tracks["causal"], fresh, strict=True)]
        ref = PlainKF((data.WIDTH, data.HEIGHT), KFConfig(accel_m=args.accel, meas_m=args.meas))
        pkg = HomographyFilter((data.WIDTH, data.HEIGHT), FilterConfig(accel_m=args.accel, meas_m=args.meas))
        causal = [(ref.step(m), pkg.step(m)) for m in raw]
        final = list(zip(ref.smoothed(), pkg.smoothed(), strict=True))
        frames += len(raw)
        for track, pairs in (("causal", causal), ("final", final)):
            for t, (a, b) in enumerate(pairs):
                d = _distance(a, b)
                worst[track] = max(worst[track], d)
                if d > 1e-9:
                    differing.append({"unit": unit, "frame": t, "track": track, "metres": d,
                                      "ref_in_segment": ref.records[t] is not None,
                                      "pkg_in_segment": pkg.records[t] is not None,
                                      "fresh_around": [bool(x) for x in fresh[max(0, t - 2) : t + 4]]})  # fmt: skip
    record = {
        "reference": "experiments/homography_ptz/plainkf.py at 676b12a",
        "reference_sha256": hashlib.sha256((HERE / "reference" / "plainkf_676b12a.py").read_bytes()).hexdigest(),
        "setting": {"accel_m": args.accel, "meas_m": args.meas},
        "input": "G-r18s2w640 causal matrices, fresh frames as measurements (GSR valid + 20 cut pairs)",
        "frames": frames,
        "max_difference_m": worst,
        "differing_frames": len(differing),
        "differences": differing[:200],
    }
    out = HERE / "results" / f"filter_port_a{args.accel:g}_m{args.meas:g}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "differences"}, indent=1))
    for d in differing[:20]:
        print(d)


if __name__ == "__main__":
    main()
