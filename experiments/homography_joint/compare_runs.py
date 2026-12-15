"""Two methods' scoring runs, frame by frame: ``compare_runs.py METHOD_A METHOD_B [--name NAME]``.

For every unit of GSR valid (clips and cut pairs) and SN-Calib valid that
both runs hold, and for the ``causal`` and ``final`` tracks: frames where
one has a matrix and the other none, and the largest pitch distance between
the two matrices over a grid of the lower frame (1920 x 1080; SN-Calib
images 960 x 540). Writes ``results/compare_runs_NAME.json`` with each run's
commit.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

GRID = np.array([[x, y, 1.0] for x in (200, 960, 1720) for y in (600, 800, 1000)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--name", default="")
    args = p.parse_args()
    from hbench import runner

    record = {"a": args.a, "b": args.b, "splits": {}}
    for split, scale in (("valid", 1.0), ("calib-valid", 0.5)):
        da, db = runner.run_dir(args.a, split), runner.run_dir(args.b, split)
        grid = GRID * np.array([scale, scale, 1.0])
        out = {"commit_a": json.loads((da / "run.json").read_text())["commit"],
               "commit_b": json.loads((db / "run.json").read_text())["commit"]}  # fmt: skip
        for track in ("causal", "final"):
            frames = mismatched = over_1um = 0
            worst = 0.0
            for f in sorted(da.glob("*.npz")):
                with np.load(f) as x, np.load(db / f.name) as y:
                    a, b = x[track], y[track]
                fa, fb = np.isfinite(a).all((1, 2)), np.isfinite(b).all((1, 2))
                frames += len(a)
                mismatched += int((fa != fb).sum())
                both = fa & fb
                pa = np.einsum("nij,kj->nki", a[both], grid)
                pb = np.einsum("nij,kj->nki", b[both], grid)
                d = np.linalg.norm(pa[..., :2] / pa[..., 2:] - pb[..., :2] / pb[..., 2:], axis=-1).max(-1)
                if len(d):
                    worst = max(worst, float(d.max()))
                    over_1um += int((d > 1e-6).sum())
            out[track] = {"frames": frames, "availability_mismatches": mismatched,
                          "frames_over_1um": over_1um, "max_m": worst}  # fmt: skip
        record["splits"][split] = out
    name = args.name or f"{args.a}_vs_{args.b}"
    (HERE / "results" / f"compare_runs_{name}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
