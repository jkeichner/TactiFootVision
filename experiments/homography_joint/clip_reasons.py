"""Why the frames of a GSR valid clip get no fresh matrix: ``clip_reasons.py METHOD CLIP``.

Replays the method's solver on the cached line points of ``CLIP`` with the
state the adapter carries (the previous matrix), and counts each frame's
outcome (``ok`` or the solver's reason), the number of line classes and
points it saw, and the frame ranges of the failures.
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

from hbench.method import METHODS, get  # noqa: E402
from hjoint import evidence as E  # noqa: E402
from hjoint import solver as S  # noqa: E402
from hjoint.paths import JOINT  # noqa: E402


def main() -> None:
    method, clip = sys.argv[1], sys.argv[2]
    get("B0")
    c = METHODS[method].config
    with np.load(JOINT / "cache" / c.net_tag / "valid" / f"{clip}.npz") as f:
        d = {k: f[k] for k in f.files}
    reasons, classes, runs, last = Counter(), Counter(), [], None
    for t in range(len(d["offsets"]) - 1):
        lo, hi = d["offsets"][t], d["offsets"][t + 1]
        ev = E.add_points(S.Evidence((1920, 1080)), d["cls"][lo:hi].astype(int), d["xy"][lo:hi], d["prob"][lo:hi],
                          min_prob=c.min_prob, per_class=c.per_class)  # fmt: skip
        fit = S.solve(ev, c.solver, previous=last)
        r = fit.reason or "ok"
        reasons[r] += 1
        if fit.matrix is not None:
            last = fit.matrix
        else:
            classes[len(np.unique(ev.pt_class))] += 1
            if runs and runs[-1][1] == t - 1:
                runs[-1][1] = t
            else:
                runs.append([t, t])
    print(method, clip, dict(reasons))
    print("line classes seen in failed frames:", dict(sorted(classes.items())))
    print("failed frame ranges:", [tuple(r) for r in runs][:20])


if __name__ == "__main__":
    main()
