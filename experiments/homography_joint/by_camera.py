"""SN-Calib valid line accuracy@5 by camera position: ``by_camera.py [--out NAME] METHOD ...``.

The camera position of an image comes from the oracle fit to its human
line labels (``J-oracle-lines``'s matrix): "main" when up the frame at its
bottom centre points to the far touchline (pitch direction y < -0.4, as
pitch-keypoints 01's view rule), "opposite" (y > 0.4), "along" the pitch in
between, "unsolved" when the labels give no matrix. Prints a markdown
table, one row per camera position and view (annotated line classes), and
with ``--out NAME`` also writes it to ``results/by_camera_NAME.md`` (and the
numbers to ``.json``).
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "homography_bench"))

from hbench import data, runner  # noqa: E402
from hbench import lines as L  # noqa: E402


def camera(matrix: np.ndarray) -> str:
    if not np.isfinite(matrix).all():
        return "unsolved"
    p = np.array([[480, 539, 1.0], [480, 500, 1.0]]) @ matrix.T
    d = p[1, :2] / p[1, 2] - p[0, :2] / p[0, 2]
    n = np.linalg.norm(d)
    if not np.isfinite(n) or n == 0:
        return "unsolved"
    dy = d[1] / n
    return "main" if dy < -0.4 else "opposite" if dy > 0.4 else "along"


def main() -> None:
    args = sys.argv[1:]
    name = None
    if args[:1] == ["--out"]:
        name, args = args[1], args[2:]
    methods = args
    images = data.read_calib("calib-valid")
    oracle = np.load(runner.run_dir("J-oracle-lines", "calib-valid") / "images.npz")[
        "final"
    ]
    tracks = {
        m: np.load(runner.run_dir(m, "calib-valid") / "images.npz")["final"]
        for m in methods
    }
    acc = defaultdict(lambda: defaultdict(list))
    for i, im in enumerate(images):
        if not L.determined(im.lines):
            continue
        n = sum(c in L.DIRECTION for c in im.lines)
        view = "4" if n == 4 else "5-6" if n <= 6 else "7+"
        key = (camera(oracle[i]), view)
        for m, t in [("oracle", oracle), *tracks.items()]:
            matrix = t[i] if np.isfinite(t[i]).all() else None
            acc[key][m].append(L.score_frame(matrix, im.lines, (960, 540)).accuracy[0])
    cols = ["oracle", *methods]
    lines = [
        "| camera | view | images | " + " | ".join(cols) + " |",
        "|" + "---|" * (3 + len(cols)),
    ]
    table = {}
    for key in sorted(acc):
        row = acc[key]
        table[f"{key[0]}/{key[1]}"] = {
            "images": len(row["oracle"]),
            **{c: float(np.mean(row[c])) for c in cols},
        }
        lines.append(
            f"| {key[0]} | {key[1]} | {len(row['oracle'])} | "
            + " | ".join(f"{np.mean(row[c]):.3f}" for c in cols)
            + " |"
        )
    print("\n".join(lines))
    if name:
        import json

        out = Path(__file__).resolve().parent / "results" / f"by_camera_{name}"
        out.with_suffix(".md").write_text("\n".join(lines) + "\n")
        out.with_suffix(".json").write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
