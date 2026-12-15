"""Check the B1 port against SoccerNet's official camera evaluation on 10 SN-Calib valid images.

``check_b1.py --method B0 --official /path/to/sn-calibration``: for 10 images
(seeded choice among the ``lines`` truth images), the method's matrix is
wrapped as an official ``Camera`` (``project_point`` through the inverse
matrix, a point behind the camera returned as zeros, as the official one
does), and the official ``get_polylines`` (sampling 0.9) and
``evaluate_camera_prediction`` score it on the annotations without goal
posts and crossbars, without the mirrored labels. Writes
``results/b1_check.json`` with both accuracies per image and threshold.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from hbench import data, geometry, lines, paths, runner  # noqa: E402

SIZE = (960, 540)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="B0")
    parser.add_argument("--official", required=True, type=Path)
    parser.add_argument("--images", type=int, default=10)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official))
    import src.evaluate_camera as official
    from src.evaluate_extremities import scale_points

    images = data.read_calib("calib-valid")
    with np.load(runner.run_dir(args.method, "calib-valid") / "images.npz") as f:
        matrices = f["final"]
    candidates = [
        i
        for i, im in enumerate(images)
        if lines.determined(im.lines) and geometry.usable(matrices[i])
    ]
    chosen = sorted(
        np.random.default_rng(0).choice(candidates, args.images, replace=False).tolist()
    )
    root = paths.calib_root("calib-valid")

    class HomographyCamera:
        """The official Camera's interface on a frame -> pitch matrix."""

        matrix = None

        def __init__(self, width, height):
            self.scale = np.diag([(width - 1) / SIZE[0], (height - 1) / SIZE[1], 1.0])

        def from_json_parameters(self, _):
            m = HomographyCamera.matrix
            self.inverse = self.scale @ np.linalg.inv(m)
            front = geometry.to_pitch(m, np.array([geometry.front_pixel(SIZE)]), SIZE)[
                0
            ][0]
            self.sign = np.sign((self.inverse @ np.array([*front, 1.0]))[2])

        def project_point(self, point3d, distort=True):
            p = (
                self.inverse
                @ np.array([point3d[0] + 52.5, point3d[1] + 34.0, 1.0])
                * self.sign
            )
            if p[2] <= 1e-9:
                return np.zeros(3)
            return np.array([p[0] / p[2], p[1] / p[2], 1.0])

    official.Camera = HomographyCamera
    rows = []
    for i in chosen:
        im = images[i]
        raw = json.loads((root / f"{im.name}.json").read_text())
        truth = scale_points(
            {k: v for k, v in raw.items() if not data.off_plane(k) and v}, *SIZE
        )
        HomographyCamera.matrix = matrices[i]
        projected = official.get_polylines({}, *SIZE, sampling_factor=0.9)
        projected = {k: v for k, v in projected.items() if not data.off_plane(k)}
        ours = lines.score_frame(matrices[i], im.lines, SIZE)
        row = {"image": im.name}
        for j, t in enumerate(lines.THRESHOLDS_PX):
            confusion, _, _ = official.evaluate_camera_prediction(projected, truth, t)
            row[f"official@{t:g}"] = (
                float(confusion[0, 0] / confusion.sum()) if confusion.sum() else 0.0
            )
            row[f"port@{t:g}"] = float(ours.accuracy[j])
            row[f"official_counts@{t:g}"] = [
                float(confusion[0, 0]),
                float(confusion[0, 1]),
                float(confusion[1, 0]),
            ]
            row[f"port_counts@{t:g}"] = [
                float(ours.tp[j]),
                float(ours.fp[j]),
                float(ours.fn[j]),
            ]
        rows.append(row)
    diffs = [
        abs(r[f"official@{t:g}"] - r[f"port@{t:g}"])
        for r in rows
        for t in lines.THRESHOLDS_PX
    ]
    record = {
        "method": args.method,
        "official": str(args.official),
        "images": rows,
        "max_abs_difference": max(diffs),
        "identical_counts": all(
            r[f"official_counts@{t:g}"] == r[f"port_counts@{t:g}"]
            for r in rows
            for t in lines.THRESHOLDS_PX
        ),
    }
    (paths.TABLES / "b1_check.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "images"}, indent=1))
    for r in rows:
        print(
            r["image"],
            [(r[f"official@{t:g}"], r[f"port@{t:g}"]) for t in lines.THRESHOLDS_PX],
        )


if __name__ == "__main__":
    main()
