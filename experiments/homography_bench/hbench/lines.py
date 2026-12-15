"""B1 line accuracy and B2 line distance: SoccerNet's camera evaluation (``sn-calibration``) ported to a homography.

The port follows ``src/evaluate_camera.py`` of SoccerNet/sn-calibration
(``get_polylines`` with ``sampling_factor=0.9``, ``distance_to_polyline``,
``evaluate_camera_prediction``) at 960 x 540, with three changes the
protocol asks for: the pitch elements come from ``tv.pitch`` (the class map
below), are projected by the inverse of the frame -> pitch matrix and cut at
its horizon; goal posts and crossbars are left out on both sides; and the
mirrored labels are not tried (left and right are distinct classes).
"""

from dataclasses import dataclass

import numpy as np
from tactifoot_vision.pitch import SoccerPitch

from hbench import geometry

EVAL_SIZE = (960, 540)
THRESHOLDS_PX = (5.0, 10.0, 20.0)
LINE_STEP_M = 0.9  # sn-calibration's sampling_factor for the evaluation
CIRCLE_STEP_M = 0.2  # its default dist_circles

_P = SoccerPitch()
_V = _P.vertices.astype(float)
# SoccerNet line class -> SoccerPitch vertex chain (straight markings).
_CHAINS = {
    "Side line top": (0, 13, 24),
    "Side line bottom": (5, 16, 29),
    "Side line left": (0, 1, 2, 3, 4, 5),
    "Side line right": (24, 25, 26, 27, 28, 29),
    "Middle line": (13, 14, 15, 16),
    "Big rect. left top": (1, 9),
    "Big rect. left main": (9, 10, 11, 12),
    "Big rect. left bottom": (4, 12),
    "Big rect. right top": (25, 17),
    "Big rect. right main": (17, 18, 19, 20),
    "Big rect. right bottom": (28, 20),
    "Small rect. left top": (2, 6),
    "Small rect. left main": (6, 7),
    "Small rect. left bottom": (3, 7),
    "Small rect. right top": (26, 22),
    "Small rect. right main": (22, 23),
    "Small rect. right bottom": (27, 23),
}
# Directions on the pitch: "x" along the length, "y" across, circles both.
DIRECTION = {
    name: ("x" if name.endswith(("top", "bottom")) else "y") for name in _CHAINS
}
DIRECTION |= {"Circle central": "xy", "Circle left": "xy", "Circle right": "xy"}


def _sample_segment(start: np.ndarray, end: np.ndarray, step: float) -> np.ndarray:
    """sn-calibration's line sampling: the start, steps of exactly ``step``, then the end."""
    total = float(np.hypot(*(end - start)))
    count = int(total / step - 1)
    direction = (end - start) / total
    inner = start + np.arange(1, count + 1)[:, None] * step * direction
    return np.vstack([start, inner, end])


def _sample_arc(
    centre, radius, start_angle, stop_angle, step, closed=False
) -> np.ndarray:
    """sn-calibration's circle sampling: every ``step`` metres of arc from ``start_angle``; an arc also gets its end."""
    count = int(radius * (stop_angle - start_angle) / step)
    last = count if closed else count + 1
    angles = start_angle + np.arange(0, last) * step / radius
    points = centre + radius * np.column_stack([np.cos(angles), np.sin(angles)])
    if not closed:
        points = np.vstack(
            [
                points,
                centre + radius * np.array([np.cos(stop_angle), np.sin(stop_angle)]),
            ]
        )
    return points


def class_polylines() -> dict[str, np.ndarray]:
    """SoccerNet line class -> sampled ``SoccerPitch`` element (corner-origin metres).

    The elements are those of ``tv.pitch`` (``SoccerPitch`` vertices and the
    circles of ``pitch_markings``: centre circle and the two penalty arcs);
    they are sampled as sn-calibration's ``sample_field_points(0.9)`` samples
    its own model (a straight line from its two ends every 0.9 m, circles
    every 0.2 m), so the port's projected polylines match the official ones.
    """
    out = {
        name: _sample_segment(_V[chain[0]], _V[chain[-1]], LINE_STEP_M)
        for name, chain in _CHAINS.items()
    }
    radius = _P.circle_radii[0]
    centre = np.array([_P.length / 2, _P.width / 2])
    out["Circle central"] = _sample_arc(
        centre, radius, 0.0, 2 * np.pi, CIRCLE_STEP_M, closed=True
    )
    for name, spot, top, bottom in (
        ("Circle left", _V[8], _V[10], _V[11]),
        ("Circle right", _V[21], _V[18], _V[19]),
    ):
        a_top = np.arctan2(*(top - spot)[::-1]) + 2 * np.pi
        a_bottom = np.arctan2(*(bottom - spot)[::-1]) + 2 * np.pi
        first, last = (a_top, a_bottom) if name == "Circle left" else (a_bottom, a_top)
        if last < first:
            last += 2 * np.pi
        out[name] = _sample_arc(spot, radius, first, last, CIRCLE_STEP_M)
    return out


POLYLINES = class_polylines()


def determined(lines: dict[str, np.ndarray]) -> bool:
    """A ``lines`` truth frame: at least 4 annotated classes, running in both directions."""
    names = [k for k in lines if k in DIRECTION]
    if len(names) < 4:
        return False
    dirs = "".join(DIRECTION[k] for k in names)
    return "x" in dirs and "y" in dirs


def _border_point(ext, prev, width, height):
    """sn-calibration's crossing of the segment's line with a frame border, nearest ``ext``."""
    sides = (
        np.array([1, 0, 0]), np.array([1, 0, -width + 1]),
        np.array([0, 1, 0]), np.array([0, 1, -height + 1]),
    )  # fmt: skip
    line = np.cross(ext, prev)
    best, best_d = None, np.inf
    for side in sides:
        p = np.cross(line, side)
        if p[2] == 0:
            continue
        p = p / p[2]
        if 0 <= p[0] < width and 0 <= p[1] < height:
            d = np.hypot(*(p[:2] - ext[:2]))
            if d < best_d:
                best, best_d = p, d
    return best


def project_polylines(
    matrix: np.ndarray, frame_size: tuple[int, int]
) -> dict[str, np.ndarray]:
    """sn-calibration's ``get_polylines`` for a frame -> pitch ``matrix`` of a ``frame_size`` frame, at 960 x 540."""
    width, height = EVAL_SIZE
    scale = np.diag([(width - 1) / frame_size[0], (height - 1) / frame_size[1], 1.0])
    out = {}
    for name, points in POLYLINES.items():
        xy, ok = geometry.to_image(matrix, points, frame_size)
        xy = xy * np.diag(scale)[:2]
        projected = []
        in_img = False
        prev = np.zeros(3)
        for i in range(len(points)):
            if not ok[i]:
                continue  # behind the camera: skipped, as a point at infinity there
            ext = np.array([xy[i, 0], xy[i, 1], 1.0])
            inside = 0 <= ext[0] < width and 0 <= ext[1] < height
            if inside:
                if not in_img and i > 0:
                    p = _border_point(ext, prev, width, height)
                    if p is not None:
                        projected.append(p[:2])
                projected.append(ext[:2])
                in_img = True
            elif in_img:
                p = _border_point(ext, prev, width, height)
                if p is not None:
                    projected.append(p[:2])
                in_img = False
            prev = ext
        if projected:
            out[name] = np.array(projected)
    return out


def distance_to_polyline(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """sn-calibration's ``distance_to_polyline`` for many points: to the nearest segment, or its nearer end."""
    points = np.asarray(points, float).reshape(-1, 2)
    if len(polyline) == 1:
        return np.hypot(*(points - polyline[0]).T)
    a, b = polyline[:-1], polyline[1:]
    ab = b - a
    denom = (ab**2).sum(1)
    ap = points[:, None, :] - a[None]
    with np.errstate(invalid="ignore", divide="ignore"):
        k = (ap * ab[None]).sum(2) / denom[None]
    perpendicular = np.hypot(*(ap - k[..., None] * ab[None]).transpose(2, 0, 1))
    ends = np.minimum(
        np.hypot(*(points[:, None] - a[None]).transpose(2, 0, 1)),
        np.hypot(*(points[:, None] - b[None]).transpose(2, 0, 1)),
    )
    inside = (k > 0) & (k < 1)
    return np.where(inside, perpendicular, ends).min(1)


@dataclass
class LineScore:
    """One frame's class counts per threshold (``tp``, ``fp``, ``fn``) and the annotated points' distances (B2)."""

    tp: np.ndarray
    fp: np.ndarray
    fn: np.ndarray
    distances: np.ndarray

    @property
    def accuracy(self) -> np.ndarray:
        total = self.tp + self.fp + self.fn
        return np.where(total > 0, self.tp / np.maximum(total, 1), 0.0)


def annotated_px(lines: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Normalised annotations at 960 x 540, as sn-calibration's ``scale_points`` (times width - 1)."""
    width, height = EVAL_SIZE
    return {k: v * [width - 1, height - 1] for k, v in lines.items() if k in DIRECTION}


def score_frame(
    matrix: np.ndarray | None, lines: dict[str, np.ndarray], frame_size: tuple[int, int]
) -> LineScore:
    """B1 counts of one frame (``lines``: normalised annotations); a failed frame scores 0 (every class a miss)."""
    truth = annotated_px(lines)
    k = len(THRESHOLDS_PX)
    if not geometry.usable(matrix):
        return LineScore(
            np.zeros(k), np.zeros(k), np.full(k, float(len(truth))), np.zeros(0)
        )
    projected = project_polylines(matrix, frame_size)
    tp, fp, fn = np.zeros(k), np.zeros(k), np.zeros(k)
    fp += len(set(projected) - set(truth))
    fn += len(set(truth) - set(projected))
    distances = []
    for name in set(projected) & set(truth):
        d = distance_to_polyline(truth[name], projected[name])
        distances.append(d)
        for j, t in enumerate(THRESHOLDS_PX):
            if (d < t).all():
                tp[j] += 1
            else:
                fp[j] += 1
    return LineScore(
        tp, fp, fn, np.concatenate(distances) if distances else np.zeros(0)
    )
