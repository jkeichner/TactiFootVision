"""Synthetic cameras and the evidence they would show, for the solver's tests and checks."""

import numpy as np

from hjoint import classes as C
from hjoint.solver import Evidence


def camera(
    position=(52.5, 108.0, 22.0),
    target=(52.5, 30.0, 0.0),
    focal_px=1500.0,
    size=(1920, 1080),
    roll_deg=0.0,
) -> np.ndarray:
    """Frame -> pitch homography of a pinhole camera at ``position`` (pitch metres, height up) looking at ``target``.

    The pitch frame (x along, y across towards the main camera) with the
    height up is left-handed, so the right-handed world here has z = -height.
    """
    flip = np.array([1.0, 1.0, -1.0])
    pos = np.asarray(position, float) * flip
    forward = np.asarray(target, float) * flip - pos
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, -1.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    roll = np.deg2rad(roll_deg)
    right, down = (
        np.cos(roll) * right + np.sin(roll) * down,
        -np.sin(roll) * right + np.cos(roll) * down,
    )
    rot = np.vstack([right, down, forward])  # world -> camera
    k = np.array([[focal_px, 0, size[0] / 2], [0, focal_px, size[1] / 2], [0, 0, 1]])
    t = -rot @ pos
    pitch_to_image = k @ np.column_stack([rot[:, 0], rot[:, 1], t])
    m = np.linalg.inv(pitch_to_image)
    return m / np.linalg.norm(m)


def marking_points(name: str, step: float = 0.5) -> np.ndarray:
    m = C.MARKINGS[C.INDEX[name]]
    if m.kind == "line":
        n = max(2, int(np.hypot(*(m.end - m.start)) / step) + 1)
        t = np.linspace(0, 1, n)[:, None]
        return m.start + t * (m.end - m.start)
    angles = np.linspace(0, 2 * np.pi, int(2 * np.pi * m.radius / step), endpoint=False)
    pts = m.centre + m.radius * np.column_stack([np.cos(angles), np.sin(angles)])
    if name == "Circle left":
        pts = pts[pts[:, 0] > 16.5]
    elif name == "Circle right":
        pts = pts[pts[:, 0] < 105 - 16.5]
    return pts


def project(
    matrix: np.ndarray, pitch_xy: np.ndarray, size
) -> tuple[np.ndarray, np.ndarray]:
    """Pitch points into the frame of a frame -> pitch ``matrix``: (pixels, inside the frame and in front)."""
    g = np.linalg.inv(matrix)
    w, h = size
    front = matrix @ np.array([w / 2, h - 1, 1.0])
    front = front / front[2]  # a pitch point the frame shows
    ref = np.sign(g[2] @ front)
    p = np.column_stack([pitch_xy, np.ones(len(pitch_xy))]) @ g.T
    ok = p[:, 2] * ref > 1e-12
    xy = p[:, :2] / np.where(ok, p[:, 2], 1.0)[:, None]
    inside = ok & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    return xy, inside


def evidence(
    matrix: np.ndarray,
    size=(1920, 1080),
    names=None,
    noise_px: float = 0.0,
    per_class: int = 20,
    rng=None,
) -> Evidence:
    """What a frame of ``matrix`` shows: points of its visible markings, with noise."""
    rng = rng or np.random.default_rng(0)
    ev = Evidence(size)
    cls, pts = [], []
    for name in names or C.NAMES:
        xy, ok = project(matrix, marking_points(name), size)
        xy = xy[ok]
        if len(xy) < 2:
            continue
        take = np.linspace(0, len(xy) - 1, min(per_class, len(xy))).astype(int)
        pts.append(xy[take] + rng.normal(0, noise_px, (len(take), 2)))
        cls.append(np.full(len(take), C.INDEX[name]))
    if pts:
        ev.pt_xy = np.vstack(pts)
        ev.pt_class = np.concatenate(cls)
        ev.pt_weight = np.ones(len(ev.pt_class))
    return ev
