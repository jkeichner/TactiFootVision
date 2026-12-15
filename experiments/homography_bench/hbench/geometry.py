"""Frame <-> pitch mapping with the horizon, and the failed-matrix test."""

import numpy as np
from tactifoot_vision.pitch.projection import project_points

# A matrix is singular when its smallest singular value is below this share of
# its largest, after rescaling pixels by 1000 and metres by 100 so that the
# units do not decide. B0's degenerate fits (every keypoint on one line, e.g.
# the halfway line, which maps the whole frame onto x = 52.5 m) sit below
# 1e-8; its good fits around 1e-1.
RCOND_MIN = 1e-6
_PIXELS, _METRES = np.diag([1000.0, 1000.0, 1.0]), np.diag([0.01, 0.01, 1.0])


def usable(matrix: np.ndarray | None) -> bool:
    """A matrix at all: present, finite and not singular (see ``RCOND_MIN``)."""
    if matrix is None:
        return False
    m = np.asarray(matrix, float)
    if m.shape != (3, 3) or not np.isfinite(m).all():
        return False
    s = np.linalg.svd(_METRES @ m @ _PIXELS, compute_uv=False)
    return s[0] > 0 and s[-1] / s[0] > RCOND_MIN


def front_pixel(size: tuple[int, int]) -> tuple[float, float]:
    """A pixel taken to show the pitch: the bottom centre of the frame."""
    width, height = size
    return (width / 2, height - 1)


def to_pitch(matrix: np.ndarray, pixels: np.ndarray, size: tuple[int, int]):
    """``(xy, ok)``: pixels through a frame -> pitch matrix; ``ok`` false beyond its horizon."""
    xy, ok = project_points(pixels, matrix, front_pixel(size))
    return xy, ok & np.isfinite(xy).all(axis=1)


def to_image(matrix: np.ndarray, points: np.ndarray, size: tuple[int, int]):
    """``(xy, ok)``: pitch points into the frame of a frame -> pitch matrix; ``ok`` false behind the camera."""
    inverse = np.linalg.inv(np.asarray(matrix, float))
    front, front_ok = to_pitch(matrix, np.array([front_pixel(size)]), size)
    if not front_ok[0]:
        return np.full((len(points), 2), np.nan), np.zeros(len(points), bool)
    xy, ok = project_points(points, inverse, tuple(front[0]))
    return xy, ok & np.isfinite(xy).all(axis=1)


def in_frame(xy: np.ndarray, ok: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    return (
        ok
        & (xy[:, 0] >= 0)
        & (xy[:, 0] < width)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < height)
    )


def pitch_grid(
    nx: int, ny: int, length: float = 105.0, width: float = 68.0
) -> np.ndarray:
    xs, ys = np.meshgrid(np.linspace(0, length, nx), np.linspace(0, width, ny))
    return np.column_stack([xs.ravel(), ys.ravel()])


def step_grid(step: float, x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
    xs = np.arange(x0, x1 + 1e-9, step)
    ys = np.arange(y0, y1 + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])
