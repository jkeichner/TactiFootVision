"""The baseline's smoother on a list of matrices: Savitzky-Golay, window 0.36 s, order 2.

This is the package's ``smooth_homographies`` as it was when B0 was frozen
(``src/tactifoot_vision/pipeline/homographies.py`` at 20bffc2), kept here
unchanged because the package's post-process is now the temporal filter's
RTS pass (ADR 0005). It serves B0's ``final`` and every method's ``shared``
track, so those stay comparable across commits.
"""

import numpy as np
from scipy.signal import savgol_filter

WINDOW_S, ORDER = 0.36, 2
_NORM_LIMIT = (
    10.0  # a scaled matrix this many times its stretch's median norm is left out
)
_PITCH = (105.0, 68.0)


def smooth(
    matrices: list[np.ndarray | None], fps: float, size: tuple[int, int]
) -> list[np.ndarray | None]:
    """The centred Savitzky-Golay filter of a clip's frame -> pitch matrices, per stretch of frames with a matrix."""
    window = _window_frames(len(matrices), fps)
    centre = np.array([size[0] / 2, size[1] / 2, 1.0])
    scaled = _without_outliers(
        [_scaled(None if m is None else np.asarray(m, float), centre) for m in matrices]
    )
    smoothed = [None if m is None else np.asarray(m, float) for m in matrices]
    for start, stop in _stretches(scaled):
        stretch = np.stack(scaled[start:stop])
        span = min(
            window, len(stretch) - (1 - len(stretch) % 2)
        )  # odd, at most the stretch
        if span > ORDER + 1:
            stretch = savgol_filter(stretch, span, ORDER, axis=0, mode="interp")
        smoothed[start:stop] = list(stretch)
    return smoothed


def _window_frames(n: int, fps: float) -> int:
    if n < 2:
        return 1
    frames = round(WINDOW_S * fps)
    return frames + 1 - frames % 2


def _scaled(matrix: np.ndarray | None, centre: np.ndarray) -> np.ndarray | None:
    if matrix is None:
        return None
    w = (matrix @ centre)[2]
    if w == 0:
        return None
    scaled = matrix / w
    x, y = (scaled @ centre)[:2]
    length, width = _PITCH
    inside = -length <= x <= 2 * length and -length <= y <= width + length
    return scaled if inside else None


def _without_outliers(scaled: list) -> list:
    scaled = list(scaled)
    for start, stop in _stretches(scaled):
        norms = np.array([np.linalg.norm(m) for m in scaled[start:stop]])
        for i in np.flatnonzero(norms > _NORM_LIMIT * np.median(norms)):
            scaled[start + i] = None
    return scaled


def _stretches(matrices: list) -> list[tuple[int, int]]:
    stretches, start = [], None
    for i, matrix in enumerate([*matrices, None]):
        if matrix is not None and start is None:
            start = i
        elif matrix is None and start is not None:
            stretches.append((start, i))
            start = None
    return stretches
