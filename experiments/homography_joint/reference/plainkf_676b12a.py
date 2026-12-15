"""``F-kf``: a plain constant-velocity Kalman filter on per-frame matrices (the control for ``ptz-J``).

No camera model, no position fit, no evidence of its own. The state is the
pitch position (metres) of four fixed image points (the corners of a box over
the lower part of the frame), which fixes the frame -> pitch homography and is
well conditioned where the pitch is in view; plus their rates per frame. Each
fresh per-frame matrix (from C's solver) is a measurement of the eight
coordinates. A measurement whose Mahalanobis distance from the prediction is
above ``gate_chi2`` is not used (the frame gets the measurement itself, as
``ptz-J`` gives a rejected frame C's own fit); ``reset_after`` such rejects in a row, or a
gap of more than ``max_gap`` frames without a fresh matrix, reset the filter
(a new segment: a cut, or a view the filter lost). ``causal``: the filtered
state. ``final``: RTS per segment.
"""

from dataclasses import dataclass

import numpy as np

# image points (fractions of the frame) whose pitch positions are the state
POINTS = np.array([[0.1, 0.5], [0.9, 0.5], [0.9, 0.95], [0.1, 0.95]])
N = 8


@dataclass(frozen=True)
class KFConfig:
    """Tunables of :class:`PlainKF`: ``accel_m`` (white-noise acceleration, metres per frame²),
    ``meas_m`` (measurement noise per coordinate, metres), the gate and the resets."""

    accel_m: float = 0.05
    meas_m: float = 0.3
    gate_chi2: float = 60.0
    reset_after: int = 3
    max_gap: int = 12


def _four_point(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    rows = []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    h = np.linalg.solve(np.array(rows), dst.reshape(-1))
    return np.append(h, 1.0).reshape(3, 3)


class PlainKF:
    """The filter over one clip: ``step(matrix or None) -> matrix or None``, then ``smoothed()``."""

    def __init__(self, frame_size, config: KFConfig | None = None) -> None:
        self.config = config or KFConfig()
        self.pixels = POINTS * np.asarray(frame_size, float)
        c = self.config
        self.F = np.block([[np.eye(N), np.eye(N)], [np.zeros((N, N)), np.eye(N)]])
        q = np.zeros((2 * N, 2 * N))
        v = c.accel_m**2
        for k in range(N):
            q[k, k], q[k, k + N], q[k + N, k], q[k + N, k + N] = v / 4, v / 2, v / 2, v
        self.Q = q
        self.R = np.eye(N) * c.meas_m**2
        self.H = np.hstack([np.eye(N), np.zeros((N, N))])
        self.x = self.p = None
        self.rejects = self.gap = 0
        self.records: list = []  # (x_pred, p_pred, x_post, p_post, restart) or None
        self._restart = True

    def measure(self, matrix) -> np.ndarray | None:
        """The eight coordinates of the four image points under a frame -> pitch matrix (None if beyond its horizon)."""
        if matrix is None or not np.isfinite(matrix).all():
            return None
        xyw = np.column_stack([self.pixels, np.ones(4)]) @ np.asarray(matrix).T
        bottom = np.asarray(matrix) @ np.array(
            [self.pixels[2:, 0].mean(), self.pixels[2, 1], 1.0]
        )
        if (xyw[:, 2] * bottom[2] <= 0).any():
            return None
        return (xyw[:, :2] / xyw[:, 2:]).reshape(-1)

    def matrix(self, state) -> np.ndarray:
        out = _four_point(self.pixels, np.asarray(state[:N]).reshape(4, 2))
        return out / np.linalg.norm(out)

    def _reset(self, z) -> None:
        self.x = np.concatenate([z, np.zeros(N)])
        self.p = np.diag(
            [self.config.meas_m**2] * N + [(4 * self.config.meas_m) ** 2] * N
        )
        self.rejects = self.gap = 0
        self._restart = True
        self.records.append(
            (self.x.copy(), self.p.copy(), self.x.copy(), self.p.copy(), True)
        )
        self._restart = False

    def step(self, matrix) -> np.ndarray | None:
        c = self.config
        z = self.measure(matrix)
        if self.x is None:
            if z is None:
                self.records.append(None)
                return None
            self._reset(z)
            return self.matrix(self.x)
        x_pred = self.F @ self.x
        p_pred = self.F @ self.p @ self.F.T + self.Q
        if z is None:
            self.gap += 1
            if self.gap > c.max_gap:
                self.x = None
                self.records.append(None)
                return None
            self.x, self.p = x_pred, p_pred
            self.records.append((x_pred, p_pred, self.x.copy(), self.p.copy(), False))
            return self.matrix(self.x)
        s = self.H @ p_pred @ self.H.T + self.R
        innovation = z - self.H @ x_pred
        d2 = float(innovation @ np.linalg.solve(s, innovation))
        if d2 > c.gate_chi2:
            self.rejects += 1
            if self.rejects >= c.reset_after:  # another view: start again from it
                # the earlier rejected frames belong to the new view too: out of the
                # old segment's RTS (they keep their measurements, as ptz-J backdates its cut)
                for i in range(1, self.rejects):
                    self.records[-i] = None
                self._reset(z)
                return self.matrix(self.x)
            self.x, self.p = x_pred, p_pred
            self.records.append((x_pred, p_pred, self.x.copy(), self.p.copy(), False))
            # until a reset confirms another view, the frame gets its own measurement
            # (as ptz-J emits C's fit on a rejected frame), not the old view's prediction
            return np.asarray(matrix, float) / np.linalg.norm(matrix)
        gain = p_pred @ self.H.T @ np.linalg.inv(s)
        self.x = x_pred + gain @ innovation
        self.p = (np.eye(2 * N) - gain @ self.H) @ p_pred
        self.p = (self.p + self.p.T) / 2
        self.rejects = self.gap = 0
        self.records.append((x_pred, p_pred, self.x.copy(), self.p.copy(), False))
        return self.matrix(self.x)

    def smoothed(self) -> list[np.ndarray | None]:
        """RTS per segment (never across a reset or a gap that ended the track)."""
        out: list[np.ndarray | None] = [None] * len(self.records)
        later = None
        for k in range(len(self.records) - 1, -1, -1):
            rec = self.records[k]
            if rec is None:
                later = None
                continue
            nxt = self.records[k + 1] if k + 1 < len(self.records) else None
            _, _, x_post, p_post, _ = rec
            if later is None or nxt is None or nxt[4]:
                xs, ps = x_post, p_post
            else:
                gain = p_post @ self.F.T @ np.linalg.inv(nxt[1])
                xs = x_post + gain @ (later[0] - nxt[0])
                ps = p_post + gain @ (later[1] - nxt[1]) @ gain.T
            later = (xs, ps)
            out[k] = self.matrix(xs)
        return out
