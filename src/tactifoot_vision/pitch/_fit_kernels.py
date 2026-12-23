"""The arithmetic of the homography fit, compiled by numba. It runs without the GIL.

:mod:`tactifoot_vision.pitch.fit` describes the method and calls these
functions. Each frame's evidence comes as one :class:`Points`; matrices are
normalised pixels -> normalised pitch, called ``hn`` or ``h``.

numba keeps the compiled code on disk and notices changes to this file only,
so whatever else the functions need, the markings included, is an argument.
"""

import logging
from typing import NamedTuple

import numpy as np
from numba import njit

logger = logging.getLogger(__name__)


class Points(NamedTuple):
    """The evidence of a frame and the scale of its residuals."""

    x: np.ndarray  # (N, 3) homogeneous normalised pixels
    cls: np.ndarray  # (N,) int64, their markings
    weight: np.ndarray  # (N,) the square root of each point's weight
    lines: np.ndarray  # (M, 3) the normalised markings: a line ...
    conics: np.ndarray  # (M, 3, 3) ... or a conic,
    is_circle: np.ndarray  # (M,) by this flag
    unit: float  # residual pixels per normalised pixel
    loss_scale: float  # of the soft-L1 loss, residual pixels


def _compiled(function):
    """``function`` compiled without the GIL at its first call, and kept on disk where that works."""
    options = {"nogil": True, "error_model": "numpy"}
    try:
        compiled = njit(cache=True, **options)(function)
        disk = compiled._cache
        disk.load_overload = _or_none(disk.load_overload)
        disk.save_overload = _or_none(disk.save_overload)
        return compiled
    # no folder numba can write to, or a numba that keeps its cache elsewhere
    except (RuntimeError, AttributeError):
        return njit(**options)(function)


def _or_none(method):
    """``method`` of numba's cache, None where it fails: a full disk or a damaged file costs a compilation, not the fit."""

    def attempt(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except Exception as error:
            logger.info("The compiled homography fit is not cached: %r", error)
            return None

    return attempt


@_compiled
def updated(hn0, delta):
    """``hn0 (I + D(delta))``: ``delta`` (8, 1) holds D row by row, without its last entry."""
    out = hn0.copy()
    for a in range(3):
        for i in range(8):
            out[a, i % 3] += hn0[a, i // 3] * delta[i, 0]
    return out


@_compiled
def _image_markings(h, k, points):
    """Each marking seen through two matrices: a line's ``H^T L`` in row 0, a circle's ``H^T C K``. (M, 3, 3)"""
    out = np.zeros(points.conics.shape)
    for m in range(len(out)):
        for i in range(3):
            if not points.is_circle[m]:
                for a in range(3):
                    out[m, 0, i] += h[a, i] * points.lines[m, a]
                continue
            for b in range(3):
                hc = 0.0
                for a in range(3):
                    hc += h[a, i] * points.conics[m, a, b]
                for j in range(3):
                    out[m, i, j] += hc * k[b, j]
    return out


@_compiled
def _distance(image, m, circle, x0, x1, x2):
    """A point against marking ``m``'s image: ``num``, ``v_0``, ``v_1`` of the distance ``num / |v_01|`` (half that for a circle)."""
    v0, v1, v2 = image[m, 0, 0], image[m, 0, 1], image[m, 0, 2]
    if circle:  # Sampson: v = H^T C H x
        v0, v1, v2 = (
            v0 * x0 + v1 * x1 + v2 * x2,
            image[m, 1, 0] * x0 + image[m, 1, 1] * x1 + image[m, 1, 2] * x2,
            image[m, 2, 0] * x0 + image[m, 2, 1] * x1 + image[m, 2, 2] * x2,
        )
    return v0 * x0 + v1 * x1 + v2 * x2, v0, v1


@_compiled
def distances(h, points):
    """Signed image distance (unit px) of each point to its marking under ``h``."""
    x, cls = points.x, points.cls
    image = _image_markings(h, h, points)
    out = np.empty(len(x))
    for p in range(len(x)):
        circle = points.is_circle[cls[p]]
        num, v0, v1 = _distance(image, cls[p], circle, x[p, 0], x[p, 1], x[p, 2])
        den = np.sqrt(v0 * v0 + v1 * v1) * (2 if circle else 1)
        out[p] = num / max(den, 1e-12) * points.unit
    return out


@_compiled
def residuals(h, points):
    """The distances, weighted."""
    out = distances(h, points)
    for p in range(len(out)):
        out[p] *= points.weight[p]
    return out


@_compiled
def jacobian(hn0, h, points):
    """d residuals / d delta (N, 8) at ``h = hn0 (I + D(delta))``, in closed form.

    ``dH / d delta_(k, j) = hn0 E_kj`` whatever delta is, so for a line
    point (image line ``v = H^T L``, residual ``v . x / |v_01|``) the
    derivative of ``v`` is ``(hn0^T L)_k e_j``; for a circle point
    (``y = H x``, ``f = y^T C y``, ``v = H^T C y``, Sampson residual
    ``f / 2 |v_01|``) it is ``df = 2 x_j (hn0^T C y)_k`` and
    ``dv_a = [a = j] (hn0^T C y)_k + x_j (H^T C hn0)_ak``.
    """
    x, cls = points.x, points.cls
    image = _image_markings(h, h, points)
    start = _image_markings(hn0, h, points)  # hn0^T L, or hn0^T C H
    out = np.empty((len(x), 8))
    q = np.empty(3)
    for p in range(len(x)):
        m = cls[p]
        circle = points.is_circle[m]
        num, v0, v1 = _distance(image, m, circle, x[p, 0], x[p, 1], x[p, 2])
        n = max(np.sqrt(v0 * v0 + v1 * v1), 1e-12)
        for k in range(3):
            q[k] = start[m, 0, k]
            if circle:
                q[k] = 0.0
                for j in range(3):
                    q[k] += start[m, k, j] * x[p, j]
        for i in range(8):
            k, j = i // 3, i % 3
            slope = 0.0  # v_01 . dv_01
            if j < 2:
                slope = (v1 if j else v0) * q[k]
            if circle:
                slope += x[p, j] * (v0 * start[m, k, 0] + v1 * start[m, k, 1])
                slope /= 2
            d = x[p, j] * q[k] / n - num * slope / (n * n * n)
            out[p, i] = d * points.weight[p] * points.unit
    return out


@_compiled
def loss(r, loss_scale):
    """The soft-L1 cost of weighted residuals."""
    total = 0.0
    for p in range(len(r)):
        total += np.sqrt(1 + (r[p] / loss_scale) ** 2) - 1
    return 2 * loss_scale**2 * total


@_compiled
def _normal_equations(jac, r, loss_scale):
    """``J^T W J`` (8, 8) and ``-J^T W r`` (8, 1) with the loss's IRLS weights W."""
    a, b = np.zeros((8, 8)), np.zeros((8, 1))
    for p in range(len(r)):
        w = 1.0 / np.sqrt(1 + (r[p] / loss_scale) ** 2)
        for i in range(8):
            wj = w * jac[p, i]
            b[i, 0] -= wj * r[p]
            for j in range(i + 1):
                a[i, j] += wj * jac[p, j]
    for i in range(8):
        for j in range(i):
            a[j, i] = a[i, j]
    return a, b


@_compiled
def _solve(a, b):
    """``a^-1 b`` into ``b`` (N, K), by elimination with partial pivoting (``a`` is overwritten); False when ``a`` is singular."""
    n, columns = b.shape
    for k in range(n):
        pivot = k
        for i in range(k + 1, n):
            if abs(a[i, k]) > abs(a[pivot, k]):
                pivot = i
        if a[pivot, k] == 0:
            return False
        if pivot != k:
            for j in range(n):
                a[k, j], a[pivot, j] = a[pivot, j], a[k, j]
            for j in range(columns):
                b[k, j], b[pivot, j] = b[pivot, j], b[k, j]
        for i in range(k + 1, n):
            factor = a[i, k] / a[k, k]
            for j in range(k + 1, n):
                a[i, j] -= factor * a[k, j]
            for j in range(columns):
                b[i, j] -= factor * b[k, j]
    for k in range(n - 1, -1, -1):
        for j in range(columns):
            for i in range(k + 1, n):
                b[k, j] -= a[k, i] * b[i, j]
            b[k, j] /= a[k, k]
    return True


@_compiled
def refine(hn0, points, max_evaluations):
    """Levenberg-Marquardt (IRLS on the soft-L1 loss) from ``hn0``: the matrix, its cost and ``J^T W J`` about it."""
    delta = np.zeros((8, 1))
    lam = 1e-3
    h = hn0
    r = residuals(h, points)
    cost = loss(r, points.loss_scale)
    small = False
    for _ in range(max_evaluations):
        jac = jacobian(hn0, h, points)
        a, b = _normal_equations(jac, r, points.loss_scale)
        improved = False
        for _ in range(6):
            damped, step = a.copy(), b.copy()
            for i in range(8):
                damped[i, i] += lam * (a[i, i] + 1e-9)
            if not _solve(damped, step):
                lam *= 10
                continue
            largest = 0.0
            for i in range(8):
                largest = max(largest, abs(step[i, 0]))
                step[i, 0] += delta[i, 0]
            h_new = updated(hn0, step)
            r_new = residuals(h_new, points)
            cost_new = loss(r_new, points.loss_scale)
            if np.isfinite(cost_new) and cost_new < cost:
                improved = True
                small = cost - cost_new < 1e-6 * max(cost, 1e-12) or largest < 1e-9
                delta, h, r, cost = step, h_new, r_new, cost_new
                lam = max(lam / 3, 1e-9)
                break
            lam *= 4
        if not improved or small:
            break
    hn = _unit(h)
    # the Jacobian about the solution itself (delta = 0 at hn), as the covariance reads it
    jac = jacobian(hn, hn, points)
    return hn, cost, _normal_equations(jac, r, points.loss_scale)[0]


@_compiled
def _unit(h):
    """``h`` at unit Frobenius norm."""
    total = 0.0
    for i in range(3):
        for j in range(3):
            total += h[i, j] ** 2
    out = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            out[i, j] = h[i, j] / np.sqrt(total)
    return out


@_compiled
def _product(a, b):
    """``a b`` of two 3 x 3 matrices."""
    out = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                out[i, j] += a[i, k] * b[k, j]
    return out


@_compiled
def usable(matrix):
    """Finite and not singular after rescaling pixels by 1000 and metres by 100."""
    m = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            if not np.isfinite(matrix[i, j]):
                return False
            m[i, j] = matrix[i, j]
            m[i, j] *= (0.01 if i < 2 else 1.0) * (1000.0 if j < 2 else 1.0)
    s = np.linalg.svd(m)[1]
    return s[0] > 0 and s[2] / s[0] > 1e-6


@_compiled
def _depth(m, x, p):
    """The third coordinate of point ``p`` of ``x`` under ``m``: its sign tells the side of the horizon."""
    return m[2, 0] * x[p, 0] + m[2, 1] * x[p, 1] + m[2, 2] * x[p, 2]


@_compiled
def orientation(m, x):
    """Sign of the Jacobian of the map ``m`` -> pitch, by majority over the points ``x`` (N, 3): 1 for a real camera above it.

    The pitch frame (x along, y across towards the main camera) seen from
    above keeps the image's orientation; a mirrored matrix flips it. Beyond
    the horizon the sign flips too, hence points that show the pitch.
    """
    det = (
        m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1])
        - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
        + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0])
    )
    kept = 0
    for p in range(len(x)):
        kept += 1 if det * _depth(m, x, p) > 0 else -1
    return (kept > 0) - (kept < 0)


@_compiled
def best_refined(starts, points, max_evaluations, to_pitch, t_img):
    """Refine each of ``starts`` (S, 3, 3); the usable, not mirrored fit of lowest cost.

    Returns its index (-1: none is valid), matrix, cost, ``J^T W J`` and
    frame -> pitch matrix (``to_pitch``: normalised pitch -> metres).
    """
    best, best_cost = -1, np.inf
    best_hn, best_jtj, best_matrix = starts[0], np.zeros((8, 8)), starts[0]
    for s in range(len(starts)):
        hn, cost, jtj = refine(starts[s], points, max_evaluations)
        matrix = _unit(_product(_product(to_pitch, hn), t_img))
        if not usable(matrix) or orientation(hn, points.x) < 0:
            continue
        if best < 0 or cost < best_cost:
            best, best_cost, best_hn, best_jtj, best_matrix = s, cost, hn, jtj, matrix
    return best, best_hn, best_cost, best_jtj, best_matrix


@_compiled
def _spread(m, jtj, sigma, x):
    """Std (m) of the pitch position of each of ``x`` (N, 3) under ``m`` (-> metres) and the covariance ``sigma^2 jtj^-1``; all inf without one."""
    cov = np.eye(8)
    std = np.full(len(x), np.inf)
    if not _solve(jtj.copy(), cov):
        return std
    d = np.empty(8)
    for p in range(len(x)):
        w = _depth(m, x, p)
        variance = 0.0
        for a in range(2):
            position = (m[a, 0] * x[p, 0] + m[a, 1] * x[p, 1] + m[a, 2] * x[p, 2]) / w
            for i in range(8):  # d position / d delta_(k, j)
                k = i // 3
                d[i] = x[p, i % 3] * (m[a, k] - position * m[2, k]) / w
            for i in range(8):
                for j in range(8):
                    variance += d[i] * cov[i, j] * d[j]
        if not np.isfinite(variance) or variance < 0:
            std[:] = np.inf
            break
        std[p] = np.sqrt(sigma**2 * variance)
    return std


@_compiled
def checked(
    hn, points, jtj, to_pitch, bottom, lower, sigma, inlier_px, min_front_share
):
    """The fit's share of inliers, whether its points lie before the horizon, and the std (m) of its pitch positions.

    ``bottom`` (1, 3) is a point on the visible side of the horizon,
    ``lower`` (L, 3) the points whose positions count.
    """
    far = distances(hn, points)
    x = points.x
    m = _product(to_pitch, hn)
    side = np.sign(_depth(m, bottom, 0))
    inliers = front = 0
    for p in range(len(x)):
        inliers += abs(far[p]) < inlier_px
        front += _depth(m, x, p) * side > 0
    share = inliers / len(x)
    if front / len(x) < min_front_share:
        return share, False, np.zeros(0)
    ahead = np.empty(len(lower), np.bool_)
    for p in range(len(lower)):
        ahead[p] = _depth(m, lower, p) * side > 0
    probes = lower[ahead] if ahead.sum() >= 5 else x
    return share, True, _spread(m, jtj, sigma, probes)


@_compiled
def template_costs(bank, points, bottom, cap):
    """Soft-L1 cost (in units of the loss scale squared) of each matrix of ``bank`` (T, 3, 3).

    A point counts as at most ``cap`` px off, and as that far when it lies
    beyond the matrix's horizon, on the other side than ``bottom`` (1, 3).
    """
    out = np.zeros(len(bank))
    for t in range(len(bank)):
        far = distances(bank[t], points)
        side = _depth(bank[t], bottom, 0)
        for p in range(len(far)):
            front = _depth(bank[t], points.x, p) * side > 0
            d = min(abs(far[p]), cap) if front else cap
            z = (d / points.loss_scale) ** 2
            out[t] += 2 * (np.sqrt(1 + z) - 1) * points.weight[p] ** 2
    return out
