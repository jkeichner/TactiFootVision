"""The homography fit: one robust fit of a frame -> pitch homography to line and circle points.

Evidence, in frame pixels: points on a known straight marking (a
:class:`~tactifoot_vision.enums.PitchMarking` line) and points on a known
circle (the centre circle, the penalty arcs), each with a weight (the line
network's probability).

The residuals are image distances, in pixels of the frame scaled to 960 px
wide: a line point's distance to its marking's image line (``H^T L``) and a
circle point's Sampson distance to its marking's image conic (``H^T C H``).
Coordinates are normalised (Hartley) on both sides and the matrix is
updated multiplicatively, ``H = H0 (I + D)``; Levenberg-Marquardt (IRLS on
a soft-L1 loss) uses the Jacobian in closed form. This arithmetic is in
:mod:`tactifoot_vision.pitch._fit_kernels`, which numba compiles at the
first fit.

Starts: a direct linear solve with every line point on its line (four lines,
two in each direction, determine a homography) and its mirror images when it
comes out mirrored; the caller's previous matrix; and, only when there is no
previous matrix, the ``template_top`` best distinct cameras of a bank of
1,440 main-camera views. Each start is refined, the lowest robust cost wins,
evidence the fit leaves far off is dropped and the fit redone. A result is
refused when it is singular, mirrored (a real camera above the pitch never
flips its orientation), puts evidence beyond its horizon, or when the
evidence leaves it undetermined: the fit's covariance, propagated to pitch
positions over the lower frame, is its uncertainty in metres.

Matrices are frame -> pitch in standard-pitch metres (105 x 68 m, corner
origin; :mod:`tactifoot_vision.pitch.markings`).
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from tactifoot_vision.pitch.markings import GEOMETRY, NUM_MARKINGS

UNIT_WIDTH = 960.0  # residuals are pixels of the frame scaled to this width
_PITCH_CENTRE = np.array([52.5, 34.0])
_PITCH_SCALE = 50.0
# Pitch landmarks in normalised pitch coordinates (homogeneous).
_LINES = np.array(
    [m.line if m.kind == "line" else np.zeros(3) for m in GEOMETRY], float
)
_CONICS = np.array(
    [m.conic if m.kind == "circle" else np.zeros((3, 3)) for m in GEOMETRY], float
)
_IS_CIRCLE = np.array([m.kind == "circle" for m in GEOMETRY])


def _pitch_norm() -> np.ndarray:
    s = 1.0 / _PITCH_SCALE
    return np.array(
        [[s, 0, -_PITCH_CENTRE[0] * s], [0, s, -_PITCH_CENTRE[1] * s], [0, 0, 1.0]]
    )


T_PITCH = _pitch_norm()
T_PITCH_INV = np.linalg.inv(T_PITCH)
_LINES_N = _LINES @ T_PITCH_INV  # (T^-T L)^T = L^T T^-1
_LINES_N /= np.maximum(np.hypot(_LINES_N[:, 0], _LINES_N[:, 1]), 1e-12)[:, None]
_CONICS_N = np.einsum("ji,cjk,kl->cil", T_PITCH_INV, _CONICS, T_PITCH_INV)


def image_norm(size: tuple[int, int]) -> np.ndarray:
    w, h = size
    s = 2.0 / max(w, h)
    return np.array([[s, 0, -w / 2 * s], [0, s, -h / 2 * s], [0, 0, 1.0]])


@dataclass
class Evidence:
    """What one frame shows: points of known markings, in frame pixels, with their weights."""

    size: tuple[int, int]
    pt_class: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    pt_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    pt_weight: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def empty(self) -> bool:
        return len(self.pt_class) == 0


@dataclass
class LinePoints:
    """A frame's points on the painted markings, as the line network finds them.

    ``marking`` holds indices into :data:`~tactifoot_vision.pitch.markings.MARKINGS`,
    ``xy`` frame pixels and ``prob`` the network's probability of each point.
    """

    marking: np.ndarray
    xy: np.ndarray
    prob: np.ndarray

    def __post_init__(self) -> None:
        self.marking = np.asarray(self.marking, dtype=np.int64).reshape(-1)
        self.xy = np.asarray(self.xy, dtype=np.float32).reshape(-1, 2)
        self.prob = np.asarray(self.prob, dtype=np.float32).reshape(-1)
        if not len(self.marking) == len(self.xy) == len(self.prob):
            raise ValueError(
                f"{len(self.marking)} markings, {len(self.xy)} points and {len(self.prob)} probabilities"
            )
        if len(self.marking) and not (
            0 <= self.marking.min() and self.marking.max() < NUM_MARKINGS
        ):
            raise ValueError(f"marking indices must be in [0, {NUM_MARKINGS})")

    def __len__(self) -> int:
        return len(self.marking)

    @classmethod
    def empty(cls) -> "LinePoints":
        return cls(
            np.zeros(0, np.int64), np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
        )


@lru_cache(maxsize=1024)
def _evenly_spaced(n: int, count: int) -> np.ndarray:
    """``count`` indices spread over ``range(n)``, both ends included."""
    return np.linspace(0, n - 1, count).round().astype(int)


def select_points(
    points: LinePoints,
    size: tuple[int, int],
    *,
    min_prob: float = 0.3,
    per_class: int = 24,
) -> "Evidence":
    """The evidence of a frame of ``size`` (width, height): points of at least ``min_prob``, at most ``per_class`` per marking.

    The points kept of a marking are evenly spaced along its longer image
    axis, so a long line does not cost more than it informs; each weighs its
    probability.
    """
    keep = points.prob >= min_prob
    cls = points.marking[keep]
    xy = points.xy[keep].astype(float)
    prob = points.prob[keep].astype(float)
    take = []
    for c in np.unique(cls):
        idx = np.flatnonzero(cls == c)
        if len(idx) > per_class:
            x, y = xy[idx].T
            order = idx[np.argsort(y if np.ptp(y) > np.ptp(x) else x)]
            idx = order[_evenly_spaced(len(order), per_class)]
        take.append(idx)
    take = np.concatenate(take) if take else np.zeros(0, int)
    return Evidence(size, cls[take].astype(int), xy[take], prob[take])


@dataclass(frozen=True)
class FitConfig:
    """Tunables of the joint fit (pixels at 960 px wide; metres on the pitch)."""

    loss_scale_px: float = 2.0  # soft-L1
    max_evaluations: int = 30  # LM iterations
    max_uncertainty_m: float = (
        2.0  # reject above: the evidence leaves the matrix undetermined
    )
    sigma_px: float = 1.5  # residual noise assumed by the covariance
    inlier_px: float = 3.0
    min_front_share: float = 0.95  # evidence points on the visible side of the horizon
    template_top: int = 3  # distinct templates refined when there is no previous matrix
    gate_px: float = (
        8.0  # second pass without the evidence the first fit leaves this far off
    )
    refine_top: int = 2  # starts refined, by their cost before refinement (the previous matrix always)


@dataclass
class Fit:
    """A solved frame: ``matrix`` frame -> pitch (corner metres) or None, and how it went."""

    matrix: np.ndarray | None
    uncertainty_m: float = np.inf
    inlier_share: float = 0.0
    cost: float = np.inf
    start: str = ""
    reason: str = ""
    candidate: np.ndarray | None = None  # the best matrix before the checks
    tried_templates: bool = (
        False  # the template search ran (the caller may back it off)
    )


def _normalised(pixels: np.ndarray, t_img: np.ndarray) -> np.ndarray:
    """Homogeneous normalised coordinates (n x 3) of frame pixels (n x 2)."""
    return np.column_stack([pixels, np.ones(len(pixels))]) @ t_img.T


@lru_cache(maxsize=16)
def _normalised_frame(size: tuple[int, int]) -> tuple[np.ndarray, ...]:
    """A frame size's normalisation, its bottom centre (on the visible side of the horizon) and its ``lower_frame``, normalised."""
    w, h = size
    t_img = image_norm(size)
    bottom = np.array([[w / 2, h - 1]])
    return t_img, _normalised(bottom, t_img), _normalised(lower_frame(size), t_img)


class _Problem:
    """The evidence of one frame, normalised for the compiled functions: ``kernels``, which take its ``points``."""

    def __init__(self, ev: Evidence, config: FitConfig) -> None:
        # here, because it imports numba, which whoever fits nothing should not wait for
        from tactifoot_vision.pitch import _fit_kernels as kernels

        # compiled code does not check its indices
        cls = np.array(ev.pt_class, np.int64)
        if not len(cls) == len(ev.pt_xy) == len(ev.pt_weight):
            raise ValueError(
                "evidence needs a marking, a position and a weight per point"
            )
        if len(cls) and not 0 <= cls.min() <= cls.max() < NUM_MARKINGS:
            raise ValueError(f"marking indices must be in [0, {NUM_MARKINGS})")
        self.kernels = kernels
        self.ev = ev
        self.config = config
        self.t_img, self.bottom, self.lower = _normalised_frame(ev.size)
        self.points = kernels.Points(
            _normalised(ev.pt_xy, self.t_img),
            cls,
            np.sqrt(np.asarray(ev.pt_weight, float)),
            _LINES_N,
            _CONICS_N,
            _IS_CIRCLE,
            unit=UNIT_WIDTH / 2.0 * (max(ev.size) / ev.size[0]),
            loss_scale=float(config.loss_scale_px),
        )

    def cost(self, hn: np.ndarray) -> float:
        """Robust cost of a matrix."""
        return self.kernels.loss(
            self.kernels.residuals(hn, self.points), self.points.loss_scale
        )


def to_pixels(hn: np.ndarray, t_img: np.ndarray) -> np.ndarray:
    m = T_PITCH_INV @ hn @ t_img
    return m / np.linalg.norm(m)


def to_normalised(matrix: np.ndarray, t_img: np.ndarray) -> np.ndarray:
    m = T_PITCH @ np.asarray(matrix, float) @ np.linalg.inv(t_img)
    return m / np.linalg.norm(m)


def line_start(prob: _Problem) -> np.ndarray | None:
    """Direct linear solve (normalised): every line point on its class's line (L^T H x = 0).

    Circle points are left out (their constraint is quadratic). Four lines,
    two in each direction, fix the eight degrees of freedom.
    """
    x, cls, weight = prob.points[:3]
    on_line = ~_IS_CIRCLE[cls]
    a = _LINES_N[cls[on_line]][:, :, None] * x[on_line][:, None]
    a = a.reshape(-1, 9) * weight[on_line][:, None]
    if len(a) < 8:
        return None
    # vt must be 9 x 9: the minimal 8 x 9 system needs the full factors. For more
    # rows they only add an unused n x n matrix, which OpenBLAS builds on every core.
    _, s, vt = np.linalg.svd(a, full_matrices=len(a) < 9)
    if len(s) < 8 or s[7] < 1e-6 * s[0]:  # rank 8: one null vector, the matrix
        return None
    hn = vt[-1].reshape(3, 3)
    if not np.isfinite(hn).all() or abs(np.linalg.det(hn)) < 1e-12:
        return None
    return hn / np.linalg.norm(hn)


_BANKS: dict[tuple[int, int], np.ndarray] = {}


def template_bank(size: tuple[int, int]) -> np.ndarray:
    """Normalised frame -> pitch matrices of 1,440 main-camera views (behind the near touchline, panning, tilting, zooming).

    A start for evidence no linear solve can use (a circle and one or two
    lines): the templates with the lowest robust cost are refined. Every
    template is a real camera above the pitch, so none is mirrored.
    """
    key = size
    if key in _BANKS:
        return _BANKS[key]

    scale = max(size) / 1920
    out = []
    for back, height in ((25.0, 14.0), (45.0, 22.0), (70.0, 30.0)):
        for tx in np.arange(-5.0, 111.0, 5.0):
            for ty in (5.0, 20.0, 34.0, 48.0):
                for focal in (900.0, 1400.0, 2100.0, 3200.0, 4800.0):
                    m = _camera((52.5, 68.0 + back, height), (tx, ty, 0.0),
                               focal * scale, size)  # fmt: skip
                    out.append(to_normalised(m, image_norm(size)))
    _BANKS[key] = np.array(out)
    return _BANKS[key]


def template_starts(prob: "_Problem") -> list[tuple[str, np.ndarray]]:
    """The ``template_top`` templates of lowest cost whose views differ (no two within 10 m over the lower frame)."""
    k = prob.config.template_top
    bank = template_bank(prob.ev.size)
    # 50 px: a point far off or beyond the horizon
    cost = prob.kernels.template_costs(bank, prob.points, prob.bottom, 50.0)
    if k <= 1:
        return [("template", bank[int(np.argmin(cost))])]
    px = prob.lower
    chosen, views = [], []
    for i in np.argsort(cost):
        p = px @ bank[i].T
        if np.any(np.abs(p[:, 2]) < 1e-9):
            continue
        xy = (T_PITCH_INV @ p.T).T
        xy = xy[:, :2] / xy[:, 2:]
        if all(np.nanmedian(np.linalg.norm(xy - v, axis=1)) > 10.0 for v in views):
            chosen.append(("template", bank[i]))
            views.append(xy)
        if len(chosen) == k:
            break
    return chosen


def lower_frame(size: tuple[int, int], top: float = 0.35) -> np.ndarray:
    """A 5 x 4 grid of pixels over the frame from ``top`` of its height down: what must be on the pitch side."""
    w, h = size
    xs = (np.arange(5) + 0.5) / 5 * w
    ys = h * top + (np.arange(4) + 0.5) / 4 * h * (1 - top)
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


def inlier_share(ev: Evidence, config: FitConfig, matrix: np.ndarray) -> float:
    """Share of the evidence points within ``config.inlier_px`` of their markings under ``matrix`` (frame -> pitch)."""
    if ev.empty():
        return 0.0
    prob = _Problem(ev, config)
    far = prob.kernels.distances(to_normalised(matrix, prob.t_img), prob.points)
    return float(np.mean(np.abs(far) < config.inlier_px))


def solve(
    ev: Evidence,
    config: FitConfig,
    previous: np.ndarray | None = None,
    *,
    templates: bool = True,
) -> Fit:
    """The joint fit of one frame's evidence; ``previous`` (frame -> pitch) is a start.

    1. Starts: the linear solve (and its mirror images when it comes out
       mirrored) and the previous matrix; each refined on all the evidence,
       the valid one with the lowest robust cost kept.
    2. Only when there is no previous matrix (and ``templates``): the
       ``template_top`` distinct templates of lowest cost, refined too.
    3. Gating: evidence the fit leaves far off is dropped and the fit redone.
    4. Checks: the evidence on the visible side of the horizon (the side of
       the frame's bottom centre) and the uncertainty at most
       ``max_uncertainty_m``.
    """
    if ev.empty():
        return Fit(None, reason="no evidence")
    prob = _Problem(ev, config)
    if len(ev.pt_class) < 8:
        return Fit(None, reason="too little evidence")
    starts = _line_starts(prob, "lines")
    if previous is not None:
        previous = np.array(previous, float, order="C").reshape(3, 3)
        if prob.kernels.usable(previous):
            starts.append(("previous", to_normalised(previous, prob.t_img)))
    best = _best_refined(prob, _to_refine(prob, starts))
    use_templates = templates and previous is None
    if use_templates:
        other = _best_refined(prob, template_starts(prob))
        if other is not None and (best is None or other[2] < best[2]):
            best = other
    fit = _checked(prob, best)
    fit.tried_templates = use_templates
    return fit


def _checked(prob: _Problem, best) -> Fit:
    """Gating, then the horizon and uncertainty checks, of the best refined start."""
    if best is None:
        return Fit(None, reason="no valid fit")
    config, points = prob.config, prob.points
    name, hn, cost, jtj, matrix = best
    # gating: drop what the fit leaves far off, fit again
    keep = np.abs(prob.kernels.distances(hn, points)) < config.gate_px
    if 8 <= keep.sum() < len(keep):
        gated = points._replace(
            x=points.x[keep], cls=points.cls[keep], weight=points.weight[keep]
        )
        refined = _best_refined(prob, [(name + "+gated", hn)], gated)
        if refined is not None:
            points = gated
            name, hn, cost, jtj, matrix = refined
    fit = Fit(None, cost=cost, start=name, candidate=matrix)
    fit.inlier_share, in_front, std_m = prob.kernels.checked(
        hn, points, jtj, T_PITCH_INV, prob.bottom, prob.lower,
        float(config.sigma_px), float(config.inlier_px), float(config.min_front_share),
    )  # fmt: skip
    if not in_front:
        fit.reason = "evidence beyond the horizon"
        return fit
    fit.uncertainty_m = float(np.median(std_m))
    if not fit.uncertainty_m <= config.max_uncertainty_m:
        fit.reason = "undetermined"
        return fit
    fit.matrix = matrix
    return fit


def _line_starts(prob: _Problem, name: str) -> list:
    """The linear solve, and its two mirror images when it comes out mirrored (a symmetric set fits both)."""
    hn = line_start(prob)
    if hn is None:
        return []
    out = [(name, hn)]
    if prob.kernels.orientation(hn, prob.points.x) < 0:
        m = to_pixels(hn, prob.t_img)
        for mirror in (_MIRROR_X, _MIRROR_Y):
            out.append((name + "-mirrored", to_normalised(mirror @ m, prob.t_img)))
    return out


def _to_refine(prob: _Problem, starts: list) -> list:
    """The previous frame's matrix and the ``refine_top`` other starts of lowest cost."""
    top = prob.config.refine_top
    if len(starts) <= top:
        return starts
    # the previous matrix is always refined: two mirror starts must not push it out
    kept = [s for s in starts if s[0] == "previous"]
    rest = [s for s in starts if s[0] != "previous"]
    costs = np.array([prob.cost(h) for _, h in rest])
    costs = np.where(np.isfinite(costs), costs, np.inf)
    return kept + [rest[i] for i in np.argsort(costs, kind="stable")[:top]]


def _best_refined(prob: _Problem, starts: list, points=None):
    """Refine the starts on ``points`` (all of the problem's when None): the valid fit (usable, not mirrored) with the lowest robust cost."""
    if not starts:
        return None
    index, *fit = prob.kernels.best_refined(
        np.array([hn for _, hn in starts]), prob.points if points is None else points,
        int(prob.config.max_evaluations), T_PITCH_INV, prob.t_img,
    )  # fmt: skip
    return None if index < 0 else (starts[index][0], *fit)


_MIRROR_X = np.array([[-1.0, 0, 105.0], [0, 1, 0], [0, 0, 1]])
_MIRROR_Y = np.array([[1.0, 0, 0], [0, -1, 68.0], [0, 0, 1]])


def _camera(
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
