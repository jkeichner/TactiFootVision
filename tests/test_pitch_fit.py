"""The homography fit on synthetic cameras: exact recovery, noise, outliers, the weak cases, the mirror, the Jacobian."""

import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from line_points import marking_points, project
from tactifoot_vision.enums import PitchMarking
from tactifoot_vision.pitch import _fit_kernels as kernels
from tactifoot_vision.pitch import fit as S
from tactifoot_vision.pitch.markings import (
    FLIP_ACROSS,
    FLIP_ALONG,
    GEOMETRY,
    INDEX,
    MARKINGS,
    NUM_MARKINGS,
)

SIZE = (1920, 1080)
camera = S._camera


def evidence(
    matrix, size=SIZE, names=None, noise_px=0.0, per_class=20, rng=None
) -> S.Evidence:
    """What a frame of ``matrix`` shows: points of its visible markings, with noise."""
    rng = rng or np.random.default_rng(0)
    ev = S.Evidence(size)
    cls, pts = [], []
    for name in names or MARKINGS:
        xy, ok = project(matrix, marking_points(PitchMarking(name)), size)
        xy = xy[ok]
        if len(xy) < 2:
            continue
        take = np.linspace(0, len(xy) - 1, min(per_class, len(xy))).astype(int)
        pts.append(xy[take] + rng.normal(0, noise_px, (len(take), 2)))
        cls.append(np.full(len(take), INDEX[PitchMarking(name)]))
    if pts:
        ev.pt_xy = np.vstack(pts)
        ev.pt_class = np.concatenate(cls)
        ev.pt_weight = np.ones(len(ev.pt_class))
    return ev


def pitch_error(a: np.ndarray, b: np.ndarray, size=SIZE) -> float:
    """Largest distance (m) between two frame -> pitch matrices over the lower frame."""
    ph = np.column_stack([S.lower_frame(size), np.ones(20)])
    pa, pb = ph @ a.T, ph @ b.T
    return float(
        np.linalg.norm(pa[:, :2] / pa[:, 2:] - pb[:, :2] / pb[:, 2:], axis=1).max()
    )


VIEWS = {
    "centre": camera(),
    "left box": camera(target=(14.0, 34.0, 0.0), focal_px=2200),
    "right box rolled": camera(target=(92.0, 30.0, 0.0), focal_px=1800, roll_deg=3),
    "wide": camera(target=(40.0, 34.0, 0.0), focal_px=1100),
}
BOX = [
    PitchMarking.BIG_RECT_LEFT_TOP,
    PitchMarking.BIG_RECT_LEFT_BOTTOM,
    PitchMarking.BIG_RECT_LEFT_MAIN,
    PitchMarking.SMALL_RECT_LEFT_MAIN,
]
SYMMETRIC = [
    PitchMarking.CIRCLE_CENTRAL,
    PitchMarking.MIDDLE_LINE,
    PitchMarking.SIDE_LINE_TOP,
]


def test_markings_lie_on_the_standard_pitch_and_flips_are_involutions():
    assert NUM_MARKINGS == len(PitchMarking) == 20
    for m in GEOMETRY:
        if m.kind == "line":
            h = np.array([[*m.start, 1.0], [*m.end, 1.0]])
            assert np.abs(h @ m.line).max() < 1e-9, m.name
            assert 0 <= m.start.min() and m.end[0] <= 105 and m.end[1] <= 68
    for flip in (FLIP_ALONG, FLIP_ACROSS):
        assert all(flip[flip[i]] == i for i in range(NUM_MARKINGS))
    assert (
        MARKINGS[FLIP_ALONG[INDEX[PitchMarking.CIRCLE_LEFT]]]
        == PitchMarking.CIRCLE_RIGHT
    )
    assert (
        MARKINGS[FLIP_ACROSS[INDEX[PitchMarking.SIDE_LINE_TOP]]]
        == PitchMarking.SIDE_LINE_BOTTOM
    )


@pytest.mark.parametrize("view", VIEWS)
def test_exact_recovery(view):
    truth = VIEWS[view]
    fit = S.solve(evidence(truth), S.FitConfig())
    assert fit.matrix is not None, fit.reason
    assert pitch_error(fit.matrix, truth) < 1e-3


@pytest.mark.parametrize("view", VIEWS)
def test_noise_gives_a_small_error_and_honest_uncertainty(view):
    truth = VIEWS[view]
    fit = S.solve(
        evidence(truth, noise_px=1.5, rng=np.random.default_rng(1)), S.FitConfig()
    )
    assert fit.matrix is not None, fit.reason
    assert pitch_error(fit.matrix, truth) < 0.5
    assert fit.uncertainty_m < 0.5


def test_outliers_are_gated_out():
    truth = VIEWS["left box"]
    ev = evidence(truth, noise_px=0.5, rng=np.random.default_rng(2))
    rng = np.random.default_rng(3)
    bad = rng.random(len(ev.pt_xy)) < 0.15  # moved anywhere in the frame
    ev.pt_xy[bad] = rng.random((bad.sum(), 2)) * SIZE
    fit = S.solve(ev, S.FitConfig())
    assert fit.matrix is not None, fit.reason
    assert pitch_error(fit.matrix, truth) < 0.5
    assert "gated" in fit.start


def test_four_lines_two_directions_suffice():
    truth = VIEWS["left box"]
    fit = S.solve(evidence(truth, names=BOX), S.FitConfig())
    assert fit.matrix is not None, fit.reason
    assert pitch_error(fit.matrix, truth) < 1e-3


def test_minimal_linear_system_four_lines_two_points_each():
    """Eight equations (four lines, two points each) determine the matrix exactly: the 8 x 9 system has rank 8."""
    truth = VIEWS["left box"]
    ev = evidence(truth, names=BOX, per_class=2)
    assert len(ev.pt_class) == 8
    prob = S._Problem(ev, S.FitConfig())
    hn = S.line_start(prob)
    assert hn is not None
    assert pitch_error(S.to_pixels(hn, prob.t_img), truth) < 1e-6


def test_parallel_lines_only_are_rejected():
    names = [
        PitchMarking.BIG_RECT_LEFT_MAIN,
        PitchMarking.SMALL_RECT_LEFT_MAIN,
        PitchMarking.SIDE_LINE_LEFT,
    ]
    assert (
        S.solve(evidence(VIEWS["left box"], names=names), S.FitConfig()).matrix is None
    )


def test_circle_and_halfway_line_alone_are_undetermined():
    """A circle and a line through its centre leave one degree of freedom: no matrix, whatever the start."""
    truth = VIEWS["centre"]
    names = [PitchMarking.CIRCLE_CENTRAL, PitchMarking.MIDDLE_LINE]
    fit = S.solve(evidence(truth, names=names), S.FitConfig(), previous=truth)
    assert fit.matrix is None
    assert fit.reason == "undetermined"


def test_symmetric_evidence_solves_from_templates_and_the_mirror_is_refused():
    """The circle, halfway line and a touchline fit the true view and its mirror image; only the true one keeps the orientation."""
    truth = VIEWS["centre"]
    ev = evidence(truth, names=SYMMETRIC)
    mirrored = np.array([[-1.0, 0, 105], [0, 1, 0], [0, 0, 1]]) @ truth
    at = np.array([[960.0, 900.0, 1.0]])
    assert kernels.orientation(truth, at) > 0 > kernels.orientation(mirrored, at)
    fit = S.solve(ev, S.FitConfig())  # no previous matrix: the templates
    assert fit.matrix is not None, fit.reason
    assert fit.tried_templates
    assert pitch_error(fit.matrix, truth) < 1e-2
    with_previous = S.solve(ev, S.FitConfig(), previous=mirrored)
    assert (
        with_previous.matrix is None or pitch_error(with_previous.matrix, truth) < 1e-2
    )


def test_templates_only_without_a_previous_matrix(monkeypatch):
    truth = VIEWS["centre"]
    ev = evidence(truth, names=SYMMETRIC)
    calls = []
    original = S.template_starts
    monkeypatch.setattr(
        S, "template_starts", lambda prob: calls.append(1) or original(prob)
    )
    stale = np.array([[1.0, 0, 60.0], [0, 1, 0], [0, 0, 1]]) @ truth
    fit = S.solve(ev, S.FitConfig(), previous=stale)
    assert not calls and not fit.tried_templates
    S.solve(ev, S.FitConfig(), templates=False)
    assert not calls
    S.solve(ev, S.FitConfig())
    assert calls


def test_template_starts_are_at_least_10_m_apart():
    ev = evidence(VIEWS["centre"], names=SYMMETRIC)
    prob = S._Problem(ev, S.FitConfig(template_top=3))
    starts = S.template_starts(prob)
    assert len(starts) == 3
    px = np.column_stack([S.lower_frame(SIZE), np.ones(20)])
    views = []
    for _, hn in starts:
        p = px @ S.to_pixels(hn, prob.t_img).T
        views.append(p[:, :2] / p[:, 2:])
    for i in range(3):
        for j in range(i):
            assert np.nanmedian(np.linalg.norm(views[i] - views[j], axis=1)) > 10.0


def test_previous_start_is_refined_even_when_other_starts_rank_lower(monkeypatch):
    prob = S._Problem(evidence(camera()), S.FitConfig(refine_top=2))
    costs = iter([2.0, 0.0, 1.0])
    monkeypatch.setattr(prob, "cost", lambda hn: next(costs))
    starts = [(name, None) for name in ("lines", "mirrored", "other", "previous")]
    refined = [name for name, _ in S._to_refine(prob, starts)]
    assert refined == ["previous", "mirrored", "other"]


@pytest.mark.parametrize("view", VIEWS)
def test_closed_form_jacobian_matches_finite_differences(view):
    truth = VIEWS[view]
    problem = S._Problem(
        evidence(truth, noise_px=1.0, rng=np.random.default_rng(5)), S.FitConfig()
    )
    hn0 = S.to_normalised(truth, problem.t_img)
    delta = np.random.default_rng(6).normal(
        0, 1e-3, (8, 1)
    )  # away from the start, as inside the LM

    def residuals(d):
        return kernels.residuals(kernels.updated(hn0, d), problem.points)

    eps = 1e-7
    steps = [delta + eps * np.eye(8)[:, [i]] for i in range(8)]
    numeric = np.array([residuals(d) - residuals(delta) for d in steps]).T / eps
    closed = kernels.jacobian(hn0, kernels.updated(hn0, delta), problem.points)
    assert np.abs(closed - numeric).max() < 1e-4 * np.abs(numeric).max()


def test_the_compiled_solve_agrees_with_numpy_and_tells_a_singular_matrix():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(8, 8)), rng.normal(size=(8, 3))
    a[0, 0] = 0  # the first pivot is in another row
    x = b.copy()
    assert kernels._solve(a.copy(), x)
    np.testing.assert_allclose(x, np.linalg.solve(a, b), rtol=1e-10)
    a[:, 3] = 0
    assert not kernels._solve(a, b)


def test_the_uncertainty_is_the_spread_of_the_fit_under_noise():
    """The covariance's std (m) against the scatter of fits to 200 draws of the noise it assumes."""
    truth = VIEWS["left box"]
    config = S.FitConfig(sigma_px=0.5, loss_scale_px=50.0)  # as good as least squares
    scale = SIZE[0] / S.UNIT_WIDTH  # frame pixels per residual pixel
    at = np.column_stack([S.lower_frame(SIZE), np.ones(20)])
    positions = []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        fit = S.solve(evidence(truth, noise_px=0.5 * scale, rng=rng), config, truth)
        p = at @ fit.matrix.T
        positions.append(p[:, :2] / p[:, 2:])
    scatter = np.sqrt(np.var(positions, axis=0).sum(1))
    assert fit.uncertainty_m == pytest.approx(np.median(scatter), rel=0.2)


@pytest.mark.parametrize("name", ["best_refined", "template_costs"])
def test_the_compiled_fit_lets_other_threads_run(name):
    prob = S._Problem(evidence(camera(), noise_px=1.0), S.FitConfig())
    bank = S.template_bank(SIZE)
    compiled, args, repeats = {
        "best_refined": (
            kernels.best_refined,
            (prob.points, 30, S.T_PITCH_INV, prob.t_img),
            1,
        ),
        "template_costs": (
            kernels.template_costs,
            (prob.points, prob.bottom, 50.0),
            20,
        ),
    }[name]
    compiled(bank[:1], *args)  # compiled before the clock starts
    # over 0.1 s in one call
    bank = np.tile(bank, (repeats, 1, 1))
    worker = threading.Thread(target=compiled, args=(bank, *args))
    worker.start()
    turns = 0
    while worker.is_alive():
        turns += 1
        time.sleep(0.001)
    assert turns > 5  # with the GIL held this thread waits for the whole call


def test_a_video_never_compiles_a_function_twice():
    """A second array type (float32 or write-protected, say) would stop the video for seconds."""
    ev = evidence(VIEWS["left box"], noise_px=1.0)
    ev.pt_xy[::9] += 100  # gated out
    ev.pt_weight = ev.pt_weight.astype(np.float32)
    ev.pt_class.flags.writeable = False
    config = S.FitConfig(loss_scale_px=2, sigma_px=1, inlier_px=3)
    first = S.solve(ev, config)
    assert "gated" in first.start
    S.solve(ev, config, previous=np.asfortranarray(first.matrix))
    S.solve(evidence(VIEWS["centre"], names=SYMMETRIC), config)
    S.inlier_share(ev, config, first.matrix)
    called = ("best_refined", "checked", "distances", "residuals", "loss",
              "usable", "orientation", "template_costs")  # fmt: skip
    compiled = {n: len(getattr(kernels, n).signatures) for n in called}
    # 0 when it was only called from another compiled function
    assert max(compiled.values()) == 1, compiled


def test_numba_is_imported_by_the_first_fit_only():
    code = "import sys, tactifoot_vision.pitch; assert 'numba' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "broken",
    [
        "_CacheLocator.ensure_cache_path",  # no folder can be written
        "IndexDataCacheFile.save",  # it can, but the disk is full
        "IndexDataCacheFile.load",  # a damaged or unreadable file
    ],
)
def test_the_fit_compiles_where_its_cache_fails(broken, tmp_path):
    owner, method = broken.split(".")
    code = f"""
import numpy as np
from numba.core import caching

def refuse(*args):
    raise OSError("the cache fails")

caching.{owner}.{method} = refuse
from tactifoot_vision.pitch import _fit_kernels as kernels
assert np.array_equal(kernels.updated(np.eye(3), np.zeros((8, 1))), np.eye(3))
"""
    env = os.environ | {"NUMBA_CACHE_DIR": str(tmp_path)}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_the_compiled_code_gets_no_index_outside_its_arrays():
    """It does not check its indices, so this would read other memory."""
    truth, config = VIEWS["centre"], S.FitConfig()
    with pytest.raises(ValueError):
        S.solve(evidence(truth), config, previous=np.eye(2))
    unknown, short = evidence(truth), evidence(truth)
    unknown.pt_class[0] = NUM_MARKINGS
    short.pt_weight = short.pt_weight[1:]
    for ev in (unknown, short):
        with pytest.raises(ValueError):
            S.inlier_share(ev, config, truth)


def test_the_sign_of_the_noise_setting_does_not_open_the_uncertainty_guard():
    ev = evidence(VIEWS["centre"], noise_px=1.0)
    assert S.solve(ev, S.FitConfig(sigma_px=-100)).reason == "undetermined"


def test_view_without_evidence_gives_none():
    fit = S.solve(S.Evidence(SIZE), S.FitConfig())
    assert fit.matrix is None and fit.reason == "no evidence"


def test_select_points_keeps_the_probable_spread_points():
    xy = np.column_stack([np.arange(40.0), np.full(40, 5.0)])
    points = S.LinePoints(
        np.zeros(40, np.int64), xy, np.r_[np.full(30, 0.9), np.full(10, 0.1)]
    )
    ev = S.select_points(points, SIZE, min_prob=0.3, per_class=10)
    assert len(ev.pt_class) == 10
    assert (
        ev.pt_xy[:, 0].min() == 0 and ev.pt_xy[:, 0].max() == 29
    )  # spread over the kept ones, ends included
    assert np.all(ev.pt_weight == np.float32(0.9))
    with pytest.raises(ValueError):
        S.LinePoints(np.array([20]), np.zeros((1, 2)), np.ones(1))  # no such marking
