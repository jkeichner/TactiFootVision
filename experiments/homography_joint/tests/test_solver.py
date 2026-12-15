"""The joint solver (G) on synthetic cameras: exact recovery, noise, outliers, the weak cases, the mirror, the Jacobian."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2] / "homography_bench"),
]

from hjoint import classes as C  # noqa: E402
from hjoint import solver as S  # noqa: E402
from hjoint import synthetic as syn  # noqa: E402

SIZE = (1920, 1080)


def pitch_error(a: np.ndarray, b: np.ndarray, size=SIZE) -> float:
    """Largest distance (m) between two frame -> pitch matrices over the lower frame."""
    px = S.lower_frame(size)
    ph = np.column_stack([px, np.ones(len(px))])
    pa, pb = ph @ a.T, ph @ b.T
    return float(
        np.linalg.norm(pa[:, :2] / pa[:, 2:] - pb[:, :2] / pb[:, 2:], axis=1).max()
    )


VIEWS = {
    "centre": syn.camera(),
    "left box": syn.camera(target=(14.0, 34.0, 0.0), focal_px=2200),
    "right box rolled": syn.camera(target=(92.0, 30.0, 0.0), focal_px=1800, roll_deg=3),
    "wide": syn.camera(target=(40.0, 34.0, 0.0), focal_px=1100),
}


def test_classes_match_the_benchmark():
    from hbench import lines

    for name, poly in lines.POLYLINES.items():
        m = C.MARKINGS[C.INDEX[name]]
        h = np.column_stack([poly, np.ones(len(poly))])
        if m.kind == "line":
            assert np.abs(h @ m.line).max() < 1e-6, name
        else:
            assert np.abs(np.hypot(*(poly - m.centre).T) - m.radius).max() < 1e-6, name
    assert set(lines.POLYLINES) == set(C.NAMES)
    assert all(C.NAMES[C.FLIP[C.FLIP[i]]] == C.NAMES[i] for i in range(C.NUM_CLASSES))


@pytest.mark.parametrize("view", VIEWS)
def test_exact_recovery(view):
    truth = VIEWS[view]
    fit = S.solve(syn.evidence(truth), S.SolverConfig())
    assert fit.matrix is not None, fit.reason
    assert pitch_error(fit.matrix, truth) < 1e-3


@pytest.mark.parametrize("view", VIEWS)
def test_noise_gives_a_small_error_and_honest_uncertainty(view):
    truth = VIEWS[view]
    fit = S.solve(
        syn.evidence(truth, noise_px=1.5, rng=np.random.default_rng(1)),
        S.SolverConfig(),
    )
    assert fit.matrix is not None, fit.reason
    assert pitch_error(fit.matrix, truth) < 0.5
    assert fit.uncertainty_m < 0.5


def test_outliers_are_gated_out():
    truth = VIEWS["left box"]
    ev = syn.evidence(truth, noise_px=0.5, rng=np.random.default_rng(2))
    rng = np.random.default_rng(3)
    bad = rng.random(len(ev.pt_xy)) < 0.15  # moved anywhere in the frame
    ev.pt_xy[bad] = rng.random((bad.sum(), 2)) * SIZE
    fit = S.solve(ev, S.SolverConfig())
    assert fit.matrix is not None, fit.reason
    assert pitch_error(fit.matrix, truth) < 0.5
    assert "gated" in fit.start


def test_four_lines_two_directions_suffice():
    truth = VIEWS["left box"]
    names = [
        "Big rect. left top",
        "Big rect. left bottom",
        "Big rect. left main",
        "Small rect. left main",
    ]
    fit = S.solve(syn.evidence(truth, names=names), S.SolverConfig())
    assert fit.matrix is not None, fit.reason
    assert pitch_error(fit.matrix, truth) < 1e-3


def test_minimal_linear_system_four_lines_two_points_each():
    """Eight equations (four lines, two points each) determine the matrix exactly: the 8 x 9 system has rank 8."""
    truth = VIEWS["left box"]
    names = [
        "Big rect. left top",
        "Big rect. left bottom",
        "Big rect. left main",
        "Small rect. left main",
    ]
    ev = syn.evidence(truth, names=names, per_class=2)
    assert len(ev.pt_class) == 8
    prob = S._Problem(ev, S.SolverConfig())
    hn = S.line_start(ev, prob)
    assert hn is not None
    assert pitch_error(S.to_pixels(hn, prob.t_img), truth) < 1e-6


def test_parallel_lines_only_are_rejected():
    truth = VIEWS["left box"]
    names = ["Big rect. left main", "Small rect. left main", "Side line left"]
    assert S.solve(syn.evidence(truth, names=names), S.SolverConfig()).matrix is None


def test_circle_and_halfway_line_alone_are_undetermined():
    """A circle and a line through its centre leave one degree of freedom: no matrix, whatever the start."""
    truth = VIEWS["centre"]
    fit = S.solve(
        syn.evidence(truth, names=["Circle central", "Middle line"]),
        S.SolverConfig(),
        previous=truth,
    )
    assert fit.matrix is None
    assert fit.reason == "undetermined"


def test_circle_halfway_line_and_touchline_solve_from_templates_and_the_mirror_is_refused():
    """The symmetric set fits the true view and its mirror image; only the true one keeps the orientation."""
    truth = VIEWS["centre"]
    ev = syn.evidence(truth, names=["Circle central", "Middle line", "Side line top"])
    mirrored = np.array([[-1.0, 0, 105], [0, 1, 0], [0, 0, 1]]) @ truth
    assert S.orientation(truth, (960, 900)) > 0 > S.orientation(mirrored, (960, 900))
    fit = S.solve(ev, S.SolverConfig())  # no previous matrix: the templates
    assert fit.matrix is not None, fit.reason
    assert fit.tried_templates
    assert pitch_error(fit.matrix, truth) < 1e-2
    with_previous = S.solve(ev, S.SolverConfig(), previous=mirrored)
    assert (
        with_previous.matrix is None or pitch_error(with_previous.matrix, truth) < 1e-2
    )


def test_templates_only_without_a_previous_matrix(monkeypatch):
    truth = VIEWS["centre"]
    ev = syn.evidence(truth, names=["Circle central", "Middle line", "Side line top"])
    calls = []
    original = S.template_starts
    monkeypatch.setattr(
        S, "template_starts", lambda prob: calls.append(1) or original(prob)
    )
    far = (
        np.array([[1.0, 0, 60.0], [0, 1, 0], [0, 0, 1]]) @ truth
    )  # a stale previous matrix
    fit = S.solve(ev, S.SolverConfig(), previous=far)
    assert not calls and not fit.tried_templates
    S.solve(ev, S.SolverConfig(), templates=False)
    assert not calls
    S.solve(ev, S.SolverConfig())
    assert calls


def test_template_starts_are_at_least_10_m_apart():
    truth = VIEWS["centre"]
    ev = syn.evidence(truth, names=["Circle central", "Middle line", "Side line top"])
    prob = S._Problem(ev, S.SolverConfig(template_top=3))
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
    truth = syn.camera()
    prob = S._Problem(syn.evidence(truth), S.SolverConfig())
    hn = S.to_normalised(truth, prob.t_img)
    refined = []
    original = prob.refine
    monkeypatch.setattr(
        prob, "cost", lambda batch: np.array([0.0, 1.0, 2.0])[: len(batch)]
    )
    monkeypatch.setattr(prob, "refine", lambda h0: refined.append(h0) or original(h0))
    starts = [
        ("lines", hn),
        ("lines-mirrored", hn),
        ("other", hn),
        ("previous", hn * 2),
    ]
    S._best_refined(prob, starts, S.SolverConfig(), top=2)
    assert any(np.allclose(h, hn * 2) for h in refined)


@pytest.mark.parametrize("view", VIEWS)
def test_closed_form_jacobian_matches_finite_differences(view):
    truth = VIEWS[view]
    problem = S._Problem(
        syn.evidence(truth, noise_px=1.0, rng=np.random.default_rng(5)),
        S.SolverConfig(),
    )
    hn0 = S.to_normalised(truth, problem.t_img)
    delta = np.random.default_rng(6).normal(
        0, 1e-3, 8
    )  # away from the start, as inside the LM
    h = problem.matrix(hn0, delta)
    eps = 1e-7
    steps = problem.matrix(hn0, delta[None] + eps * np.eye(8))
    numeric = (problem.residuals_of(steps) - problem.residuals_of(h)[None]).T / eps
    closed = problem.jacobian(hn0, h)
    assert np.abs(closed - numeric).max() < 1e-4 * np.abs(numeric).max()


def test_view_without_evidence_gives_none():
    fit = S.solve(S.Evidence(SIZE), S.SolverConfig())
    assert fit.matrix is None and fit.reason == "no evidence"
