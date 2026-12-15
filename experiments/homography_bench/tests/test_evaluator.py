"""The evaluator self-test of METRICS.md and the failed-frame rules, on a synthetic clip (no data needed)."""

import numpy as np
import pytest

from conftest import SIZE, gsr_from, track
from hbench import aggregate, data, lines, metrics

SHIFT = np.array([[1, 0, 1.5], [0, 1, 0], [0, 0, 1.0]])  # 1.5 m along the pitch
MIRROR = np.array(
    [[-1, 0, 105.0], [0, -1, 68.0], [0, 0, 1.0]]
)  # through the centre spot


def scores(clip, matrices):
    """Metric values of a track; MIN_FRAMES lowered to the synthetic clip's length."""
    truth = metrics.clip_truth(clip)
    t = track(matrices)
    values, detail = metrics.score_clip(truth, t, np.ones(clip.n, bool), None)
    values |= metrics.summarise_lines(
        metrics.line_scores(clip, t, np.flatnonzero(truth.line_frames))
    )
    return values, detail


@pytest.fixture(autouse=True)
def few_frames(monkeypatch):
    monkeypatch.setattr(metrics, "MIN_FRAMES", 1)


def test_truth_scores_zero_error_and_full_accuracy(synthetic_gsr, synthetic_matrices):
    v, _ = scores(synthetic_gsr, synthetic_matrices)
    for key in ("A3_p90", "A4_capped_mean", "A5_point_tail", "A6_penalty_p90", "B2_median_px", "D1_p95",
                "D1_median", "A3b_feet_p90", "A3b_grid_p90"):  # fmt: skip
        assert v[key] == pytest.approx(0, abs=1e-6), key
    for key in (
        "A1_success@0.5",
        "A1_success@5",
        "A2_auc5",
        "A9_iou",
        "B1_acc@5",
        "C1_availability",
        "C1c_valid",
    ):
        assert v[key] == pytest.approx(1, abs=1e-9), key
    assert v["D1_coverage"] == 1


def test_known_offset_scores_that_offset(synthetic_gsr, synthetic_matrices):
    v, _ = scores(synthetic_gsr, [SHIFT @ m for m in synthetic_matrices])
    for key in (
        "A3_p90",
        "A4_capped_mean",
        "A3b_feet_median",
        "A3b_grid_median",
        "A5_point_tail",
        "A6_penalty_p90",
    ):
        assert v[key] == pytest.approx(1.5, abs=1e-6), key
    assert v["A7_bias_x"] == pytest.approx(1.5, abs=1e-6)
    assert v["A7_bias_y"] == pytest.approx(0, abs=1e-6)
    assert v["A2_auc5"] == pytest.approx(1 - 1.5 / 5)
    assert v["A1_success@1"] == 0 and v["A1_success@2"] == 1
    assert v["D1_p95"] == pytest.approx(
        0, abs=1e-6
    )  # a constant offset does not jitter


def test_mirrored_matrix_scores_zero_on_lines(synthetic_gsr, synthetic_matrices):
    v, _ = scores(synthetic_gsr, [MIRROR @ m for m in synthetic_matrices])
    assert v["B1_acc@5"] == 0
    assert v["B1_acc@20"] == 0


def test_missing_matrix_is_a_failed_frame_everywhere(synthetic_gsr, synthetic_matrices):
    matrices = list(synthetic_matrices)
    matrices[5] = None
    v, detail = scores(synthetic_gsr, matrices)
    n = synthetic_gsr.n
    assert v["C1_availability"] == pytest.approx((n - 1) / n)
    assert v["C1c_valid"] == pytest.approx((n - 1) / n)
    assert v["A1_success@5"] == pytest.approx((n - 1) / n)
    assert v["A2_auc5"] == pytest.approx((n - 1) / n)
    assert v["A4_capped_mean"] == pytest.approx(10 / n)
    assert v["A5_point_tail"] == pytest.approx(10 / n)
    assert v["A9_iou"] == pytest.approx((n - 1) / n)
    assert v["B1_acc@5"] == pytest.approx((n - 1) / n)
    assert v["C4_longest_outage_s"] == pytest.approx(1 / 25)
    # the three triples through frame 5 have no jitter value
    assert v["D1_coverage"] == pytest.approx((n - 2 - 3) / (n - 2))
    assert detail["failed"].sum() == 1


@pytest.mark.parametrize("bad", [np.zeros((3, 3)), np.full((3, 3), np.inf)])
def test_singular_or_non_finite_matrix_fails(synthetic_gsr, synthetic_matrices, bad):
    matrices = list(synthetic_matrices)
    matrices[0] = bad
    v, _ = scores(synthetic_gsr, matrices)
    assert v["C1c_valid"] == pytest.approx((synthetic_gsr.n - 1) / synthetic_gsr.n)
    assert v["A3_p90"] >= 0


def test_point_beyond_horizon_fails_the_frame(synthetic_gsr, synthetic_matrices):
    matrices = list(synthetic_matrices)
    # turn the view upside down about a horizontal line through the frame: the
    # lower people now sit beyond the horizon of this matrix
    flip = np.array([[1, 0, 0], [0, 1, 0], [0, -1 / 300.0, 1.0]])
    matrices[3] = matrices[3] @ flip
    v, _ = scores(synthetic_gsr, matrices)
    n = synthetic_gsr.n
    assert v["C1_availability"] == 1
    assert v["C1c_valid"] == pytest.approx((n - 1) / n)
    assert v["C3_beyond_horizon"] == pytest.approx(1 / n)


def test_p90_counts_failed_frames_as_ten_metres(synthetic_gsr, synthetic_matrices):
    matrices = [None if t < 3 else m for t, m in enumerate(synthetic_matrices)]
    v, _ = scores(synthetic_gsr, matrices)
    assert v["A3_p90"] == pytest.approx(10.0)
    assert v["A3b_feet_p90"] == pytest.approx(0, abs=1e-6)


def test_conditional_numbers_need_fifty_frames(
    monkeypatch, synthetic_gsr, synthetic_matrices
):
    monkeypatch.setattr(metrics, "MIN_FRAMES", 50)
    v, _ = scores(synthetic_gsr, synthetic_matrices)
    assert v["A3b_feet_median"] == 10.0


def test_jitter_against_camera_is_zero_for_a_smooth_pan_and_counts_noise():
    from conftest import pan

    matrices = [pan(t) for t in range(10)]
    clip = gsr_from(matrices)
    noisy = list(matrices)
    noisy[4] = np.array([[1, 0, 0.5], [0, 1, 0], [0, 0, 1.0]]) @ noisy[4]
    v, _ = scores(clip, noisy)
    # 8 triples: the one centred on frame 4 moves 2 x 0.5 m, its two neighbours 0.5 m, the rest 0
    assert v["D1_median"] == pytest.approx(0, abs=1e-6)
    assert v["D1_p95"] == pytest.approx(1.0, abs=1e-6)
    assert v["D1b_p95"] == pytest.approx(
        1.0, abs=1e-6
    )  # a steady pan has no second difference


def test_failed_frames_have_no_speed(synthetic_gsr, synthetic_matrices):
    v, _ = scores(synthetic_gsr, synthetic_matrices)
    assert v["F1_speed_mae"] == pytest.approx(0, abs=1e-9)
    assert v["F1b_coverage"] == 1
    matrices = [None if t == 6 else m for t, m in enumerate(synthetic_matrices)]
    v2, _ = scores(synthetic_gsr, matrices)
    assert v2["F1b_coverage"] < 1


def test_bootstrap_is_deterministic():
    values = np.random.default_rng(3).normal(size=40)
    a = aggregate.mean_with_interval(values)
    b = aggregate.mean_with_interval(values)
    assert a == b
    assert np.array_equal(aggregate.draws(40), aggregate.draws(40))
    assert a["low"] < a["value"] < a["high"]


def test_view_mean_is_the_mean_of_views():
    values = np.array([1.0, 1.0, 0.0, 0.5])
    views = np.array(["4", "4", "5-6", "7+"])
    out = aggregate.view_mean(values, views)
    assert out["mean"]["value"] == pytest.approx((1 + 0 + 0.5) / 3)
    assert out["worst"]["value"] == 0


def test_failed_frame_scores_zero_line_accuracy():
    labelled = {
        "Side line top": np.array([[0.1, 0.2], [0.9, 0.2]]),
        "Middle line": np.array([[0.5, 0.2], [0.5, 0.9]]),
    }
    s = lines.score_frame(None, labelled, SIZE)
    assert s.accuracy.tolist() == [0, 0, 0]
    assert s.fn.tolist() == [2, 2, 2]


def test_lines_truth_frames_need_four_classes_in_two_directions():
    four_x = dict.fromkeys(
        [
            "Side line top",
            "Side line bottom",
            "Big rect. left top",
            "Big rect. left bottom",
        ],
        np.zeros((2, 2)),
    )
    assert not lines.determined(four_x)
    assert lines.determined({**four_x, "Middle line": np.zeros((2, 2))})
    assert lines.determined(
        {
            "Side line top": 0,
            "Middle line": 0,
            "Circle central": 0,
            "Big rect. left main": 0,
        }
    )


def test_key_frames_are_where_lines_stop_moving_linearly():
    n = 9
    frames = []
    for t in range(n):
        x = 0.1 + 0.01 * min(t, 4) + 0.03 * max(0, t - 4)  # drawn at 0, 4 and 8
        frames.append({"Middle line": np.array([[x, 0.2], [x, 0.8]])})
    key = data.key_frames(frames, np.ones(n, bool))
    assert np.flatnonzero(key).tolist() == [0, 4, 8]


def test_camera_fit_recovers_the_matrix(synthetic_matrices):
    from hbench import geometry

    m = synthetic_matrices[0]
    pitch = np.array(
        [[x, y] for x in (3, 9, 15, 21, 27) for y in (15, 30, 45) for _ in range(3)],
        float,
    )
    pitch += np.tile([[0, 0], [0.4, 0], [0.8, 0]], (15, 1))
    px, _ = geometry.to_image(m, pitch, SIZE)
    fitted, residual = data.fit_camera(px, pitch, np.repeat(np.arange(15), 3))
    assert residual < 1e-3
    probe = np.array([[100.0, 200.0], [500.0, 300.0]])
    assert np.allclose(
        geometry.to_pitch(fitted, probe, SIZE)[0],
        geometry.to_pitch(m, probe, SIZE)[0],
        atol=1e-3,
    )


def test_goal_classes_are_left_out_whatever_their_spelling():
    assert data.off_plane("Goal left post left ")
    assert data.off_plane("Goal right crossbar")
    assert data.off_plane("Line unknown")
    assert not data.off_plane("Big rect. left main")


def test_a_matrix_mapping_the_frame_onto_a_line_is_singular(synthetic_matrices):
    from hbench import geometry

    m = synthetic_matrices[0].copy()
    assert geometry.usable(m)
    m[0] = 52.5 * m[2]  # every pixel to x = 52.5 m, as a fit to the halfway line alone
    assert not geometry.usable(m)
