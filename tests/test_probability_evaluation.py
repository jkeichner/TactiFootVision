"""Probability metrics and their group bootstrap (``tv.evaluation``)."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from tactifoot_vision.evaluation import compare_probabilities, evaluate_probabilities


def _shots(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Goals and the over-confident probabilities of a model, with ties."""
    rng = np.random.default_rng(seed)
    z = rng.normal(-1.5, 1.2, n)
    labels = rng.random(n) < 1 / (1 + np.exp(-z))
    return labels, np.round(1 / (1 + np.exp(-1.5 * z)), 2).clip(0.01, 0.99)


def test_metrics_agree_with_scikit_learn():
    labels, p = _shots()
    value = evaluate_probabilities(labels, p, draws=1)["value"]
    logits = np.log(p / (1 - p))
    line = LogisticRegression(C=np.inf, tol=1e-10).fit(logits[:, None], labels)
    brier = brier_score_loss(labels, p)
    constant = brier_score_loss(labels, np.full(len(p), labels.mean()))
    expected = {
        "log_loss": log_loss(labels, p),
        "brier": brier,
        "brier_skill_score": 1 - brier / constant,
        "auc": roc_auc_score(labels, p),
        "calibration_slope": line.coef_[0, 0],
        "calibration_intercept": line.intercept_[0],
    }
    assert value[list(expected)].to_dict() == pytest.approx(expected, abs=1e-6)


def test_metrics_by_hand():
    # Bins [0.2, 0.3): mean 0.25, half goals; [0.7, 0.8): 0.75, half goals;
    # [0.9, 1]: 1.0, a goal. ECE = (2 * 0.25 + 2 * 0.25 + 0) / 5.
    table = evaluate_probabilities([0, 1, 0, 1, 1], [0.25, 0.25, 0.75, 0.75, 1.0])
    value = table["value"]
    assert value["ece"] == pytest.approx(0.2)
    # Squared errors 1/16, 9/16, 9/16, 1/16, 0; the constant 3/5 scores 6/25.
    assert value["brier"] == pytest.approx(0.25)
    assert value["brier_skill_score"] == pytest.approx(1 - 0.25 / 0.24)
    # Of the 6 goal/miss pairs, 3 are won, 2 tied and 1 lost.
    assert value["auc"] == pytest.approx(4 / 6)


def test_a_certain_and_wrong_probability_has_a_finite_log_loss():
    value = evaluate_probabilities([1, 0], [0.0, 0.0], draws=1)["value"]
    assert value["log_loss"] == pytest.approx(-np.log(1e-6) / 2, abs=1e-5)


@pytest.mark.parametrize("label", [0, 1])
def test_one_class_leaves_the_metrics_that_need_two_undefined(label):
    table = evaluate_probabilities([label] * 4, [0.1, 0.2, 0.3, 0.4], draws=50)
    undefined = [
        "brier_skill_score",
        "auc",
        "calibration_slope",
        "calibration_intercept",
    ]
    assert table.loc[undefined].isna().all(axis=None)
    assert table.drop(undefined).notna().all(axis=None)


@pytest.mark.parametrize(
    "p", [[0.1, 0.2, 0.8, 0.9], [0.9, 0.8, 0.2, 0.1], [0.3, 0.3, 0.3, 0.3]]
)
def test_no_calibration_line_for_separated_classes_or_a_constant(p):
    value = evaluate_probabilities([0, 0, 1, 1], p, draws=1)["value"]
    assert value[["calibration_slope", "calibration_intercept"]].isna().all()
    assert np.isfinite(value["auc"])


def test_the_calibration_line_holds_when_the_classes_barely_overlap():
    labels = np.repeat([0, 1], 200)
    p = np.concatenate([np.linspace(1e-6, 0.5, 200), np.linspace(0.499, 1, 200)])
    value = evaluate_probabilities(labels, p, draws=1)["value"]
    clipped = p.clip(1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped))
    fitted = expit(value["calibration_slope"] * logits + value["calibration_intercept"])
    # The optimum of the likelihood: residuals orthogonal to 1 and to the logits.
    assert (labels - fitted).sum() == pytest.approx(0, abs=1e-6)
    assert (labels - fitted) @ logits == pytest.approx(0, abs=1e-6)


def test_an_overlap_too_small_to_fit_has_no_calibration_line():
    # One far probability and a cluster that overlaps by about 1e-9: the slope
    # of the maximum, about 1e9, is lost in rounding.
    close = 0.5 + np.arange(4) * 1e-9
    for step in (1, 0.316, 1e-2):
        p = [0.01, *(0.5 + (close - 0.5) * step)]
        value = evaluate_probabilities([0, 0, 1, 0, 1], p, draws=20)["value"]
        assert value[["calibration_slope", "calibration_intercept"]].isna().all()


def test_a_draw_that_cannot_be_fitted_does_not_stop_the_bootstrap():
    p = np.array([1] + [0.1] * 3 + [0.10000001] * 3 + [0.3], dtype=np.float32)
    table = evaluate_probabilities([1, 0, 0, 1, 0, 1, 1, 0], p, draws=10)
    assert table["value"].notna().all()


def test_groups_may_be_pairs():
    labels, p = _shots(40)
    pairs = [(match, half) for match in range(10) for half in (1, 2) for _ in range(2)]
    expected = evaluate_probabilities(labels, p, np.repeat(np.arange(20), 2), draws=20)
    for groups in (pairs, pd.MultiIndex.from_tuples(pairs)):
        table = evaluate_probabilities(labels, p, groups, draws=20)
        pd.testing.assert_frame_equal(table, expected)


def test_a_draw_scores_the_shots_of_the_groups_it_drew_as_often_as_drawn():
    labels, p = _shots(60)
    groups = np.repeat(["a", "b", "c"], [10, 20, 30])
    table = evaluate_probabilities(labels, p, groups, draws=1, seed=4)
    drawn = np.random.default_rng(4).integers(3, size=3)
    assert len(set(drawn)) < 3  # a group is repeated
    rows = np.concatenate([np.flatnonzero(groups == "abc"[g]) for g in drawn])
    resampled = evaluate_probabilities(labels[rows], p[rows], draws=1)["value"]
    # One draw: both ends of the interval are its value.
    np.testing.assert_allclose(table["low"], resampled, atol=1e-8)
    np.testing.assert_allclose(table["high"], resampled, atol=1e-8)


def test_the_bootstrap_is_reproducible_for_a_seed():
    labels, p = _shots()
    groups = np.arange(len(p)) // 10
    first, again, other = (
        evaluate_probabilities(labels, p, groups, draws=100, seed=seed)
        for seed in (1, 1, 2)
    )
    pd.testing.assert_frame_equal(first, again)
    assert (first["value"] == other["value"]).all()
    assert (first["low"] != other["low"]).any()


def test_correlated_matches_widen_the_intervals():
    # The shots of a match share its outcome and most of its probability: 40
    # independent facts, not 400.
    rng = np.random.default_rng(0)
    matches = np.repeat(np.arange(40), 10)
    labels = (rng.random(40) < 0.4)[matches]
    p = 0.4 + rng.normal(0, 0.1, 40)[matches] + rng.normal(0, 0.02, 400)
    by_match = evaluate_probabilities(labels, p, matches, draws=500)
    by_shot = evaluate_probabilities(labels, p, draws=500)
    width = (by_match["high"] - by_match["low"]) / (by_shot["high"] - by_shot["low"])
    assert (width[["log_loss", "brier", "auc"]] > 1.5).all()


def test_a_single_group_has_no_interval():
    labels, p = _shots()
    table = evaluate_probabilities(labels, p, ["cup final"] * len(p))
    assert table["value"].notna().all()
    assert table[["low", "high"]].isna().all(axis=None)


def test_a_model_does_not_differ_from_itself():
    labels, p = _shots()
    table = compare_probabilities(labels, p, p, np.arange(len(p)) // 10, draws=100)
    assert (table == 0).all(axis=None)


def test_the_paired_difference():
    labels, p = _shots()
    worse = np.random.default_rng(1).permutation(p)
    groups = np.arange(len(p)) // 10
    table = compare_probabilities(labels, p, worse, groups, draws=300)
    first, second = (
        evaluate_probabilities(labels, x, groups, draws=300) for x in (p, worse)
    )
    np.testing.assert_allclose(table["value"], first["value"] - second["value"])
    assert table.loc["log_loss", "high"] < 0 < table.loc["auc", "low"]
    # A near copy of a model: the pairing removes the variation they share.
    near = compare_probabilities(labels, p, p * 0.98, groups, draws=300)
    width = near["high"] - near["low"]
    assert width["brier"] < 0.2 * (first["high"] - first["low"])["brier"]


@pytest.mark.parametrize(
    ("labels", "p", "options", "message"),
    [
        ([], [], {}, "non-empty"),
        ([0, 2], [0.1, 0.2], {}, "0 or 1"),
        ([0, 1], [0.1], {}, "one value per label"),
        ([0, 1], [0.1, 1.2], {}, r"in \[0, 1\]"),
        ([0, 1], [0.1, np.nan], {}, "without NaN"),
        ([0, 1], [0.1, 0.2], {"groups": ["a"]}, "one id per label"),
        ([0, 1], [0.1, 0.2], {"groups": ["a", None]}, "missing ids"),
        ([0, 1], [0.1, 0.2], {"groups": ["a", np.nan]}, "missing ids"),
        ([0, 1], [0.1, 0.2], {"groups": np.zeros((2, 2))}, "1-dimensional"),
        ([0, 1], [0.1, 0.2], {"draws": 0}, "draws"),
    ],
)
def test_bad_input_is_refused(labels, p, options, message):
    with pytest.raises(ValueError, match=message):
        evaluate_probabilities(labels, p, **options)
