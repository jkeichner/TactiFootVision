"""Probability metrics for a yes/no outcome, such as xG against goals, with bootstrap intervals."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.special import expit, logit

_INTERVAL = (2.5, 97.5)  # percentiles of the bootstrap draws: a 95% interval
_CLIP = 1e-6  # log-loss and logits of a probability of exactly 0 or 1 are infinite
_ECE_BINS = 10
_SINGULAR = 1e-12  # inverse condition number below which a fit is undetermined


def evaluate_probabilities(
    labels: ArrayLike,
    probabilities: ArrayLike,
    groups: ArrayLike | None = None,
    draws: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Score predicted probabilities against 0/1 labels: one row per metric, with a 95% interval.

    The rows, in order:

    * ``log_loss``: mean negative log-likelihood, with probabilities clipped
      to ``[1e-6, 1 - 1e-6]``.
    * ``brier``: mean squared difference between probability and label.
    * ``brier_skill_score``: ``1 - brier / reference``, where the reference
      is the Brier score of always predicting the mean label of the same
      shots (of the same draw, in the bootstrap). 0 is no better than that
      constant, 1 is perfect.
    * ``ece``: expected calibration error, the gap between mean probability
      and mean label in 10 equal-width bins over ``[0, 1]``, weighted by the
      shots in each.
    * ``auc``: area under the ROC curve; ties count half.
    * ``calibration_slope`` and ``calibration_intercept``: ``a`` and ``b`` of
      the unregularised logistic regression ``P(label) = sigmoid(a *
      logit(probability) + b)``, fitted together (clipped as for the
      log-loss). 1 and 0 are perfect; a slope under 1 means the
      probabilities are too extreme.

    A metric is NaN where it is undefined: with one class only, everything but
    ``log_loss``, ``brier`` and ``ece``; the calibration line also when the
    probabilities are all equal or those of the two classes do not overlap
    (sharing only a boundary value included), or overlap too little to fit.

    ``low`` and ``high`` come from a bootstrap that resamples whole groups
    with replacement ``draws`` times, over the draws where the metric is
    defined; the same ``seed`` gives the same intervals. Shots of one match
    are not independent, so pass the match of each shot as ``groups``: without
    it every shot is its own group and the intervals are too narrow. With a
    single group they are NaN, as resampling it has no spread.

    Args:
        labels: 0 or 1 (or booleans) per shot, 1 for a goal.
        probabilities: predicted probability of label 1 per shot.
        groups: group id of each shot, such as its match.

    Returns:
        A table indexed by metric with columns ``value``, ``low`` and ``high``.
    """
    y, (p,) = _checked(labels, probabilities)
    return _with_intervals(lambda w: _metrics(y, p, w), len(y), groups, draws, seed)


def compare_probabilities(
    labels: ArrayLike,
    first: ArrayLike,
    second: ArrayLike,
    groups: ArrayLike | None = None,
    draws: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """The metrics of ``first`` minus those of ``second`` on the same shots, with 95% intervals.

    Both models are scored on every bootstrap draw and the interval is of
    their difference, which varies far less than either score: overlapping
    intervals of two :func:`evaluate_probabilities` tables do not mean "no
    difference". A negative ``log_loss``, ``brier`` or ``ece`` and a positive
    ``brier_skill_score`` or ``auc`` favour ``first``; the calibration rows
    are plain differences, as neither sign is better. The arguments, the
    metrics, the bootstrap and the table are those of
    :func:`evaluate_probabilities`; a difference is NaN where either side is.
    """
    y, (p, q) = _checked(labels, first, second)
    return _with_intervals(
        lambda w: _metrics(y, p, w) - _metrics(y, q, w), len(y), groups, draws, seed
    )


_METRICS = (
    "log_loss",
    "brier",
    "brier_skill_score",
    "ece",
    "auc",
    "calibration_slope",
    "calibration_intercept",
)


def _metrics(y: np.ndarray, p: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``_METRICS`` of the shots, each counted ``weights`` times."""
    drawn = weights > 0
    y, p, w = y[drawn], p[drawn], weights[drawn]
    total, goals = w.sum(), w @ y
    clipped = np.clip(p, _CLIP, 1 - _CLIP)
    log_loss = -(w @ np.where(y == 1, np.log(clipped), np.log1p(-clipped))) / total
    brier = w @ (p - y) ** 2 / total
    bins = np.minimum((p * _ECE_BINS).astype(int), _ECE_BINS - 1)
    ece = np.abs(np.bincount(bins, w * (p - y))).sum() / total
    if goals in (0, total):
        return np.array([log_loss, brier, np.nan, ece, np.nan, np.nan, np.nan])
    rate = goals / total
    skill = 1 - brier / (rate * (1 - rate))
    slope, intercept = _calibration_line(y, logit(clipped), w)
    return np.array([log_loss, brier, skill, ece, _auc(y, p, w), slope, intercept])


def _auc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """Share of (label 1, label 0) pairs in which the label 1 has the higher probability."""
    _, rank = np.unique(p, return_inverse=True)
    ones, zeros = np.bincount(rank, w * y), np.bincount(rank, w * (1 - y))
    below = np.cumsum(zeros) - zeros
    return ones @ (below + zeros / 2) / (ones.sum() * zeros.sum())


def _calibration_line(
    y: np.ndarray, z: np.ndarray, w: np.ndarray
) -> tuple[float, float]:
    """Slope and intercept of the logistic regression of ``y`` on ``z``, by Newton's method.

    NaN when the classes do not overlap in ``z``: the likelihood then has no
    finite maximum (or, with every ``z`` equal, no single one). NaN too when
    they overlap by so little that floats cannot tell where the maximum is.
    """
    ones, zeros = z[y == 1], z[y == 0]
    if ones.min() >= zeros.max() or zeros.min() >= ones.max():
        return np.nan, np.nan
    centre, spread = z.mean(), z.std()
    design = np.column_stack([(z - centre) / spread, np.ones_like(z)])

    def loss(line: np.ndarray) -> float:
        eta = design @ line
        return w @ (np.logaddexp(0, eta) - y * eta)

    line = np.zeros(2)
    current = loss(line)
    for _ in range(100):
        fitted = expit(design @ line)
        gradient = design.T @ (w * (fitted - y))
        hessian = design.T @ (design * (w * fitted * (1 - fitted))[:, None])
        if np.linalg.det(hessian) <= _SINGULAR * np.trace(hessian) ** 2:
            return np.nan, np.nan
        step = np.linalg.solve(hessian, gradient)
        # A full step can overshoot when the classes barely overlap.
        while (updated := loss(line - step)) > current and np.abs(step).max() > 1e-9:
            step /= 2
        line, current = line - step, updated
        if np.abs(step).max() <= 1e-9:
            slope = line[0] / spread
            return slope, line[1] - slope * centre
    return np.nan, np.nan


def _with_intervals(
    statistic: Callable[[np.ndarray], np.ndarray],
    shots: int,
    groups: ArrayLike | None,
    draws: int,
    seed: int,
) -> pd.DataFrame:
    """``statistic`` of the shots' weights: all 1 for ``value``, resampled groups for the interval."""
    if draws < 1:
        raise ValueError(f"draws must be at least 1, got {draws}")
    group = np.arange(shots) if groups is None else pd.factorize(pd.Series(groups))[0]
    if group.shape != (shots,):
        raise ValueError(
            f"groups must hold one id per label ({shots}), got {len(group)}"
        )
    if (group < 0).any():
        raise ValueError("groups has missing ids; give every shot its group")
    count = group.max() + 1
    table = pd.DataFrame(
        {"value": statistic(np.ones(shots)), "low": np.nan, "high": np.nan},
        index=pd.Index(_METRICS, name="metric"),
    )
    if count == 1:
        return table
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        times_drawn = np.bincount(rng.integers(count, size=count), minlength=count)
        samples.append(statistic(times_drawn[group].astype(float)))
    for metric, values in zip(_METRICS, np.transpose(samples), strict=True):
        defined = values[~np.isnan(values)]
        if len(defined):
            table.loc[metric, ["low", "high"]] = np.percentile(defined, _INTERVAL)
    return table


def _checked(
    labels: ArrayLike, *probabilities: ArrayLike
) -> tuple[np.ndarray, list[np.ndarray]]:
    """The labels and each model's probabilities as float arrays, or a ``ValueError``."""
    y = np.asarray(labels, dtype=float)
    if y.ndim != 1 or not len(y):
        raise ValueError(f"labels must be a non-empty 1-D array, got shape {y.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    models = [np.asarray(p, dtype=float) for p in probabilities]
    for p in models:
        if p.shape != y.shape:
            raise ValueError(
                f"probabilities must hold one value per label ({len(y)}), "
                f"got shape {p.shape}"
            )
        if not ((p >= 0) & (p <= 1)).all():
            raise ValueError("probabilities must be in [0, 1], without NaN")
    return y, models
