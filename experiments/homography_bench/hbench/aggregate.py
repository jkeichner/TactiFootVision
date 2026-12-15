"""Aggregation over clips (or SN-Calib images) and the bootstrap intervals of METRICS.md."""

import numpy as np

DRAWS, SEED = 2000, 0


def draws(n: int, count: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """``(count, n)`` resampled positions: the same for every metric and for both sides of a paired difference."""
    return np.random.default_rng(seed).integers(0, n, (count, n))


def interval(samples: np.ndarray) -> tuple[float, float]:
    samples = samples[np.isfinite(samples)]
    if not len(samples):
        return (np.nan, np.nan)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def mean_with_interval(values: np.ndarray, idx: np.ndarray | None = None) -> dict:
    """Mean over units (NaN units left out) and its bootstrap interval over units."""
    values = np.asarray(values, float)
    idx = draws(len(values)) if idx is None else idx
    with np.errstate(invalid="ignore"), _quiet():
        boot = np.nanmean(values[idx], axis=1)
        point = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
    low, high = interval(boot)
    return {"value": point, "low": low, "high": high}


def view_mean(
    values: np.ndarray, views: np.ndarray, idx: np.ndarray | None = None
) -> dict:
    """H1: mean per view, the mean of the views and the worst view, each with its interval over images."""
    values = np.asarray(values, float)
    idx = draws(len(values)) if idx is None else idx
    names = sorted(set(views))
    per_view, boot = {}, []
    for v in names:
        mask = ((views == v) & np.isfinite(values)).astype(float)
        sums = (np.nan_to_num(values) * mask)[idx].sum(1)
        counts = mask[idx].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            b = sums / counts
        boot.append(b)
        point = float(np.nanmean(values[views == v]))
        per_view[v] = {
            "value": point,
            "low": interval(b)[0],
            "high": interval(b)[1],
            "images": int((views == v).sum()),
        }
    boot = np.array(boot)
    points = np.array([per_view[v]["value"] for v in names])
    mean_b, worst_b = boot.mean(0), boot.min(0)
    return {
        "views": per_view,
        "mean": {
            "value": float(points.mean()),
            **dict(zip(("low", "high"), interval(mean_b), strict=True)),
        },
        "worst": {
            "value": float(points.min()),
            **dict(zip(("low", "high"), interval(worst_b), strict=True)),
        },
        "_boot_mean": mean_b,
        "_boot_worst": worst_b,
    }


class _quiet:
    def __enter__(self):
        import warnings

        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc):
        self._w.__exit__(*exc)
