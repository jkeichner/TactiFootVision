# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.1.1", "pandas==2.3.3", "scipy==1.16.2"]
# ///
"""Agreement with the published scores, summary tables and the tests of frozen.json.

tests.py SCORES PUBLISHED_PER_CLIP: SCORES holds the per_clip_<split>.csv files of score.py; tables are written there.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RESAMPLES = 10_000
SAME = {
    "clip_rgb@c0.2": "baseline",
    "siglip_rgb@c0.2": "siglip_rgb",
    "resnet_rgb@c0.2": "resnet_rgb",
    "hist@c0.2": "hist_rgb",
    "std_hist@c0.2": "std_hist_rgb",
    "std_clip_rgb@c0.2": "std_baseline",
    "std_siglip_rgb@c0.2": "std_siglip_rgb",
    "clip@c0.2": "clip_only",
    "siglip@c0.2": "siglip_only",
    "clip_rgb@c1.0": "crop_1.0",
    "clip_rgb@sam2:black+black": "sam2",
    **{f"clip_rgb@c{r}": f"crop_{r}" for r in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)},
}


def holm(p):
    order, out, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def interval(d, by_match):
    """Percentile bootstrap: clips within match, or whole matches when each match gives one value."""
    rng, total = np.random.default_rng(0), np.zeros(RESAMPLES)
    # matches in numerical order, as in the published intervals
    order = sorted(d.index.unique(level="game"), key=lambda g: (len(g), g))
    parts = [d] if by_match else [d.xs(g, level="game", drop_level=False) for g in order]
    for part in parts:
        v = part.to_numpy()
        total += v[rng.integers(0, len(v), size=(RESAMPLES, len(v)))].sum(axis=1)
    return np.quantile(total / len(d), [0.025, 0.975])


def series(table, split, config, unit):
    s = table[table.split.eq(split) & table.config.eq(config) & table.unit.eq(unit)]
    if s.empty:
        raise ValueError(f"no scores: {split} {config} {unit}")
    s = s.set_index(["game", "clip"]).accuracy.sort_index()
    return s.groupby(level="game").mean() if split == "v3" else s


def compare(table, item, split):
    a = series(table, item.get("a_split", split), item["a"], item["a_unit"])
    b = series(table, item.get("b_split", split), item["b"], item["b_unit"])
    if not a.index.equals(b.index):
        raise ValueError(f"clips differ: {item}")
    d = (a - b).round(12)
    low, high = interval(d, split == "v3")
    return {
        "id": item["id"], "split": split, "a": item["a"], "a_unit": item["a_unit"], "b": item["b"],
        "b_unit": item["b_unit"], "n": len(d), "mean_a": a.mean(), "mean_b": b.mean(), "diff": d.mean(),
        "ci_low": low, "ci_high": high, "wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
        "losses": int((d < 0).sum()), "p": float(stats.wilcoxon(d).pvalue) if (d != 0).any() else 1.0,
    }  # fmt: skip


def main():
    folder, published = Path(sys.argv[1]), pd.read_csv(sys.argv[2], dtype={"game": str})
    table = pd.concat(
        [pd.read_csv(p, dtype={"game": str}) for p in sorted(folder.glob("per_clip_*.csv"))], ignore_index=True
    )
    if table.duplicated(["split", "clip", "config", "unit"]).any():
        raise ValueError("duplicate rows")
    old = published[published.seed.eq(0)].drop_duplicates(["split", "clip", "config", "unit"])
    new = table.assign(old=table.config.map(SAME)).dropna(subset="old")
    both = new.merge(old, left_on=["split", "clip", "old", "unit"], right_on=["split", "clip", "config", "unit"])
    both["gap"] = (both.accuracy_x - both.accuracy_y).abs()
    agreement = both.groupby(["split", "config_x", "unit"]).agg(
        clips=("gap", "size"), now=("accuracy_x", "mean"), published=("accuracy_y", "mean"), largest_gap=("gap", "max")
    )
    agreement.to_csv(folder / "agreement.csv", float_format="%.6f")
    crop = agreement[agreement.index.get_level_values("unit") == "crop"]
    print(crop.round(4).to_string())

    group = table.groupby(["split", "config", "unit"])
    summary = group.accuracy.agg(clips="size", mean="mean", sd="std", median="median", lowest="min")
    summary["pooled"] = group.apply(lambda g: np.average(g.accuracy, weights=g.n.clip(lower=1)), include_groups=False)
    summary.to_csv(folder / "summary.csv", float_format="%.6f")
    match = table.groupby(["split", "game", "config", "unit"]).accuracy.agg(clips="size", mean="mean", lowest="min")
    match.to_csv(folder / "per_match.csv", float_format="%.6f")

    frozen = HERE / "frozen.json"
    if not frozen.is_file():
        return
    plan, present, results = json.loads(frozen.read_text())["comparisons"], set(table.split), []
    for split in ("test", "valid", "v3"):
        rows = [
            compare(table, item, split)
            for item in plan
            if split in item["splits"] and {split, item.get("a_split", split), item.get("b_split", split)} <= present
        ]
        if rows:
            part = pd.DataFrame(rows)
            part["p_holm"] = holm(part.p.to_numpy())
            results.append(part)
    if results:
        tests = pd.concat(results)
        tests.to_csv(folder / "paired_tests.csv", index=False, float_format="%.6g")
        print(tests.round(4).to_string())


if __name__ == "__main__":
    main()
