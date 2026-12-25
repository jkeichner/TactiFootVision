# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.1.1", "pandas==2.3.3", "scipy==1.16.2"]
# ///
"""Unadjusted intervals of the crop-width interventions. width_tests.py WIDTH.csv OUT.csv"""

import sys

import pandas as pd
import tests as T

PAIRS = (
    ("clip:c0.2", "clip:c0.3"),
    ("clip:c0.2", "clip:c0.4"),
    *((f"f{r}", f"clip:c{r}") for r in (0.2, 0.3, 0.4, 1.0)),
    *((f"l{r}", f"clip:c{r}") for r in (0.3, 0.4, 1.0)),
    *((f"{k}{r}", "clip:c0.2") for k in "fl" for r in (0.3, 0.4)),
    *((name, "clip:c0.2") for name in ("w0.2h0.3", "w0.3h0.2", "w0.2h0.4", "w0.4h0.2")),
)
table = pd.read_csv(sys.argv[1], dtype={"game": str})
wide = table.pivot_table(index=["game", "clip"], columns=["measure", "config"], values="value")
rows = []
for a, b in PAIRS:
    x, y = wide["accuracy"][a], wide["accuracy"][b]
    d = (x - y).round(12)
    low, high = T.interval(d, False)
    rows.append({"a": a, "b": b, "mean_a": x.mean(), "mean_b": y.mean(), "diff": d.mean(), "ci_low": low,
                 "ci_high": high, "wins": int((d > 0).sum()), "losses": int((d < 0).sum())})  # fmt: skip
out = pd.DataFrame(rows)
out.to_csv(sys.argv[2], index=False, float_format="%.6g")
print(out.round(3).to_string())
plain = [f"clip:c{r}" for r in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6, 1.0)]
print(wide.mean().unstack("config")[plain].round(3).to_string())
print((wide["accuracy"] < 0.6).sum().to_string())
print(wide["player_in_square"].mean().round(3).to_string())
print(wide["accuracy"].groupby("game").mean().T.round(3).to_string())
