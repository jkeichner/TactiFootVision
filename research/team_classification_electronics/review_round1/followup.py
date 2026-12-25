# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.1.1", "pandas==2.3.3", "scipy==1.16.2"]
# ///
"""Unadjusted intervals of the comparisons asked for by the co-author. followup.py SCORES [OUT.csv]"""

import sys
from pathlib import Path

import pandas as pd
import tests as T

CENTER, SIGLIP, MASK = "clip_rgb@c0.2", "siglip_rgb@c0.2", "clip_rgb@sam2:"
ANNOTATED = ("test", "valid")
PAIRS = [
    # id, a, unit, b, unit, splits
    *(
        (f"goalkeepers left out of the fit, {name}, {unit}", c, f"{unit}_refit", c, f"{unit}_outfield", s)
        for name, c in (("CLIP + RGB", CENTER), ("SigLIP + RGB", SIGLIP))
        for unit, s in (("crop", (*ANNOTATED, "v3")), ("mean", ANNOTATED))
    ),
    *(
        (f"scored on outfield players only, {name}, {unit}", c, f"{unit}_outfield", c, unit, s)
        for name, c in (("CLIP + RGB", CENTER), ("SigLIP + RGB", SIGLIP))
        for unit, s in (("crop", (*ANNOTATED, "v3")), ("mean", ANNOTATED), ("vote", ANNOTATED))
    ),
    *(
        (f"background left out of the histogram, {unit}", MASK + "black+fg", unit, MASK + "black+black", unit, s)
        for unit, s in (("crop", (*ANNOTATED, "v3")), ("mean", ANNOTATED), ("vote", ANNOTATED))
    ),
    (
        "the same, standardized CLIP + RGB, crop",
        "std_clip_rgb@sam2:black+fg", "crop", "std_clip_rgb@sam2:black+black", "crop", (*ANNOTATED, "v3"),
    ),
    ("the same, histogram alone, crop", "hist@sam2", "crop", "hist@sam2_black", "crop", (*ANNOTATED, "v3")),
    *(
        (f"{name} against {name} + RGB, {unit}", f"{low}@c0.2", unit, f"{low}_rgb@c0.2", unit, s)
        for name, low in (("CLIP", "clip"), ("SigLIP", "siglip"))
        for unit, s in (("crop", (*ANNOTATED, "v3")), ("vote", ANNOTATED), ("mean", ANNOTATED))
    ),
    *(
        (f"SigLIP + RGB against CLIP + RGB, {unit}", SIGLIP, unit, CENTER, unit, ("train", *ANNOTATED))
        for unit in ("crop", "vote", "mean")
    ),
]  # fmt: skip
CHAIN = (
    "annotated, detected players", "detected boxes, annotated identities", "detected boxes, ByteTrack, teams only",
    "detector output",
)  # fmt: skip


def main():
    folder = Path(sys.argv[1])
    files = [folder / f"per_clip_{s}.csv" for s in ("train", "test", "valid", "v3", "chain")]
    table = pd.concat([pd.read_csv(p, dtype={"game": str}) for p in files if p.is_file()], ignore_index=True)
    items = [dict(zip(("id", "a", "a_unit", "b", "b_unit", "splits"), p)) for p in PAIRS]
    if files[-1].is_file():
        for c in (CENTER, SIGLIP):
            for unit in ("crop", "vote", "mean"):
                for old, new in zip((*CHAIN, CHAIN[0]), (*CHAIN[1:], CHAIN[-1])):
                    if old != new:
                        name = f"{c}, {unit}: {new} against {old}"
                        a, b = f"{c}|{new}", f"{c}|{old}"
                        items.append({"id": name, "a": a, "a_unit": unit, "b": b, "b_unit": unit, "splits": ("test",)})
    out = pd.DataFrame([T.compare(table, item, split) for item in items for split in item["splits"]])
    for split in ("train", *ANNOTATED):  # does the order of the encoders depend on the aggregation?
        gap = {u: T.series(table, split, SIGLIP, u) - T.series(table, split, CENTER, u) for u in ("vote", "mean")}
        d = (gap["vote"] - gap["mean"]).round(12)
        low, high = T.interval(d, False)
        row = {"id": "encoder gap with voting minus with averaging", "split": split, "n": len(d), "diff": d.mean()}
        row |= {"ci_low": low, "ci_high": high, "wins": (d > 0).sum(), "ties": (d == 0).sum(), "losses": (d < 0).sum()}
        out.loc[len(out)] = row
    if len(sys.argv) > 2:
        out.to_csv(sys.argv[2], index=False, float_format="%.6g")
    view = out[["id", "split", "n", "mean_a", "mean_b", "wins", "ties", "losses"]].copy()
    for k in ("diff", "ci_low", "ci_high"):
        view[k] = (100 * out[k]).round(2)
    pd.set_option("display.width", 250)
    print(view.round(4).to_string())


if __name__ == "__main__":
    main()
