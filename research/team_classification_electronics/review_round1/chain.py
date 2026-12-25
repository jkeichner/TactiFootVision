# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "numpy==2.1.1", "scipy==1.16.2", "scikit-learn==1.5.2", "pandas==2.3.3", "torch==2.6.0",
#   "opencv-python==4.12.0.88", "umap-learn==0.5.7", "numba==0.62.1", "pynndescent==0.5.13",
#   "pillow", "tqdm", "pyyaml", "torchvision==0.21.0", "transformers==4.57.0", "pyarrow",
# ]
# ///
"""Where the loss with detected boxes comes from (addendum of PROTOCOL.md): held-out A, one box set for all rows."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import score as S  # first: it limits the threads and adds the parent folder to the path
import numpy as np  # isort: skip
import pandas as pd


def key(frame, track):
    return frame * 100000 + track


def predictions(d, x):
    pred = S.kmeans(x)
    inverse, _, _, vote, mean = S.by_track(d, x, pred)
    return {"crop": pred, "vote": vote[inverse], "mean": S.kmeans(mean)[inverse]}


def one(job):
    _, clip, game = job
    f, d = S.load("detected", clip)
    g, a = S.load("test", clip)
    truth, annotated, _, total = S.matched(d, clip)
    out = []
    for name in ("clip_rgb@c0.2", "siglip_rgb@c0.2"):
        keep, x = S.prepared(S.configurations(f, "detected")[name])
        keep_a, xa = S.prepared(S.configurations(g, "test")[name])
        part, ref = {k: v[keep] for k, v in d.items()}, {k: v[keep_a] for k, v in a.items()}
        team, person = truth[keep], annotated[keep]
        row = dict(zip(key(ref["frame"], ref["track"]).tolist(), range(len(xa))))
        back = np.array([row.get(k, -1) for k in key(part["frame"], person).tolist()])
        both = (team >= 0) & (back >= 0)
        y, known = team[both], {k: v[both] for k, v in part.items()}
        reference = predictions(ref, xa)
        stages = {
            "annotated, all boxes": (ref["team"], reference),
            "annotated, detected players": (y, {k: v[back[both]] for k, v in reference.items()}),
            "detected boxes, annotated identities": (y, predictions(known | {"track": person[both]}, x[both])),
            "detected boxes, ByteTrack, teams only": (y, predictions(known, x[both])),
            "detector output": (y, {k: v[both] for k, v in predictions(part, x).items()}),
        }
        for stage, (t, by_unit) in stages.items():
            for unit, pred in by_unit.items():
                value = S.swap(t, pred)
                out.append({"config": f"{name}|{stage}", "unit": unit, "accuracy": value, "n": len(t)})
                if stage == "detector output":
                    value *= len(t) / total
                    out.append({"config": f"{name}|missed boxes wrong", "unit": unit, "accuracy": value, "n": total})
    return [{"split": "test", "game": game, "clip": clip, **r} for r in out]


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as pool:
        table = pd.DataFrame([row for rows in pool.map(one, S.games("detected")) for row in rows])
    table.to_csv(Path(os.environ["TF_OUT"]) / "per_clip_chain.csv", index=False)
    print(table.pivot_table(index="config", columns="unit", values="accuracy", sort=False).round(4).to_string())
