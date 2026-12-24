# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.1.1", "pandas==2.3.3", "scikit-learn==1.5.2"]
# ///
"""Post hoc, not in frozen.json: does k-means split a clip by lighting instead of by team?

`light`: agreement of the split with a two-means split of the shirt lightness (L of the mean Lab color on the torso).
`lab_ab@...`: the mean Lab color without L.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

FEATURES = Path("/home/kuba/tactifoot_team_review_r1/features")
GSR = Path("/home/kuba/projects/tactifoot_vision/data/SoccerNetGS/valid")


def split2(x):
    return KMeans(2, n_init=10, random_state=0).fit_predict(x)


def agree(a, b):
    v = float(np.mean(a == b))
    return max(v, 1 - v)


def clip(path):
    f, rows = np.load(path), []
    team, light = f["meta"][:, 2], f["lab/pose"][:, :1]
    todo = {
        "lab@pose": f["lab/pose"],
        "lab_ab@pose": f["lab/pose"][:, 1:],
        "lab_ab@c0.2": f["lab/c0.2"][:, 1:],
        "hist@sam2": f["hist32/sam2"],
        "siglip@c0.2": f["siglip/c0.2"],
        "clip@c0.2": f["clip/c0.2"],
    }
    game = path.stem
    if path.parent.name == "valid":
        game = json.loads((GSR / path.stem / "Labels-GameState.json").read_text())["info"]["game_id"]
    for name, x in todo.items():
        keep = np.isfinite(x).all(1) & np.isfinite(light).all(1)
        pred, bright = split2(x[keep]), split2(light[keep])
        rows.append(
            {
                "split": path.parent.name,
                "game": str(game),
                "clip": path.stem,
                "config": name,
                "team": agree(pred, team[keep]),
                "light": agree(pred, bright),
                "light_team": agree(bright, team[keep]),
                "light_sd": float(light[keep].std()),
            }
        )
    return rows


if __name__ == "__main__":
    paths = [p for s in ("train", "test", "valid", "v3") for p in sorted((FEATURES / s).glob("[!.]*.npz"))]
    with ProcessPoolExecutor(6) as pool:
        table = pd.DataFrame([r for rows in pool.map(clip, paths) for r in rows])
    table.to_csv(Path(os.environ.get("TF_OUT", ".")) / "light.csv", index=False)
    print(table.pivot_table(index="config", columns="split", values="team").round(3).to_string())
    valid = table[table.split.eq("valid")]
    print(valid.pivot_table(index="config", columns="game", values=["team", "light"]).round(3).to_string())
    print(valid.groupby("game")[["light_team", "light_sd"]].mean().round(3).to_string())
