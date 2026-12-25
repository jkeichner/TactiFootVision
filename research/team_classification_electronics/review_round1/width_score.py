# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "numpy==2.1.1", "scipy==1.16.2", "scikit-learn==1.5.2", "pandas==2.3.3", "torch==2.6.0",
#   "opencv-python==4.12.0.88", "umap-learn==0.5.7", "numba==0.62.1", "pynndescent==0.5.13",
#   "pillow", "tqdm", "pyyaml", "torchvision==0.21.0", "transformers==4.57.0", "pyarrow",
# ]
# ///
"""Scores and diagnostics of the crop-width interventions (addendum of PROTOCOL.md)."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import score as S  # first: it limits the threads and adds the parent folder to the path
import numpy as np  # isort: skip
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_mutual_info_score as ami
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SQUARE = (0.2, 0.25, 0.3, 0.4, 0.6, 1.0)


def inertia(x, label):
    return float(sum(((x[label == k] - x[label == k].mean(0)) ** 2).sum() for k in (0, 1)))


def one(job):
    _, clip, game = job
    f, d = S.load("train", clip)
    with np.load(S.FEATURES / "train_width" / f"{clip}.npz") as z:
        extra = {k: z[k] for k in z.files}
    at = dict(zip((d["frame"] * 100000 + d["track"]).tolist(), range(len(d["frame"]))))
    rows = np.array([at[k] for k in (extra["meta"][:, 0] * 100000 + extra["meta"][:, 1]).tolist()])
    part = {k: v[rows] for k, v in d.items()}
    y, track, height = part["team"], part["track"], part["y2"] - part["y1"]
    todo = {k: v for k, v in extra.items() if k not in ("meta", "square")}
    for model in ("clip", "siglip"):
        for r in (0.1, 0.15, 0.2, 0.25):
            todo[f"{model}:c{r}"] = np.concatenate([f[f"{model}/c{r}"], f[f"hist32/c{r}"]], axis=1)[rows]
        for r in (0.3, 0.4, 0.6, 1.0):
            todo[f"{model}:c{r}"] = S.cached(clip, model, r, d)[rows]
    seen = zip(SQUARE, extra["square"].mean(0))
    out = [{"config": f"c{r}", "measure": "player_in_square", "value": v} for r, v in seen]
    for name, x in todo.items():
        keep = np.isfinite(x).all(1)
        x, t, g = x[keep].astype(np.float32), y[keep], track[keep]
        model = KMeans(2, n_init=10, random_state=0).fit(x)
        start = np.stack([x[t == k].mean(0) for k in (0, 1)])
        guided = KMeans(2, init=start, n_init=1).fit(x)
        right = np.zeros(len(t), bool)
        for a, b in GroupKFold(5).split(x, t, g):
            probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=300)).fit(x[a], t[a])
            right[b] = probe.predict(x[b]) == t[b]
        tall = (height[keep] > np.median(height[keep])).astype(int)
        values = {
            "kept": keep.mean(),
            "accuracy": S.swap(t, model.labels_),
            "guided_accuracy": S.swap(t, guided.labels_),
            "guided_inertia": guided.inertia_ / model.inertia_,
            "team_inertia": inertia(x, t) / model.inertia_,
            "probe": right.mean(),
            "ami_team": ami(t, model.labels_),
            "ami_height": ami(tall, model.labels_),
            "ami_time": ami(part["frame"][keep] // 150, model.labels_),
            "ami_place": ami((part["x1"][keep] + part["x2"][keep]) // 1280, model.labels_),
        }
        out += [{"config": name, "measure": k, "value": float(v)} for k, v in values.items()]
    return [{"clip": clip, "game": game, **row} for row in out]


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as pool:
        table = pd.DataFrame([row for rows in pool.map(one, S.games("train")) for row in rows])
    table.to_csv(Path(os.environ["TF_OUT"]) / "width.csv", index=False)
    print(table.pivot_table(index="config", columns="measure", values="value").round(3).to_string())
