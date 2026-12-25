# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "numpy==2.1.1", "scipy==1.16.2", "scikit-learn==1.5.2", "pandas==2.3.3", "torch==2.6.0",
#   "opencv-python==4.12.0.88", "umap-learn==0.5.7", "numba==0.62.1", "pynndescent==0.5.13",
#   "pillow", "tqdm", "pyyaml", "torchvision==0.21.0", "transformers==4.57.0", "pyarrow",
# ]
# ///
"""Per-clip scores of the variants of PROTOCOL.md from the features of features.py.

Held-out splits are refused until frozen.json is in the commit that runs.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from analysis import gae, gmm, kmeans, l2, umap_fit, zscore  # noqa: E402

FEATURES = Path("/home/kuba/tactifoot_team_review_r1/features")
GSR = Path("/home/kuba/projects/tactifoot_vision/data/SoccerNetGS/valid")
CACHE = Path("/home/kuba/projects/tactifoot_vision/results/team_classification/raw/classification")
META = ("frame", "track", "team", "gk", "x1", "y1", "x2", "y2", "sam2_failed", "parse_failed", "pose_failed")
SHARES = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
HEIGHTS = (0.2, 0.3, 0.4, 0.6)


def configurations(f: dict, split: str) -> dict[str, np.ndarray]:
    """Feature matrix of every configuration, aligned to the boxes; NaN rows are dropped later."""

    def raw(embedding, histogram):
        return np.concatenate([f[embedding], f[f"hist32/{histogram}"]], axis=1)

    def std(embedding, histogram):
        return ("std", raw(embedding, histogram))

    out = {
        "clip_rgb@c0.2": raw("clip/c0.2", "c0.2"),
        "siglip_rgb@c0.2": raw("siglip/c0.2", "c0.2"),
        "hist@c0.2": f["hist32/c0.2"],
        "std_hist@c0.2": ("z", f["hist32/c0.2"]),
        "std_hist@sam2": ("z", f["hist32/sam2"]),
        "hist8@sam2": f["hist8/sam2"],
        "hist8@c0.2": f["hist8/c0.2"],
        "lab@c0.2": f["lab/c0.2"],
        "lab@sam2": f["lab/sam2"],
        "clip@c0.2": f["clip/c0.2"],
        "siglip@c0.2": f["siglip/c0.2"],
    }
    if split == "detected":
        return out
    out |= {
        "std_clip_rgb@c0.2": std("clip/c0.2", "c0.2"),
        "std_siglip_rgb@c0.2": std("siglip/c0.2", "c0.2"),
        "clip_rgb@c1.0": raw("clip/c1.0", "c1.0"),
        "std_hist@c1.0": ("z", f["hist32/c1.0"]),
        # black background: histogram and embedding input separately
        "hist@sam2": f["hist32/sam2"],
        "hist@sam2_black": f["hist32/sam2_black"],
        "std_hist@sam2_black": ("z", f["hist32/sam2_black"]),
        "hist8@sam2_black": f["hist8/sam2_black"],
        "siglip_rgb@sam2:black+black": raw("siglip/sam2_black", "sam2_black"),
        "siglip_rgb@sam2:mean+fg": raw("siglip/sam2_mean", "sam2"),
        "siglip@sam2:mean": f["siglip/sam2_mean"],
        "clip@sam2:black": f["clip/sam2_black"],
        "clip@sam2:mean": f["clip/sam2_mean"],
    }
    for fill in ("black", "mean", "box"):
        for name, histogram in (("black", "sam2_black"), ("fg", "sam2")):
            out[f"clip_rgb@sam2:{fill}+{name}"] = raw(f"clip/sam2_{fill}", histogram)
            out[f"std_clip_rgb@sam2:{fill}+{name}"] = std(f"clip/sam2_{fill}", histogram)
    for region, image in (("parse", "parse_mean"), ("pose", "pose_box")):
        out[f"lab@{region}"] = f[f"lab/{region}"]
        out[f"hist@{region}"] = f[f"hist32/{region}"]
        out[f"std_hist@{region}"] = ("z", f[f"hist32/{region}"])
        out[f"hist8@{region}"] = f[f"hist8/{region}"]
        out[f"clip_rgb@{region}"] = raw(f"clip/{image}", region)
        out[f"siglip_rgb@{region}"] = raw(f"siglip/{image}", region)
    if split != "train":  # the development scores of ResNet-18 are published
        out["resnet_rgb@c0.2"] = raw("resnet/c0.2", "c0.2")
        out["resnet@c0.2"] = f["resnet/c0.2"]
    if split == "train":
        for r in (0.1, 0.15, 0.25):
            out[f"clip_rgb@c{r}"] = raw(f"clip/c{r}", f"c{r}")
            out[f"siglip_rgb@c{r}"] = raw(f"siglip/c{r}", f"c{r}")
            out[f"std_hist@c{r}"] = ("z", f[f"hist32/c{r}"])
        for v in HEIGHTS:
            out[f"clip_rgb@p{v}"] = raw(f"clip/p{v}", f"p{v}")
            out[f"std_hist@p{v}"] = ("z", f[f"hist32/p{v}"])
    return out


def prepared(x):
    """(kept rows, matrix ready for k-means); standardization uses the kept rows only."""
    kind, x = x if isinstance(x, tuple) else ("raw", x)
    keep = np.isfinite(x).all(axis=1)
    x = x[keep]
    if kind == "z":
        x = zscore(x)
    elif kind == "std":
        x = zscore(np.concatenate([l2(x[:, :-96]), x[:, -96:]], axis=1))
    return keep, np.asarray(x, np.float32)


def swap(truth, pred, weight=None):
    a = float(np.average(truth == pred, weights=weight))
    return max(a, 1 - a)


def by_track(d, x, pred):
    """Per track: truth, goalkeeper, majority vote (ties: earliest crop) and mean feature."""
    ids, inverse, size = np.unique(d["track"], return_inverse=True, return_counts=True)
    ones = np.bincount(inverse, weights=pred, minlength=len(ids))
    order = np.lexsort((d["frame"], inverse))
    first = order[np.r_[0, np.cumsum(size)[:-1]]]
    vote = np.where(2 * ones == size, pred[first], (2 * ones > size).astype(int))
    total = np.zeros((len(ids), x.shape[1]))
    np.add.at(total, inverse, x)
    return inverse, size, first, vote, (total / size[:, None]).astype(np.float32)


def scores(d, x, cluster=kmeans, tracks=True) -> dict[str, tuple[float, int]]:
    y, out = d["team"], {}
    field = d["gk"] == 0
    pred = cluster(x)
    out["crop"] = swap(y, pred), len(y)
    out["crop_outfield"] = swap(y[field], pred[field]), int(field.sum())
    if (~field).any():
        best = pred if np.mean(pred == y) >= 0.5 else 1 - pred
        out["crop_goalkeeper"] = float(np.mean(best[~field] == y[~field])), int((~field).sum())
    out["crop_refit"] = swap(y[field], cluster(x[field])), int(field.sum())
    if not tracks:
        return out
    inverse, size, first, vote, mean = by_track(d, x, pred)
    truth, outfield = y[first], field[first]
    pooled = kmeans(mean)
    out["track_crop"] = swap(y, pred, 1 / size[inverse]), len(size)
    for name, label in (("vote", vote), ("mean", pooled)):
        out[name] = swap(truth, label), len(size)
        out[f"{name}_outfield"] = swap(truth[outfield], label[outfield]), int(outfield.sum())
        out[f"{name}_boxes"] = swap(y, label[inverse]), len(y)
    out["mean_refit"] = swap(truth[outfield], kmeans(mean[outfield])), int(outfield.sum())
    return out


def load(split, clip):
    with np.load(FEATURES / split / f"{clip}.npz") as z:
        f = {k: z[k] for k in z.files}
    return f, {k: f["meta"][:, i] for i, k in enumerate(META)}


def explained(x, groups):
    """Share of the total variance between the groups."""
    x = x - x.mean(0)
    _, g = np.unique(groups, return_inverse=True)
    total = np.zeros((g.max() + 1, x.shape[1]))
    np.add.at(total, g, x)
    return float(((total**2).sum(1) / np.bincount(g)).sum() / (x**2).sum())


def cached(clip, model, ratio, d):
    """January features of the wider crops, reordered to the boxes of d."""
    with np.load(CACHE / f"rgb/crop_{ratio}/{model}/{clip.lower()}.npz") as z:
        key = z["frame_index"].astype(int) * 100000 + z["player_id"].astype(int)
        x = z["features"].astype(np.float32)
    row = dict(zip(key.tolist(), range(len(key))))
    at = np.array([row.get(k, -1) for k in (d["frame"] * 100000 + d["track"]).tolist()])
    out = np.full((len(at), x.shape[1]), np.nan, np.float32)
    out[at >= 0] = x[at[at >= 0]]
    return out


def annotated_clip(job):
    split, clip, game = job
    f, d = load(split, clip)
    rows, extra = [], []
    todo = configurations(f, split)
    if split == "train":
        for r in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
            for model in ("clip", "siglip"):
                x = cached(clip, model, r, d)
                todo[f"{model}_rgb@c{r}"] = x
                if model == "clip":
                    todo[f"std_hist@c{r}"] = ("z", x[:, -96:])

    def add(name, part, x, **kw):
        for unit, (value, n) in scores(part, x, **kw).items():
            rows.append(
                {"split": split, "game": game, "clip": clip, "config": name, "unit": unit, "accuracy": value, "n": n}
            )

    common = prepared(todo["clip_rgb@c0.2"])[0]
    for name, x in todo.items():
        keep, ready = prepared(x)
        part = {k: v[keep] for k, v in d.items()}
        add(name, part, ready, tracks=split != "v3")
        if name.startswith(("std_hist@", "hist8@", "clip_rgb@", "siglip_rgb@")):
            both = keep & common
            value = swap(d["team"][both], kmeans(ready[common[keep]]))
            rows.append(
                {
                    "split": split,
                    "game": game,
                    "clip": clip,
                    "config": name,
                    "unit": "crop_common",
                    "accuracy": value,
                    "n": int(both.sum()),
                }
            )
        if split == "train" and "@c" in name:
            pred = kmeans(ready)
            height = np.digitize(part["y2"] - part["y1"], np.quantile(part["y2"] - part["y1"], np.arange(0.1, 1, 0.1)))
            place = (part["x1"] + part["x2"]) // 640 * 10 + part["y2"] // 270
            for factor, g in (
                ("team", part["team"]),
                ("split", pred),
                ("track", part["track"]),
                ("size", height),
                ("place", place),
                ("frame", part["frame"]),
            ):
                extra.append(
                    {"clip": clip, "game": game, "config": name, "factor": factor, "share": explained(ready, g)}
                )
    if split == "valid":  # the remaining frozen configurations of November
        keep, x = prepared(todo["clip_rgb@c0.2"])
        part = {k: v[keep] for k, v in d.items()}
        scaled = zscore(l2(x))
        add("gmm", part, scaled, cluster=gmm)
        add("gae_gmm", part, zscore(gae(x)), cluster=gmm)
        add("umap28", part, umap_fit(x, 28))
    if "shares" in f:
        names = [f"c{r}" for r in SHARES] + [f"p{v}" for v in HEIGHTS]
        mean = np.nanmean(f["shares"], axis=0).reshape(-1, 2)
        for name, (player, shirt) in zip(names, mean):
            extra.append({"clip": clip, "game": game, "config": name, "factor": "player_pixels", "share": player})
            extra.append({"clip": clip, "game": game, "config": name, "factor": "shirt_pixels", "share": shirt})
    for i in (8, 9, 10):
        extra.append(
            {"clip": clip, "game": game, "config": META[i], "factor": "failed", "share": float(f["meta"][:, i].mean())}
        )
    return rows, extra


def iou(a, b):
    top, low = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(low - top, 0, None).prod(2)
    area = [(z[:, 2:] - z[:, :2]).prod(1) for z in (a, b)]
    return inter / (area[0][:, None] + area[1][None] - inter)


def matched(d, clip):
    """Annotated team, identity and person flag of every detection, and the number of annotated team boxes."""
    from extract import track_roles
    from january import SPLITS, Clip, experiment_args, load_experiment
    from scipy.optimize import linear_sum_assignment

    exp = load_experiment()
    source = Clip(exp, SPLITS / "test" / clip, experiment_args(exp, Path("/tmp/unused"), "clip"))
    roles = track_roles(source.dir)
    gt = source.gt[source.gt["frame"].isin(set(source.frames))]
    gt = gt[gt["track_id"].map(roles).ne("ball")]
    truth, person = np.full(len(d["frame"]), -1), np.zeros(len(d["frame"]), bool)
    annotated = np.full(len(d["frame"]), -1)
    boxes = np.stack([d[k] for k in ("x1", "y1", "x2", "y2")], 1).astype(float)
    for frame, part in gt.groupby("frame"):
        at = np.flatnonzero(d["frame"] == frame)
        real = part[["x", "y", "w", "h"]].to_numpy(float)
        real[:, 2:] += real[:, :2]
        if not len(at):
            continue
        overlap = iou(boxes[at], real)
        a, b = linear_sum_assignment(-overlap)
        ok = overlap[a, b] >= 0.5
        ids = part["track_id"].to_numpy(int)[b[ok]]
        person[at[a[ok]]] = True
        truth[at[a[ok]]] = [source.teams.get(i, -1) for i in ids]
        annotated[at[a[ok]]] = ids
    total = int(gt["track_id"].isin(source.teams).sum())
    return truth, annotated, person, total


def detected_clip(job):
    _, clip, game = job
    f, d = load("detected", clip)
    truth, _, person, total = matched(d, clip)
    rows = []
    for name, x in configurations(f, "detected").items():
        keep, ready = prepared(x)
        part = {k: v[keep] for k, v in d.items()}
        y, seen = truth[keep], truth[keep] >= 0
        pred = kmeans(ready)
        inverse, size, _, vote, mean = by_track(part, ready, pred)
        pooled = kmeans(mean)
        left = np.bincount(inverse, weights=(y == 0), minlength=len(size))
        right = np.bincount(inverse, weights=(y == 1), minlength=len(size))
        known = left + right > 0
        major = (right > left).astype(int)
        values = {
            "crop": (swap(y[seen], pred[seen]), int(seen.sum())),
            "vote_boxes": (swap(y[seen], vote[inverse][seen]), int(seen.sum())),
            "mean_boxes": (swap(y[seen], pooled[inverse][seen]), int(seen.sum())),
            "vote": (swap(major[known], vote[known]), int(known.sum())),
            "mean": (swap(major[known], pooled[known]), int(known.sum())),
            "coverage": (seen.sum() / total, total),
            "nonteam_share": (float((person[keep] & ~seen).mean()), int(keep.sum())),
            "false_share": (float((~person[keep]).mean()), int(keep.sum())),
            "mixed_tracks": (float(((left > 0) & (right > 0)).sum() / known.sum()), int(known.sum())),
            "tracks": (float(len(size)), len(size)),
            "purity_ceiling": (float(np.maximum(left, right).sum() / (left + right).sum()), int(seen.sum())),
        }
        for unit, (value, n) in values.items():
            rows.append(
                {
                    "split": "detected",
                    "game": game,
                    "clip": clip,
                    "config": name,
                    "unit": unit,
                    "accuracy": value,
                    "n": n,
                }
            )
    return rows, []


def games(split):
    import json

    from extract import game_id
    from january import SPLITS

    for path in sorted((FEATURES / split).glob("[!.]*.npz")):
        clip = path.stem
        if split == "valid":
            info = json.loads((GSR / clip / "Labels-GameState.json").read_text())["info"]
            yield split, clip, info["game_id"]
        elif split == "v3":
            yield split, clip, clip.rsplit("__h", 1)[0]
        else:
            yield split, clip, game_id(SPLITS / ("train" if split == "train" else "test") / clip)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if set(args.splits) - {"train"} and not (HERE / "frozen.json").is_file():
        raise SystemExit("frozen.json is missing: held-out splits are not scored before the freeze")
    out = Path(os.environ["TF_OUT"])
    for split in args.splits:
        jobs, rows, extra = list(games(split)), [], []
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            work = detected_clip if split == "detected" else annotated_clip
            futures = {pool.submit(work, job): job for job in jobs}
            for n, future in enumerate(as_completed(futures), 1):
                a, b = future.result()
                rows += a
                extra += b
                if n % 10 == 0 or n == len(jobs):
                    print(f"{split} {n}/{len(jobs)}", flush=True)
        table = pd.DataFrame(rows).sort_values(["clip", "config", "unit"])
        table.to_csv(out / f"per_clip_{split}.csv", index=False)
        if extra:
            pd.DataFrame(extra).to_csv(out / f"diagnostics_{split}.csv", index=False)
        view = table[table.unit.isin(["crop", "crop_refit", "vote", "mean", "mean_boxes"])]
        print(view.pivot_table(index="config", columns="unit", values="accuracy").round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
