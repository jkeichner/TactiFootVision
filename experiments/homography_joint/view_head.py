"""Opposite-side view flag on the frozen line encoder: ``view_head.py [--device cpu]`` (the rule: ``VIEW_RULE.md``).

1. Features: the primary weights' encoder on SN-Calib train (labels of the
   label rule) and SN-Calib valid (views from the oracle line fit), cached
   in ``<joint>/view_head/features_{train,valid}.npz``.
2. Multinomial logistic regression (main / along / opposite), C picked by
   grouped 5-fold out-of-fold log loss on train, refit on all of train.
3. The threshold on P(opposite): the lowest at which at most 1 % of main
   train images are flagged out of fold.
4. Valid: recall of opposite images, false alarms on main and along images,
   with 95 % Wilson intervals, against the bar of ``VIEW_RULE.md``.

Writes ``results/view_head.json`` and the fitted head to
``<joint>/view_head/head.npz``. Reads nothing from test or calib-test.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

VIEWS = ("main", "along", "opposite")
TRAIN_VIEW = {
    "main side": "main",
    "along the pitch": "along",
    "opposite side": "opposite",
}
GRID = (3, 4)
C_GRID = (0.001, 0.01, 0.1, 1.0)
MAIN_FA_TRAIN = 0.01
BAR = {"recall": 0.80, "main_false_alarms": 0.02}


def _features(net, paths: list[Path], device: str, batch: int = 16) -> np.ndarray:
    import cv2
    import torch
    import torch.nn.functional as F
    from tactifoot_vision.models import _line_net as L

    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            frames = [cv2.imread(str(p)) for p in paths[i : i + batch]]
            x = L.to_input(frames, net.spec, device)
            x = (x - net.mean) / net.std
            y = net.pool(net.stem(x))
            feats = []
            for layer in net.layers:
                y = layer(y)
                feats.append(y)
            grid = F.adaptive_avg_pool2d(feats[3], GRID).flatten(1)
            glob = feats[2].mean((2, 3))
            out.append(torch.cat([grid, glob], 1).float().cpu().numpy())
            if i % 1600 == 0:
                print(f"  {i}/{len(paths)}", flush=True)
    return np.concatenate(out)


def _sets() -> dict:
    import pandas as pd

    from by_camera import camera
    from hbench import data, paths, runner
    from hjoint.paths import DATA

    fits = pd.read_csv(DATA / "label_rule" / "calib_train_fits.csv")
    fits = fits[fits.view.isin(TRAIN_VIEW)]
    root = REPO / "data" / "SoccerNetCalibration" / "train"
    train = {
        "paths": [root / f"{k.rsplit('/', 1)[1]}.jpg" for k in fits.key],
        "view": [TRAIN_VIEW[v] for v in fits.view],
        "game": list(fits.game),
    }
    images = data.read_calib("calib-valid")
    oracle = np.load(runner.run_dir("J-oracle-lines", "calib-valid") / "images.npz")[
        "final"
    ]
    vroot = paths.calib_root("calib-valid")
    keep = [(im, camera(m)) for im, m in zip(images, oracle, strict=True)]
    keep = [(im, v) for im, v in keep if v in VIEWS]
    valid = {
        "paths": [vroot / f"{im.name}.jpg" for im, _ in keep],
        "view": [v for _, v in keep],
        "game": [im.game for im, _ in keep],
    }
    return {"train": train, "valid": valid}


def _wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan")] * 2
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def _rates(p_opp: np.ndarray, view: np.ndarray, t: float) -> dict:
    flag = p_opp >= t
    out = {}
    for v in VIEWS:
        sel = view == v
        k, n = int(flag[sel].sum()), int(sel.sum())
        out[v] = {
            "flagged": k,
            "images": n,
            "share": k / n if n else None,
            "ci95": _wilson(k, n),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    import tactifoot_vision as tv
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    from hjoint.paths import JOINT

    out_dir = JOINT / "view_head"
    out_dir.mkdir(exist_ok=True)
    weights = JOINT / "package_runs" / "lines-r18s2w640" / "weights" / "final.pt"
    sets = _sets()
    net = None
    feats = {}
    for name, s in sets.items():
        cache = out_dir / f"features_{name}.npz"
        if cache.exists():
            feats[name] = np.load(cache)["x"]
            continue
        if net is None:
            net = tv.load_model("lines", weights, device=args.device).net
        print(name, len(s["paths"]), flush=True)
        feats[name] = _features(net, s["paths"], args.device)
        np.savez(cache, x=feats[name], paths=np.array([str(q) for q in s["paths"]]))
    y = {n: np.array([VIEWS.index(v) for v in s["view"]]) for n, s in sets.items()}
    games = np.array(sets["train"]["game"])
    scaler = StandardScaler().fit(feats["train"])
    xt, xv = scaler.transform(feats["train"]), scaler.transform(feats["valid"])

    def model(c: float):
        return LogisticRegression(C=c, class_weight="balanced", max_iter=2000)

    folds = list(GroupKFold(5).split(xt, y["train"], games))
    cv = {}
    oof_by_c = {}
    for c in C_GRID:
        oof = np.zeros((len(xt), 3))
        for tr, te in folds:
            oof[te] = model(c).fit(xt[tr], y["train"][tr]).predict_proba(xt[te])
        oof_by_c[c] = oof
        cv[c] = float(
            -np.mean(np.log(np.clip(oof[np.arange(len(oof)), y["train"]], 1e-12, 1)))
        )
        print(f"C {c}: out-of-fold log loss {cv[c]:.4f}", flush=True)
    best = min(cv, key=cv.get)
    oof = oof_by_c[best][:, 2]
    main_oof = np.sort(oof[y["train"] == 0])
    threshold = float(main_oof[int(np.ceil(len(main_oof) * (1 - MAIN_FA_TRAIN)))])
    head = model(best).fit(xt, y["train"])
    pv = head.predict_proba(xv)[:, 2]
    view_t, view_v = np.array(sets["train"]["view"]), np.array(sets["valid"]["view"])
    valid = _rates(pv, view_v, threshold)
    result = {
        "rule": "VIEW_RULE.md",
        "weights": str(weights),
        "features": f"layer4 avg-pooled to {GRID[0]}x{GRID[1]} + layer3 global mean, {xt.shape[1]} numbers",
        "train_images": {v: int((view_t == v).sum()) for v in VIEWS},
        "valid_images": {v: int((view_v == v).sum()) for v in VIEWS},
        "cv_log_loss": {str(c): v for c, v in cv.items()},
        "C": best,
        "threshold": threshold,
        "train_out_of_fold": _rates(oof, view_t, threshold),
        "valid": valid,
        "bar": BAR,
        "works": bool(valid["opposite"]["share"] >= BAR["recall"] and valid["main"]["share"] <= BAR["main_false_alarms"]),
        "valid_by_threshold": {f"{t:.2f}": {v: _rates(pv, view_v, t)[v]["share"] for v in VIEWS}
                               for t in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)},
    }  # fmt: skip
    np.savez(out_dir / "head.npz", coef=head.coef_, intercept=head.intercept_, mean=scaler.mean_,
             scale=scaler.scale_, threshold=threshold, C=best)  # fmt: skip
    (HERE / "results" / "view_head.json").write_text(
        json.dumps(result, indent=1) + "\n"
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("C", "threshold", "train_out_of_fold", "valid", "works")
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
