"""Score a run: every metric per clip (or image), aggregated with bootstrap intervals, per track."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from hbench import aggregate, data, frozen, lines, metrics, paths, runner

TRACKS = ("final", "causal", "shared")
HEADLINE_GSR = ("A2_auc5", "A3_p90", "B1_acc@5", "D1_p95", "D1b_p95")
PRIVATE = "_"  # per-clip helper values (sums), not reported as metrics


def score_dir(method: str, split: str) -> Path:
    return paths.STORAGE / "scores" / method / split


def table_dir(method: str, split: str) -> Path:
    return paths.TABLES / method / split


def _score_gsr_clip(args):
    method, split, clip = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    gsr = data.read_gsr(split, clip)
    truth = metrics.clip_truth(gsr)
    tracks = runner.load_tracks(method, split, clip)
    line_frames = np.flatnonzero(truth.line_frames)
    out = {}
    for track in TRACKS:
        fresh = tracks["fresh"] if track == "causal" else None
        values, detail = metrics.score_clip(
            truth, tracks[track], fresh, tracks["confidence"]
        )
        scores = metrics.line_scores(gsr, tracks[track], line_frames)
        values |= metrics.summarise_lines(scores)
        for j, th in enumerate(lines.THRESHOLDS_PX):
            values[f"_B1_tp@{th:g}"] = float(sum(s.tp[j] for s in scores))
            values[f"_B1_total@{th:g}"] = float(
                sum(s.tp[j] + s.fp[j] + s.fn[j] for s in scores)
            )
        out[track] = (values, detail)
    camera = metrics.camera_jitter(truth)
    return clip, gsr.game, out, camera


def _score_cut(args):
    """C5 on one frozen pair: the second clip's frames after the cut."""
    method, pair = args
    first, second = pair
    gsr = data.read_gsr("valid", second)
    truth = metrics.clip_truth(gsr)
    tracks = runner.load_tracks(method, "valid", f"{first}+{second}")
    out = {}
    for track in TRACKS:
        after = tracks[track][frozen.CUT_TAIL :]
        _, detail = metrics.score_clip(truth, after, None, None)
        e = np.full(gsr.n, np.nan)
        failed = np.zeros(gsr.n, bool)
        e[detail["frames"]] = detail["e_f"]
        failed[detail["frames"]] = detail["failed"]
        good = ~failed & (e < 2.0)
        recovery = gsr.n
        for t in range(gsr.n - 4):
            if good[t : t + 5].all():
                recovery = t
                break
        first10 = [
            metrics.FAILED_M if failed[t] else e[t]
            for t in range(10)
            if t in set(detail["frames"])
        ]
        out[track] = {
            "recovery_frames": recovery,
            "first10_p90": float(np.percentile(first10, 90)) if first10 else np.nan,
        }
    return f"{first}+{second}", out


def _aggregate(per_clip: dict[str, dict], idx: np.ndarray) -> dict:
    names = sorted(
        {k for v in per_clip.values() for k in v if not k.startswith(PRIVATE)}
    )
    clips = list(per_clip)
    out = {}
    for name in names:
        values = np.array([per_clip[c].get(name, np.nan) for c in clips], float)
        out[name] = aggregate.mean_with_interval(values, idx)
    for th in lines.THRESHOLDS_PX:
        tp = np.array([per_clip[c].get(f"_B1_tp@{th:g}", 0.0) for c in clips])
        total = np.array([per_clip[c].get(f"_B1_total@{th:g}", 0.0) for c in clips])
        if total.sum():
            boot = tp[idx].sum(1) / np.maximum(total[idx].sum(1), 1)
            low, high = aggregate.interval(boot)
            out[f"B1_summed@{th:g}"] = {
                "value": float(tp.sum() / total.sum()),
                "low": low,
                "high": high,
            }
    return out


def score_gsr(method: str, split: str, workers: int = 14) -> dict:
    clips = sorted(
        p.stem
        for p in runner.run_dir(method, split).glob("SNGS-*.npz")
        if "+" not in p.stem
    )
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_score_gsr_clip, [(method, split, c) for c in clips]))
        pairs = frozen.load()["cut_pairs"] if split == "valid" else []
        have = [
            p
            for p in pairs
            if (runner.run_dir(method, split) / f"{p[0]}+{p[1]}.npz").exists()
        ]
        cuts = list(pool.map(_score_cut, [(method, p) for p in have]))
    idx = aggregate.draws(len(results))
    games = {clip: game for clip, game, _, _ in results}
    report = {"method": method, "split": split, "clips": len(results), "games": sorted(set(games.values())),
              "tracks": {}}  # fmt: skip
    details = {}
    for track in TRACKS:
        per_clip = {clip: out[track][0] for clip, _, out, _ in results}
        agg = _aggregate(per_clip, idx)
        # E, pooled over every truth frame of the split
        e_f = np.concatenate([out[track][1].get("e_f", []) for _, _, out, _ in results])
        failed = np.concatenate(
            [out[track][1].get("failed", []) for _, _, out, _ in results]
        ).astype(bool)
        conf = np.concatenate(
            [out[track][1].get("confidence", []) for _, _, out, _ in results]
        )
        e_scores = metrics.confidence_scores(e_f, failed, conf)
        per_game = {}
        for game in sorted(set(games.values())):
            members = [c for c in per_clip if games[c] == game]
            per_game[game] = {
                h: float(np.nanmean([per_clip[c].get(h, np.nan) for c in members]))
                for h in HEADLINE_GSR
            } | {"clips": len(members)}
        c5 = {}
        if cuts:
            rec = np.array([o[track]["recovery_frames"] for _, o in cuts], float)
            p90 = np.array([o[track]["first10_p90"] for _, o in cuts], float)
            c5 = {
                "pairs": len(cuts),
                "recovery_median_s": float(np.median(rec) / data.FPS),
                "recovery_worst_s": float(rec.max() / data.FPS),
                "first10_p90_median_m": float(np.nanmedian(p90)),
                "per_pair": {name: o[track] for name, o in cuts},
            }
        report["tracks"][track] = {
            "aggregate": agg,
            "E": e_scores,
            "C5": c5,
            "per_game": per_game,
            "per_clip": per_clip,
        }
        details[track] = {clip: out[track][1] for clip, _, out, _ in results}
    camera = np.concatenate([cam[np.isfinite(cam)] for _, _, _, cam in results])
    cam_clip = [cam[np.isfinite(cam)] for _, _, _, cam in results]
    report["gsr_camera_D1b"] = {
        "median": float(np.mean([np.median(c) for c in cam_clip if len(c)])),
        "p95": float(np.mean([np.percentile(c, 95) for c in cam_clip if len(c)])),
        "pooled_p95": float(np.percentile(camera, 95)),
    }
    out_dir = score_dir(method, split)
    out_dir.mkdir(parents=True, exist_ok=True)
    for track, per in details.items():
        np.savez_compressed(
            out_dir / f"detail_{track}.npz",
            **{f"{clip}/{k}": v for clip, d in per.items() for k, v in d.items()},
        )
    return report


def score_calib(method: str, split: str) -> dict:
    images = data.read_calib(split)
    with np.load(runner.run_dir(method, split) / "images.npz") as f:
        names = list(f["names"])
        tracks = {t: f[t] for t in TRACKS}
    if names != [im.name for im in images]:
        raise SystemExit(f"{method}/{split}: the run's images differ from the split's")
    size = (960, 540)
    report = {"method": method, "split": split, "images": len(images), "tracks": {}}
    determined = np.array([lines.determined(im.lines) for im in images])
    n_classes = np.array([len(im.lines) for im in images])
    views = np.where(n_classes >= 7, "7+", np.where(n_classes >= 5, "5-6", "4"))
    for track in TRACKS:
        acc, tp, total, b2, present = [], [], [], [], []
        for im, m in zip(images, tracks[track], strict=True):
            present.append(bool(np.isfinite(m).all()))
            matrix = m if metrics.geometry.usable(m) else None
            if matrix is not None and im.lines:
                pts = np.vstack(list(im.lines.values())) * size
                if not metrics.geometry.to_pitch(matrix, pts, size)[1].all():
                    matrix = None
            s = lines.score_frame(matrix, im.lines, size)
            acc.append(s.accuracy)
            tp.append(s.tp)
            total.append(s.tp + s.fp + s.fn)
            b2.append(np.median(s.distances) if len(s.distances) else np.nan)
        acc, tp, total, b2 = (np.array(x, float) for x in (acc, tp, total, b2))
        present = np.array(present)
        keep = np.flatnonzero(determined)
        idx = aggregate.draws(len(keep))
        h1 = {}
        for j, th in enumerate(lines.THRESHOLDS_PX):
            res = aggregate.view_mean(acc[keep, j], views[keep], idx)
            boot = tp[keep, j][idx].sum(1) / total[keep, j][idx].sum(1)
            h1[f"{th:g}"] = {k: v for k, v in res.items() if not k.startswith("_")} | {
                "summed": {
                    "value": float(tp[keep, j].sum() / total[keep, j].sum()),
                    **dict(zip(("low", "high"), aggregate.interval(boot), strict=True)),
                },  # fmt: skip
            }
        b2_view = aggregate.view_mean(
            np.nan_to_num(b2[keep], nan=np.nan), views[keep], idx
        )
        few = n_classes < 2
        report["tracks"][track] = {
            "H1_B1": h1,
            "B2_median_px": {k: v for k, v in b2_view.items() if not k.startswith("_")},
            "C6_emission_without_pitch": {
                "value": float(present[few].mean()) if few.any() else np.nan,
                "images": int(few.sum()),
            },
            "C1_availability": float(present[keep].mean()),
            "truth_images": int(len(keep)),
            "_per_image": {"acc": acc, "keep": keep, "views": views},
        }
    return report


def strip_private(obj):
    if isinstance(obj, dict):
        return {
            k: strip_private(v) for k, v in obj.items() if not str(k).startswith("_")
        }
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating | np.integer):
        return obj.item()
    return obj


def write(report: dict) -> Path:
    method, split = report["method"], report["split"]
    out = score_dir(method, split)
    out.mkdir(parents=True, exist_ok=True)
    private = {t: r.get("_per_image") for t, r in report["tracks"].items()}
    if any(v is not None for v in private.values()):
        np.savez_compressed(
            out / "per_image.npz",
            **{f"{t}/{k}": v for t, d in private.items() if d for k, v in d.items()},
        )
    clean = strip_private(report)
    text = json.dumps(clean, indent=1, allow_nan=True) + "\n"
    (out / "metrics.json").write_text(text)
    table = table_dir(method, split)
    table.mkdir(parents=True, exist_ok=True)
    (table / "metrics.json").write_text(text)
    from hbench import report as rep

    (table / "metrics.md").write_text(rep.markdown(clean))
    return table
