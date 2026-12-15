"""The strict guard on untouched footage, by ``GUARD_RULE.md`` part 4: ``guard_challenge.py valid | challenge``.

Reads the per-frame logs of the ``P-ref-*`` rows (``hbench.methods.package``,
six sets of weights: seeds 0 to 4 and G's), which run the package without the
guard and record, per processed frame, the fresh fit, whether the filter
rejected it without a reset, the prediction and both supports. The guard's
causal track is that run's causal track with the prediction returned on the
rejected frames whose prediction has strictly more support.

``valid``: the reconstruction check (the guard track against the recorded
``*-strict`` runs, every frame) and the reference's quality against GSR's
truth camera on the rejected frames. Writes ``results/guard_part4_valid.json``.

``descriptive``: for the record, the worst valid clip's causal D1b p95 per
set of weights, without and with the reconstructed guard, scored by the
protocol. Writes ``results/guard_part4_valid_descriptive.json``.

``challenge``: conditions 1 to 6 of part 4 on the GSR challenge clips and
their disjoint cut pairs (``gsr_challenge.py``). Writes
``results/guard_part4_challenge.{json,md}``.

The reference for a frame that set w's filter rejected: the other five sets'
fits on that frame that are fresh and not rejected by their own filter; of
those, the ones within 1.0 m (largest distance over the 9 image points) of
their coordinate-wise median; with at least 3 left, their coordinate-wise
median. Distances between matrices: the mean pitch distance of the 9 points.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

SETS = ("seed0", "seed1", "seed2", "seed3", "seed4", "gweights")
STRICT = {"seed0": "P-final-strict", "seed1": "P-final-seed1-strict", "seed2": "P-final-seed2-strict",
          "gweights": "P-final-gweights-strict"}  # fmt: skip
REF_LOG = Path("/mnt/storage/tactifoot_research/homography_bench/joint/ref_log")
GRID9 = np.array([[x, y, 1.0] for x in (200, 960, 1720) for y in (600, 800, 1000)])
AGREE_M, MIN_FITS = 1.0, 3
HARM_M, BENEFIT_M = 1.0, 0.25
POST_CUT = 25


def points(m: np.ndarray) -> np.ndarray | None:
    """The 9 image points' pitch positions under ``m`` (None when ``m`` is missing or any point is beyond its horizon)."""
    if m is None or not np.isfinite(m).all():
        return None
    p = GRID9 @ np.asarray(m).T
    if (p[:, 2] * np.sign(p[4, 2]) <= 0).any():
        return None
    return p[:, :2] / p[:, 2:]


def dist(a, b) -> float:
    if a is None or b is None:
        return float("nan")
    return float(np.linalg.norm(a - b, axis=1).mean())


def load(split: str) -> dict:
    """Set -> clip -> the log arrays."""
    out = {}
    for tag in SETS:
        folder = REF_LOG / f"P-ref-{tag}" / split
        out[tag] = {f.stem: dict(np.load(f)) for f in sorted(folder.glob("*.npz"))}
    return out


def reference(logs: dict, w: str, clip: str, t: int):
    pts = []
    for s in SETS:
        if s == w:
            continue
        d = logs[s][clip]
        if d["rejected"][t]:
            continue
        p = points(d["fit"][t])
        if p is not None:
            pts.append(p)
    if len(pts) < MIN_FITS:
        return None
    pts = np.array(pts)
    med = np.median(pts, axis=0)
    keep = pts[np.linalg.norm(pts - med, axis=2).max(axis=1) <= AGREE_M]
    return np.median(keep, axis=0) if len(keep) >= MIN_FITS else None


def decisions(logs: dict, split: str, window=None) -> list[dict]:
    """Every frame a set's filter rejected without a reset; ``window(clip)`` -> (start, end) limits the frames."""
    rows = []
    for w in SETS:
        for clip, d in logs[w].items():
            frames = np.flatnonzero(d["rejected"])
            if window is not None:
                lo, hi = window(clip)
                frames = frames[(frames >= lo) & (frames < hi)]
            for t in frames:
                ref = reference(logs, w, clip, int(t))
                pred, fit = points(d["prediction"][t]), points(d["fit"][t])
                guard = bool(d["share_prediction"][t] > d["share_fit"][t])
                rows.append({"set": w, "clip": clip, "frame": int(t), "returned": "prediction" if guard else "fit",
                             "share_prediction": float(d["share_prediction"][t]), "share_fit": float(d["share_fit"][t]),
                             "reference": ref is not None, "e_prediction_m": dist(pred, ref), "e_fit_m": dist(fit, ref),
                             "_ref": ref})  # fmt: skip
    return rows


def guard_track(causal: np.ndarray, d: dict) -> np.ndarray:
    """The causal track with the guard: the prediction where the filter rejected the fit and the prediction has strictly more support."""
    out = causal.copy()
    for t in np.flatnonzero(d["rejected"] & (d["share_prediction"] > d["share_fit"])):
        out[d["index"][t]] = d["prediction"][t]
    return out


def d1b_p95_truth_free(track: np.ndarray) -> float:
    """A clip's D1b p95 on footage without truth: the second differences of the 15 D1 points, over every frame with a matrix.

    Not the protocol's D1b: ``metrics.jitter`` also leaves out the frames that
    have truth and failed. Only the challenge condition 3 used this, and that
    run was never made (the gate failed first).
    """
    from hbench import data, geometry, metrics

    pred = np.full((len(track), len(metrics.D1_POINTS), 2), np.nan)
    for t, m in enumerate(track):
        if geometry.usable(m):
            xy, ok = geometry.to_pitch(m, metrics.D1_POINTS, (data.WIDTH, data.HEIGHT))
            pred[t][ok] = xy[ok]
    second = pred[:-2] - 2 * pred[1:-1] + pred[2:]
    v = np.hypot(second[..., 0], second[..., 1])
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 95)) if len(v) else float("nan")


def harm_bound(
    rows: list[dict], share: float, few: int, small: int = 20
) -> tuple[int, int, bool]:
    harm = sum(r["e_prediction_m"] > r["e_fit_m"] + HARM_M for r in rows)
    return (
        harm,
        len(rows),
        (harm <= few) if len(rows) < small else (harm <= share * len(rows)),
    )


def benefit(rows: list[dict], draws: int = 2000) -> dict:
    """Share closer by more than 0.25 m minus share farther by more than 0.25 m, with a bootstrap over source clips."""

    def score(rs):
        v = [
            1
            if r["e_prediction_m"] < r["e_fit_m"] - BENEFIT_M
            else -1
            if r["e_prediction_m"] > r["e_fit_m"] + BENEFIT_M
            else 0
            for r in rs
        ]
        return float(np.mean(v)) if v else float("nan")

    by_clip: dict = {}
    for r in rows:
        by_clip.setdefault(r["clip"].split("+")[0], []).append(r)
    clips = sorted(by_clip)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(draws):
        pick = rng.integers(0, len(clips), len(clips))
        boot.append(score([r for i in pick for r in by_clip[clips[i]]]))
    return {
        "value": score(rows),
        "low": float(np.nanpercentile(boot, 2.5)),
        "high": float(np.nanpercentile(boot, 97.5)),
        "clips": len(clips),
    }


def valid() -> None:
    from hbench import data, frozen, runner

    logs = load("valid")
    # 1. reconstruction against the recorded strict runs
    recon = {}
    for tag, strict in STRICT.items():
        frames = mismatched = 0
        for clip, d in logs[tag].items():
            causal = np.load(runner.run_dir(f"P-ref-{tag}", "valid") / f"{clip}.npz")[
                "causal"
            ]
            want = np.load(runner.run_dir(strict, "valid") / f"{clip}.npz")["causal"]
            got = guard_track(causal, d)
            frames += len(got)
            mismatched += int(
                (
                    ~np.all(
                        (got == want) | (np.isnan(got) & np.isnan(want)), axis=(1, 2)
                    )
                ).sum()
            )
        recon[tag] = {"frames": frames, "frames_differing": mismatched}
    # 2. the reference against the truth camera
    cams = {c: data.read_gsr("valid", c).camera for c in data.gsr_clips("valid")}
    for a, b in frozen.load()["cut_pairs"]:
        cams[f"{a}+{b}"] = cams[a][-frozen.CUT_TAIL :] + cams[b]
    rows = decisions(logs, "valid")
    err = []
    for r in rows:
        cam = cams[r["clip"]][r["frame"]]
        if r["_ref"] is not None and cam is not None:
            err.append(dist(r["_ref"], points(cam)))
    err = np.array([e for e in err if np.isfinite(e)])
    coverage = {
        w: [
            sum(r["reference"] for r in rows if r["set"] == w),
            sum(r["set"] == w for r in rows),
        ]
        for w in SETS
    }
    record = {"reconstruction": recon, "reference_vs_truth_m": {"frames": len(err), "median": float(np.median(err)),
              "p90": float(np.percentile(err, 90)), "share_under_1m": float(np.mean(err < 1.0))},
              "coverage": coverage, "rejected_frames": len(rows)}  # fmt: skip
    (HERE / "results" / "guard_part4_valid.json").write_text(
        json.dumps(record, indent=1) + "\n"
    )
    print(json.dumps(record, indent=1))


def challenge() -> None:
    import gsr_challenge as C
    from hbench import runner

    logs = load("challenge")
    cut_logs = load("challenge-cuts")
    rows = decisions(logs, "challenge")
    cut_at = {C.cut_name(a, b): C.length(a) for a, b in C.cut_pairs()}
    cut_rows = decisions(
        cut_logs, "challenge-cuts", window=lambda c: (cut_at[c], cut_at[c] + POST_CUT)
    )
    P = [r for r in rows if r["returned"] == "prediction" and r["reference"]]
    harm_all = harm_bound(P, 0.05, 10**9, small=0)
    per_set = {w: harm_bound([r for r in P if r["set"] == w], 0.10, 2) for w in SETS}
    c1 = harm_all[2] and all(v[2] for v in per_set.values())
    ben = benefit(P)
    c2 = ben["value"] > 0 and ben["low"] > 0
    worst = {}
    for w in SETS:
        no, yes = [], []
        for clip, d in logs[w].items():
            causal = np.load(runner.run_dir(f"P-ref-{w}", "challenge") / f"{clip}.npz")[
                "causal"
            ]
            no.append(d1b_p95_truth_free(causal))
            yes.append(d1b_p95_truth_free(guard_track(causal, d)))
        worst[w] = {"without": float(np.nanmax(no)), "with": float(np.nanmax(yes))}
    wo = np.array([v["without"] for v in worst.values()])
    wi = np.array([v["with"] for v in worst.values()])
    c3 = (wi.max() - wi.min()) <= (wo.max() - wo.min()) and wi.mean() < wo.mean()
    Pc = [r for r in cut_rows if r["returned"] == "prediction" and r["reference"]]
    harm_cut = harm_bound(Pc, 0.05, 1)
    c4 = harm_cut[2]
    c5 = len(P) >= 40
    verdict = ("uninformative: the guard stays removed" if not c5
               else "the guard returns" if (c1 and c2 and c3 and c4) else "the guard stays removed")  # fmt: skip
    for r in rows + cut_rows:
        r.pop("_ref", None)
    record = {"rule": "GUARD_RULE.md part 4", "single_clips": len(logs["seed0"]), "cut_clips": len(cut_logs["seed0"]),
              "rejected_frames": len(rows), "coverage": {w: [sum(r["reference"] for r in rows if r["set"] == w), sum(r["set"] == w for r in rows)] for w in SETS},
              "P": len(P), "prediction_returned_without_reference": sum(r["returned"] == "prediction" and not r["reference"] for r in rows),
              "1_harm": {"pooled": harm_all[:2], "per_set": {w: v[:2] for w, v in per_set.items()}, "holds": bool(c1)},
              "2_benefit": ben | {"holds": bool(c2)},
              "3_stability": {"worst_clip_d1b": worst, "spread": [float(wo.max() - wo.min()), float(wi.max() - wi.min())],
                              "mean": [float(wo.mean()), float(wi.mean())], "holds": bool(c3)},
              "4_cuts": {"post_cut_rejected": len(cut_rows), "P": len(Pc), "harm": harm_cut[0], "holds": bool(c4),
                         "prediction_without_reference": sum(r["returned"] == "prediction" and not r["reference"] for r in cut_rows)},
              "5_power": {"P": len(P), "needed": 40, "holds": bool(c5)}, "verdict": verdict,
              "decisions": rows, "cut_decisions": cut_rows}  # fmt: skip
    (HERE / "results" / "guard_part4_challenge.json").write_text(
        json.dumps(record, indent=1) + "\n"
    )
    md = [f"Verdict: **{verdict}**", "", "```", json.dumps({k: v for k, v in record.items() if k not in ("decisions", "cut_decisions")}, indent=1), "```", "",
          "Post-cut decisions:", "", "| set | clip | frame | returned | e_prediction (m) | e_fit (m) |", "|---|---|---|---|---|---|"]  # fmt: skip
    md += [f"| {r['set']} | {r['clip']} | {r['frame'] - cut_at[r['clip']]} | {r['returned']} | {r['e_prediction_m']:.2f} | {r['e_fit_m']:.2f} |" for r in cut_rows]  # fmt: skip
    (HERE / "results" / "guard_part4_challenge.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:60]))


def descriptive() -> None:
    """For the record (decides nothing): per set of weights, the worst single clip's causal D1b p95 on GSR valid without and with the reconstructed guard, scored by the protocol (``metrics.score_clip``)."""
    from hbench import data, metrics, runner

    logs = load("valid")
    truths = {
        c: metrics.clip_truth(data.read_gsr("valid", c))
        for c in data.gsr_clips("valid")
    }
    out = {}
    for w in SETS:
        no, yes = {}, {}
        for clip, truth in truths.items():
            t = np.load(runner.run_dir(f"P-ref-{w}", "valid") / f"{clip}.npz")
            guarded = guard_track(t["causal"], logs[w][clip])
            no[clip] = metrics.score_clip(
                truth, t["causal"], t["fresh"], t["confidence"]
            )[0]["D1b_p95"]
            yes[clip] = metrics.score_clip(truth, guarded, t["fresh"], t["confidence"])[
                0
            ]["D1b_p95"]
        wn, wy = max(no, key=no.get), max(yes, key=yes.get)
        out[w] = {"worst_without": [no[wn], wn], "worst_with": [yes[wy], wy],
                  "mean_clip_without": float(np.mean(list(no.values()))), "mean_clip_with": float(np.mean(list(yes.values())))}  # fmt: skip
        print(
            w, f"worst without {no[wn]:.3f} {wn}, with {yes[wy]:.3f} {wy}", flush=True
        )
    record = {"note": "protocol D1b p95 (metrics.score_clip) per GSR valid single clip, causal track; with = the strict guard reconstructed from the P-ref logs; decides nothing",
              "sets": out}  # fmt: skip
    (HERE / "results" / "guard_part4_valid_descriptive.json").write_text(
        json.dumps(record, indent=1) + "\n"
    )


if __name__ == "__main__":
    {"valid": valid, "challenge": challenge, "descriptive": descriptive}[sys.argv[1]]()
