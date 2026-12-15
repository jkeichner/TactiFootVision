"""The guard at real cuts on fresh footage, by ``GUARD_RULE.md`` part 3: ``guard_cuts.py``.

Reads the runs of ``ts_worldcup.py run --cuts`` (the 85 TS-WorldCup cut
clips) for the four sets of weights with the guard (``P-gdiag-*``, which also
log every frame the filter rejected) and without it (``P-noguard-*``), and B0.

1. Check first: ``P-noguard-*`` on TS-WorldCup's single sequences equals the
   frozen runs (``P-final`` ... at ``26f3d25``) on every frame; and ``final``
   is identical with and without the guard on every cut clip.
2. Per set of weights, causal track:
   1. the first second after each cut (25 frames), pooled over the 85 cuts:
      AUC5 (guard not below no-guard by more than 0.005) and p90 (not higher
      by more than 5 %);
   2. every post-cut frame the filter rejected without a reset, with both
      errors against the truth; hidden = the prediction returned although the
      fit was better by more than 1 m; at most 1 % of those frames;
   3. away from the cuts (each clip scored with its first second after the
      cut left out of the truth): part 1's conditions 1 to 3, and how many
      clips change.
3. Beside it: ``final`` (and B0's) in the first second after the cut.

Writes ``results/ts_worldcup/cuts.json`` and ``cuts.md``.
"""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

TAGS = ("seed0", "seed1", "seed2", "gweights")
FROZEN = {
    "seed0": "P-final",
    "seed1": "P-final-seed1",
    "seed2": "P-final-seed2",
    "gweights": "P-final-gweights",
}
GUARD_LOG = Path("/mnt/storage/tactifoot_research/homography_bench/joint/guard_log")


def _frame_errors(truth, track, fresh, confidence) -> np.ndarray:
    """Per frame: the grid-point error (failed = 10 m), NaN off the truth frames."""
    from hbench import metrics

    _, d = metrics.score_clip(truth, track, fresh, confidence)
    e = np.full(truth.clip.n, np.nan)
    if d:
        e[d["frames"]] = np.where(d["failed"], metrics.FAILED_M, d["e_f"])
    return e


def _pooled(e: np.ndarray) -> dict:
    e = e[np.isfinite(e)]
    return {
        "frames": int(len(e)),
        "auc5": float(np.mean(np.maximum(0, 1 - e / 5))),
        "p90": float(np.percentile(e, 90)),
    }


def _away(truth, cut: int):
    """The clip's truth without its first second after the cut."""
    from ts_worldcup import POST_CUT

    keep = truth.truth_frames.copy()
    keep[cut : cut + POST_CUT] = False
    d1 = truth.d1_true.copy()
    d1[cut : cut + POST_CUT] = np.nan
    return dataclasses.replace(truth, truth_frames=keep, d1_true=d1)


def check_noguard() -> dict:
    import ts_worldcup as T

    out = {}
    for tag in TAGS:
        worst, frames = 0.0, 0
        for seq in T.sequences():
            a = np.load(T.RUNS / FROZEN[tag] / f"{T._key(seq)}.npz")
            b = np.load(T.RUNS / f"P-noguard-{tag}" / f"{T._key(seq)}.npz")
            for track in ("causal", "final"):
                same = np.isfinite(a[track]) == np.isfinite(b[track])
                assert same.all(), (tag, seq, track)
                d = np.nan_to_num(np.abs(a[track] - b[track]))
                worst = max(worst, float(d.max()))
                frames += len(a[track])
        out[tag] = {"frames": frames, "largest_matrix_difference": worst}
    return out


def main() -> None:
    import ts_worldcup as T
    from guard_evidence import _grid_error
    from hbench import metrics

    record = {"noguard_equals_frozen_on_single_sequences": check_noguard()}
    pairs = T.cut_pairs()
    rows = [f"P-gdiag-{t}" for t in TAGS] + [f"P-noguard-{t}" for t in TAGS] + ["B0"]
    post = {r: {"causal": [], "final": []} for r in rows}
    away = {r: {} for r in rows}
    final_same = {t: True for t in TAGS}
    decided = {t: [] for t in TAGS}
    size = (T.WIDTH, T.HEIGHT)
    for a, b in pairs:
        name = T.cut_name(a, b)
        truth = metrics.clip_truth(T.cut_clip(a, b))
        cut = len(T.truth(a))
        away_truth = _away(truth, cut)
        tracks = {r: np.load(T.RUNS / r / "cuts" / f"{name}.npz") for r in rows}
        for r in rows:
            t = tracks[r]
            for track in ("causal", "final"):
                e = _frame_errors(truth, t[track], t["fresh"], t["confidence"])
                post[r][track].append(e[cut : cut + T.POST_CUT])
            values, _ = metrics.score_clip(
                away_truth, t["causal"], t["fresh"], t["confidence"]
            )
            away[r][name] = {
                "causal": {
                    k: values.get(k) for k in ("A2_auc5", "A3_p90", "D1_p95", "D1b_p95")
                }
            }
        for tag in TAGS:
            g, n = tracks[f"P-gdiag-{tag}"], tracks[f"P-noguard-{tag}"]
            final_same[tag] &= bool(
                np.array_equal(g["final"], n["final"], equal_nan=True)
            )
            log = GUARD_LOG / f"P-gdiag-{tag}" / "ts-worldcup-cuts" / f"{name}.npz"
            if not log.exists():
                continue
            d = np.load(log)
            for k in range(len(d["index"])):
                f = int(d["index"][k])
                if not cut <= f < cut + T.POST_CUT:
                    continue
                e_p = _grid_error(d["prediction"][k], truth.grid_px[f], size)
                e_f = _grid_error(d["fit"][k], truth.grid_px[f], size)
                predicted = bool(d["share_prediction"][k] >= d["share_fit"][k])
                decided[tag].append({"clip": name, "frame_after_cut": f - cut, "share_prediction": float(d["share_prediction"][k]),
                                     "share_fit": float(d["share_fit"][k]), "returned": "prediction" if predicted else "fit",
                                     "error_prediction_m": e_p, "error_fit_m": e_f,
                                     "hidden": bool(predicted and np.isfinite([e_p, e_f]).all() and e_f < e_p - 1.0)})  # fmt: skip
    pooled = {
        r: {tr: _pooled(np.concatenate(post[r][tr])) for tr in ("causal", "final")}
        for r in rows
    }
    verdict_parts = {}
    for tag in TAGS:
        g, n = f"P-gdiag-{tag}", f"P-noguard-{tag}"
        pg, pn = pooled[g]["causal"], pooled[n]["causal"]
        c1 = pg["auc5"] >= pn["auc5"] - 0.005 and pg["p90"] <= 1.05 * pn["p90"]
        hidden = sum(x["hidden"] for x in decided[tag])
        c2 = hidden <= 0.01 * len(decided[tag])
        per_g = {c: {"causal": away[g][c]["causal"]} for c in away[g]}
        per_n = {c: {"causal": away[n][c]["causal"]} for c in away[n]}
        diffs = {
            k: T._paired(per_n, per_g, "causal", k)
            for k in ("D1b_p95", "D1_p95", "A2_auc5", "A3_p90")
        }
        changed = sum(
            any(
                per_g[c]["causal"][k] != per_n[c]["causal"][k]
                for k in per_g[c]["causal"]
            )
            for c in per_g
        )
        worst_g = max(
            v["causal"]["D1b_p95"]
            for v in per_g.values()
            if v["causal"]["D1b_p95"] is not None
        )
        worst_n = max(
            v["causal"]["D1b_p95"]
            for v in per_n.values()
            if v["causal"]["D1b_p95"] is not None
        )
        c3 = (diffs["D1b_p95"]["low"] <= 0 and diffs["D1_p95"]["low"] <= 0 and diffs["A2_auc5"]["diff"] >= -0.020
              and diffs["A3_p90"]["diff"] <= 0.243 and worst_g <= worst_n + 0.005)  # fmt: skip
        verdict_parts[tag] = {"final_identical": final_same[tag], "post_cut_guard": pg, "post_cut_noguard": pn,
                              "1_post_cut": bool(c1), "decided_post_cut_frames": len(decided[tag]),
                              "prediction_returned": sum(x["returned"] == "prediction" for x in decided[tag]),
                              "hidden": hidden, "2_hidden": bool(c2), "away_differences": diffs,
                              "away_clips_changed": changed, "worst_away_d1b": [worst_n, worst_g], "3_away": bool(c3)}  # fmt: skip
    if not all(v["final_identical"] for v in verdict_parts.values()):
        verdict = "stop: final differs with and without the guard"
    else:
        ok = all(
            v["1_post_cut"] and v["2_hidden"] and v["3_away"]
            for v in verdict_parts.values()
        )
        verdict = "the guard stays" if ok else "the guard is removed"
    record |= {"rule": "GUARD_RULE.md part 3", "cuts": len(pairs), "pooled_post_cut": pooled,
               "by_weights": verdict_parts, "decided_post_cut": decided, "verdict": verdict}  # fmt: skip
    out = T.OUT
    (out / "cuts.json").write_text(json.dumps(record, indent=1) + "\n")
    md = [f"Verdict: **{verdict}**", "",
          "| weights | final identical | post-cut AUC5 no guard → guard | post-cut p90 (m) no guard → guard | 1 | decided post-cut frames | prediction returned | hidden | 2 | away: clips changed | away D1b diff [95 %] | away D1 diff [95 %] | away AUC5 / p90 diff | worst away D1b no guard → guard | 3 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for tag, v in verdict_parts.items():
        d = v["away_differences"]
        md.append(f"| {tag} | {v['final_identical']} | {v['post_cut_noguard']['auc5']:.4f} → {v['post_cut_guard']['auc5']:.4f} | "
                  f"{v['post_cut_noguard']['p90']:.3f} → {v['post_cut_guard']['p90']:.3f} | {v['1_post_cut']} | {v['decided_post_cut_frames']} | "
                  f"{v['prediction_returned']} | {v['hidden']} | {v['2_hidden']} | {v['away_clips_changed']} | "
                  f"{d['D1b_p95']['diff']:+.4f} [{d['D1b_p95']['low']:+.4f}, {d['D1b_p95']['high']:+.4f}] | "
                  f"{d['D1_p95']['diff']:+.4f} [{d['D1_p95']['low']:+.4f}, {d['D1_p95']['high']:+.4f}] | "
                  f"{d['A2_auc5']['diff']:+.4f} / {d['A3_p90']['diff']:+.4f} | {v['worst_away_d1b'][0]:.3f} → {v['worst_away_d1b'][1]:.3f} | {v['3_away']} |")  # fmt: skip
    md += [
        "",
        "First second after the cut, pooled over the 85 cuts:",
        "",
        "| row | track | frames | AUC5 | p90 (m) |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        for tr in ("causal", "final"):
            p = pooled[r][tr]
            md.append(
                f"| {r} | {tr} | {p['frames']} | {p['auc5']:.4f} | {p['p90']:.3f} |"
            )
    md += ["", "Every post-cut frame the filter rejected without a reset:", "",
           "| weights | clip | frame after cut | share prediction | share fit | returned | error prediction (m) | error fit (m) | hidden |",
           "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for tag in TAGS:
        for x in decided[tag]:
            md.append(f"| {tag} | {x['clip']} | {x['frame_after_cut']} | {x['share_prediction']:.3f} | {x['share_fit']:.3f} | {x['returned']} | "
                      f"{x['error_prediction_m']:.2f} | {x['error_fit_m']:.2f} | {x['hidden']} |")  # fmt: skip
    (out / "cuts.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:12]))
    print(json.dumps(record["noguard_equals_frozen_on_single_sequences"]))


if __name__ == "__main__":
    main()
