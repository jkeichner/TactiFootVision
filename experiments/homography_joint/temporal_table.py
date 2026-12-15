"""The temporal-layer table split by camera motion (copied from research/homography-ptz 676b12a): ``temporal_table.py NAME=METHOD:TRACK ...``.

For each row (a method's ``causal`` or ``final`` track on GSR valid), pooled over frames:

- AUC5 term ``max(0, 1 - e/5)`` (failed = 0) on ``feet`` truth frames, and D1b p95 over the
  15 D1 points of the triples every row has a value for (shared triples);
- by thirds of the true camera motion (``metrics.clip_truth``'s ``motion``: mean image motion of
  the D1 points over 5 frames under GSR's camera; tertiles over all frames of GSR valid), the
  first second of each clip (frames 0-24), and the first second after the cut in the 20 frozen
  C5 pairs (the second clip's frames 0-24, from the pair runs).

Pooled numbers, not the harness's per-clip means: a diagnostic beside the scored table.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "homography_bench"))
from hbench import data, frozen, metrics, runner  # noqa: E402


def _rows(spec):
    out = []
    for item in spec:
        name, rest = item.split("=")
        method, track = rest.split(":")
        out.append((name, method, track))
    return out


def _clip(args):
    rows, clip, pair = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    second = pair[1] if pair else clip
    truth = metrics.clip_truth(data.read_gsr("valid", second))
    n = truth.clip.n
    name = "+".join(pair) if pair else clip
    offset = frozen.CUT_TAIL if pair else 0
    res = {}
    for label, method, track in rows:
        m = runner.load_tracks(method, "valid", name)[track][offset : offset + n]
        _, detail = metrics.score_clip(truth, m, None, None)
        e = np.full(n, np.nan)
        failed = np.zeros(n, bool)
        e[detail["frames"]] = detail["e_f"]
        failed[detail["frames"]] = detail["failed"]
        _, d1b = metrics.jitter(m, truth, failed)
        res[label] = (e, failed, d1b)
    frames = np.flatnonzero(truth.truth_frames)
    return name, {
        "frames": frames,
        "motion": truth.motion,
        "res": res,
        "pair": bool(pair),
    }


def main() -> None:
    rows = _rows(sys.argv[1:])
    clips = data.gsr_clips("valid")
    pairs = [tuple(p) for p in frozen.load()["cut_pairs"]]
    tasks = [(rows, c, None) for c in clips] + [(rows, None, p) for p in pairs]
    with ProcessPoolExecutor(4) as pool:
        out = dict(pool.map(_clip, tasks))
    motion = np.concatenate(
        [v["motion"][v["frames"]] for v in out.values() if not v["pair"]]
    )
    edges = np.nanpercentile(motion, [100 / 3, 200 / 3])
    print(f"motion tertile edges (px over 5 frames): {edges.round(1)}")

    def masks(v):
        n = len(v["motion"])
        t = np.arange(n)
        mo = v["motion"]
        if v["pair"]:
            return {"after cut (1 s)": t < 25}
        return {
            "all": np.ones(n, bool),
            "slow third": mo < edges[0],
            "middle third": (mo >= edges[0]) & (mo < edges[1]),
            "fast third": mo >= edges[1],
            "first second": t < 25,
        }

    buckets = (
        "all",
        "slow third",
        "middle third",
        "fast third",
        "first second",
        "after cut (1 s)",
    )
    table = {
        b: {label: {"auc": [], "d1b": []} for label, _, _ in rows} for b in buckets
    }
    for v in out.values():
        frames = set(v["frames"].tolist())
        res = v["res"]
        labels = list(res)
        shared = np.ones_like(next(iter(res.values()))[2], bool)
        for label in labels:
            shared &= np.isfinite(res[label][2])
        for bucket, mask in masks(v).items():
            sel_frames = [t for t in range(len(mask)) if mask[t] and t in frames]
            tri = np.flatnonzero(mask[1:-1])  # triple t has its centre at frame t + 1
            for label in labels:
                e, failed, d1b = res[label]
                auc = np.where(
                    failed[sel_frames], 0.0, np.maximum(0.0, 1 - e[sel_frames] / 5)
                )
                table[bucket][label]["auc"].append(auc)
                table[bucket][label]["d1b"].append(d1b[tri][shared[tri]])
    head = "| bucket | " + " | ".join(label for label, _, _ in rows) + " |"
    print(head)
    print("|" + "---|" * (len(rows) + 1))
    for b in buckets:
        cells = []
        for label, _, _ in rows:
            auc = (
                np.concatenate(table[b][label]["auc"])
                if table[b][label]["auc"]
                else np.zeros(0)
            )
            d1b = (
                np.concatenate(table[b][label]["d1b"])
                if table[b][label]["d1b"]
                else np.zeros(0)
            )
            if not len(auc):
                cells.append("–")
                continue
            cells.append(f"{auc.mean():.3f} / {np.percentile(d1b, 95):.3f}")
        print(f"| {b} (AUC5 / D1b p95 m) | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
