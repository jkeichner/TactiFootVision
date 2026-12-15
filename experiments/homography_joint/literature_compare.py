"""The literature's homography metrics for ``LITERATURE_COMPARE.md``: ``literature_compare.py tswc | tswc-recheck | wc14-check | wc14-run ROW ... | wc14-score | table``.

**The metrics** are KpSFR's (Chu et al., CVPRW 2022), vendored unchanged in
``reference/kpsfr_metrics_3d4b796.py``; PnLCalib / NBJW evaluate with the same
functions. Every matrix is first put in their form: 1280 x 720 image pixels
to the template in yards (114.83 x 74.37, origin at a corner). Ours map 1080p
pixels to corner metres, so ``H = inv(TO_METRES) @ M @ inv(FROM_1080)``
(``ts_worldcup.py``); ``tswc`` checks that the truth goes there and back exactly.

Per frame: IoU_part, IoU_whole, the projection error (2,500 random pixels in
the truth's visible pitch, both matrices into the template, points that both
keep inside the field; mean distance) and the reprojection error (the 13 x 7
template grid into the image through both inverses, points inside the frame
for both, mean pixel distance / 720). The projection error is given three
ways from the same points: ``proj_kpsfr`` as KpSFR computes and prints it (the
template scaled to 100 x 60 "metres"), ``proj_nbjw`` = that x 0.9144 as NBJW
prints it, ``proj_m`` the same points' distance in true metres (yards x 0.9144,
114.83 yd = 105 m). ``random`` is seeded per frame by its index, so every row
and track samples the same points on the same frame (KpSFR does not seed it).

Aggregation as the papers: mean and median over frames that have a matrix
(KpSFR ``np.nanmean``; NBJW drops missed frames and reports completeness); a
metric that is undefined on a frame (no kept point) is NaN and left out, as
KpSFR. ``answered`` is the share of frames with a matrix. A frame whose
matrix the reference code cannot use (singular) counts as a failure.

**TS-WorldCup** (``tswc``): the saved tracks of B0 and P-final (seed 0,
``causal`` and ``final``) from ``ts_worldcup.py run``; the published test split
(``test.txt``, 10 sequences) and all 43 sequences. ``tswc-recheck`` (GPU) reruns
P-final with the current code on every ninth sequence against the saved track,
which an earlier commit produced.

**WorldCup 2014** (``wc14-*``): Homayounfar et al.'s 186 test images
(``soccer_data.tar.gz`` from nhoma.github.io, sha256 in
``results/literature/wc14_data.json``), 1280 x 720 with a ``.homographyMatrix``
each in the same convention. ``wc14-check`` proves the convention as
``ts_worldcup.py check`` does. ``wc14-run`` runs a harness row on each image
as a one-frame clip (resized to 1920 x 1080; no previous matrix, so no filter
and no track) and scores its ``causal`` matrix, the frame's own estimate. B0's
``final`` re-smooths even a single frame (its ``finish``), so it is kept
beside (``ROW-final.npz``) and the record counts the images where it differs;
P-final's ``final`` is its ``causal`` on one frame. B0 runs with
``--checkout`` of ``hjoint-g-cost``, as on TS-WorldCup.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

import ts_worldcup as tw  # noqa: E402
from reference import kpsfr_metrics_3d4b796 as km  # noqa: E402

OUT = HERE / "results" / "literature"
STORE = Path("/mnt/storage/tactifoot_research/homography_bench")
WC14 = STORE / "external" / "worldcup2014"
WC14_TEST = WC14 / "x" / "raw" / "test"
WC14_RUNS = STORE / "joint" / "wc14" / "runs"
TO_KPSFR_FROM_1080 = np.diag([1920 / 1280, 1080 / 720, 1.0])
YARD = 0.9144
METRICS = ("iou_part", "iou_whole", "proj_kpsfr", "proj_nbjw", "proj_m", "reproj")
ROWS = ("B0", "P-final")
TRACKS = ("causal", "final")
WORKERS = 4


def to_kpsfr(m: np.ndarray) -> np.ndarray:
    """Our 1080p pixels -> corner metres matrix as KpSFR's 1280 x 720 pixels -> yards."""
    h = np.linalg.inv(tw.TO_METRES) @ m @ TO_KPSFR_FROM_1080
    return h / h[2, 2]


def frame_metrics(job: tuple) -> dict:
    """The six values for one frame; ``job`` = (seed, predicted H or None, truth H), both in KpSFR's form."""
    seed, pred, gt = job
    out = dict.fromkeys(METRICS, float("nan"))
    if pred is None or not np.isfinite(pred).all():
        return out | {"answered": False}
    try:
        np.linalg.inv(pred)
    except np.linalg.LinAlgError:
        return out | {"answered": False}
    random.seed(seed)
    out["iou_part"] = km.calc_iou_part(pred, gt)
    out["iou_whole"] = km.calc_iou_whole_with_poly(pred, gt)
    p, g_pts, p_pts = km.calc_proj_error(pred, gt, return_points=True)
    out["proj_kpsfr"] = float(p)
    out["proj_nbjw"] = float(p) * YARD
    if g_pts.size:
        to_yd = np.array([115 / 100, 74 / 60])  # undo KpSFR's 100 x 60 scaling
        out["proj_m"] = float(
            np.linalg.norm((g_pts - p_pts) * to_yd, axis=1).mean() * YARD
        )
    out["reproj"] = float(km.calc_reproj_error(pred, gt))
    return out | {"answered": True}


def aggregate(values: list[dict]) -> dict:
    """Mean and median over answered frames (NaN left out, as KpSFR); answered share; NaN counts."""
    ans = [v for v in values if v["answered"]]
    out = {
        "frames": len(values),
        "answered": len(ans) / len(values) if values else float("nan"),
    }
    for k in METRICS:
        x = np.array([v[k] for v in ans], float)
        out[k] = {
            "mean": float(np.nanmean(x)) if np.isfinite(x).any() else None,
            "median": float(np.nanmedian(x)) if np.isfinite(x).any() else None,
            "undefined": int((~np.isfinite(x)).sum()),
        }
    # failures counted: an unanswered frame scores IoU 0 and an infinite error (medians only for errors)
    n_fail = len(values) - len(ans)
    if n_fail:
        worst = {}
        for k in ("iou_part", "iou_whole"):
            x = np.array([v[k] for v in ans] + [0.0] * n_fail, float)
            worst[k] = {
                "mean": float(np.nanmean(x)),
                "median": float(np.nanmedian(x)),
            }
        for k in ("proj_kpsfr", "proj_nbjw", "proj_m", "reproj"):
            x = np.array([v[k] for v in ans] + [np.inf] * n_fail, float)
            worst[k] = {"median": float(np.median(x[~np.isnan(x)]))}
        out["failures_counted"] = worst
    return out


def _pool_map(jobs: list) -> list[dict]:
    with Pool(WORKERS) as pool:
        return pool.map(frame_metrics, jobs, chunksize=16)


# ---------------------------------------------------------------- TS-WorldCup


def _tswc_truth(seq: str) -> list[np.ndarray]:
    files = sorted(
        (tw.DATA / "Annotations" / "80_95" / seq).glob("IMG_*_homography.npy")
    )
    return [np.load(f) / np.load(f)[2, 2] for f in files]


def tswc() -> dict:
    """Both rows and tracks on the test split and on all sequences; ``results/literature/tswc.json``."""
    seqs = tw.sequences()
    test = set((tw.DATA / "test.txt").read_text().split())
    assert test <= set(seqs), "test.txt names a sequence we do not have"
    truths = {s: _tswc_truth(s) for s in seqs}
    # the conversion round trip: our truth back to KpSFR's form is their file
    for s in seqs:
        for h, m in zip(truths[s], tw.truth(s), strict=True):
            assert np.allclose(to_kpsfr(m), h, rtol=1e-9, atol=1e-9)
    offsets = np.cumsum([0] + [len(truths[s]) for s in seqs])
    per = {}
    for row in ROWS:
        for track in TRACKS:
            jobs = []
            for i, s in enumerate(seqs):
                t = np.load(tw.RUNS / row / f"{tw._key(s)}.npz")
                assert len(t[track]) == len(truths[s]), s
                for j, (m, h) in enumerate(zip(t[track], truths[s], strict=True)):
                    pred = to_kpsfr(m) if np.isfinite(m).all() else None
                    jobs.append((int(offsets[i] + j), pred, h))
            started = time.perf_counter()
            per[f"{row}/{track}"] = _pool_map(jobs)
            print(row, track, round(time.perf_counter() - started, 1), "s", flush=True)
    fresh = {
        row: {
            split: float(
                np.mean(
                    np.concatenate(
                        [
                            np.load(tw.RUNS / row / f"{tw._key(s)}.npz")["fresh"]
                            for s in seqs
                            if split == "all" or s in test
                        ]
                    )
                )
            )
            for split in ("test", "all")
        }
        for row in ROWS
    }
    in_test = np.concatenate([[s in test] * len(truths[s]) for s in seqs])
    summary = {}
    for key, values in per.items():
        summary[key] = {
            "test": aggregate([v for v, k in zip(values, in_test, strict=True) if k]),
            "all": aggregate(values),
        }
    record = {
        "data": "TS-WorldCup (KpSFR), 43 sequences; test = test.txt",
        "test_sequences": sorted(test),
        "frames": {"test": int(in_test.sum()), "all": int(len(in_test))},
        "runs": {
            row: json.loads((tw.RUNS / row / "run.json").read_text()) for row in ROWS
        },
        "fresh_share_causal": fresh,
        "metrics": "reference/kpsfr_metrics_3d4b796.py (KpSFR 3d4b796)",
        "summary": summary,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tswc.json").write_text(json.dumps(record, indent=1) + "\n")
    np.savez_compressed(
        STORE / "joint" / "literature_tswc_per_frame.npz",
        **{
            f"{key}/{m}": np.array([v[m] for v in values], float)
            for key, values in per.items()
            for m in (*METRICS, "answered")
        },
    )
    return record


def tswc_recheck() -> None:
    """P-final with the current code on every ninth sequence against the saved track; ``results/literature/tswc_recheck.json``."""
    from hbench import paths, runner
    from hbench.method import ClipInfo, Inputs

    method = runner.get("P-final")
    out = {}
    for seq in tw.sequences()[::9]:
        frames = [tw.read_frame(q) for q in tw.frame_paths(seq)]
        boxes = [np.zeros((0, 4), np.float32)] * len(frames)
        info = ClipInfo("ts-worldcup", seq, len(frames), tw.WIDTH, tw.HEIGHT, tw.FPS, Inputs(nets=object()))  # fmt: skip
        t = runner.run_frames(method, info, frames.__getitem__, boxes.__getitem__)
        old = np.load(tw.RUNS / "P-final" / f"{tw._key(seq)}.npz")
        out[seq] = {k: float(np.nanmax(np.abs(t[k] - old[k]))) for k in TRACKS}
    record = {"row": "P-final", "commit": paths.git_commit(),
              "saved_run_commit": json.loads((tw.RUNS / "P-final" / "run.json").read_text())["commit"],
              "max_abs_difference": out}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tswc_recheck.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


# ---------------------------------------------------------------- WorldCup 2014


def wc14_images() -> list[str]:
    return sorted(
        (p.stem for p in WC14_TEST.glob("*.homographyMatrix")), key=lambda s: int(s)
    )


def wc14_truth(name: str) -> np.ndarray:
    h = np.loadtxt(WC14_TEST / f"{name}.homographyMatrix")
    return h / h[2, 2]


def wc14_check() -> None:
    """The convention: the markings under the converted truth on six images, and the white-pixel overlap of all 186."""
    import cv2

    names = wc14_images()
    sizes = {cv2.imread(str(WC14_TEST / f"{n}.jpg")).shape[:2] for n in names}
    assert sizes == {(720, 1280)}, sizes
    ours = {n: tw.TO_METRES @ wc14_truth(n) @ tw.FROM_1080 for n in names}
    overlap = {"truth": [], "shift_x2m": [], "shift_y2m": []}
    for n in names:
        image = tw.read_frame(WC14_TEST / f"{n}.jpg")
        for key, shift in (
            ("truth", (0, 0)),
            ("shift_x2m", (2, 0)),
            ("shift_y2m", (0, 2)),
        ):
            overlap[key].append(tw._white_overlap(ours[n], image, shift))
    tiles = []
    for n in names[:: len(names) // 6][:6]:
        image = tw.read_frame(WC14_TEST / f"{n}.jpg")
        for pts in tw._marking_points():
            xy, keep = tw._project(ours[n], pts)
            for run in np.split(np.arange(len(xy)), np.flatnonzero(~keep)):
                run = run[keep[run]]
                if len(run) > 1:
                    cv2.polylines(image, [np.round(xy[run]).astype(np.int32)], False, (0, 0, 255), 2)  # fmt: skip
        cv2.putText(image, f"WC14 test {n}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)  # fmt: skip
        tiles.append(cv2.resize(image, (960, 540)))
    sheet = np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, 6, 2)])
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(OUT / "wc14_conversion_check.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85]
    )
    archive = WC14 / "soccer_data.tar.gz"
    o = {k: np.array(v, float) for k, v in overlap.items()}
    info = {
        "archive": str(archive),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "source": "https://nhoma.github.io/data/soccer_data.tar.gz (Homayounfar et al., CVPR 2017)",
        "test_images": len(names),
        "white_overlap_mean": {k: float(np.nanmean(v)) for k, v in o.items()},
        "truth_beats_both_shifts": int(
            np.sum(o["truth"] > np.maximum(o["shift_x2m"], o["shift_y2m"]))
        ),
    }
    (OUT / "wc14_data.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


def wc14_run(rows: list[str], device: str) -> None:
    """Each row on every test image as a one-frame clip; ``WC14_RUNS/ROW.npz`` (name -> matrix) with ``ROW.json``."""
    from hbench import networks, paths, runner
    from hbench.method import ClipInfo, Inputs

    names = wc14_images()
    nets = None
    WC14_RUNS.mkdir(parents=True, exist_ok=True)
    for row in rows:
        method = runner.get(row)
        is_b0 = row.startswith("B0")
        if is_b0 and nets is None:
            nets = networks.Networks(device, detector=True)
        started = time.perf_counter()
        tracks, finals = {}, {}
        for n in names:
            frame = tw.read_frame(WC14_TEST / f"{n}.jpg")
            box = nets.people(frame)[0] if is_b0 else np.zeros((0, 4), np.float32)
            info = ClipInfo("wc14-test", n, 1, tw.WIDTH, tw.HEIGHT, tw.FPS,
                            Inputs(nets=nets if is_b0 else object()))  # fmt: skip
            t = runner.run_frames(method, info, [frame].__getitem__, [box].__getitem__)
            tracks[n] = t["causal"][0]
            finals[n] = t["final"][0]
        np.savez_compressed(WC14_RUNS / f"{row}.npz", **tracks)
        np.savez_compressed(WC14_RUNS / f"{row}-final.npz", **finals)
        record = {"row": row, "config": repr(method.config), "commit": paths.git_commit(),
                  "weights": runner._weights_record(method) if hasattr(runner, "_weights_record") else None,
                  "images": len(names), "wall_seconds": round(time.perf_counter() - started, 1),
                  "final_differs_from_causal": sum(not np.allclose(tracks[n], finals[n], equal_nan=True) for n in names)}  # fmt: skip
        (WC14_RUNS / f"{row}.json").write_text(json.dumps(record, indent=1) + "\n")
        print(row, record["wall_seconds"], "s", flush=True)


def wc14_score() -> dict:
    names = wc14_images()
    summary, runs = {}, {}
    for row in ROWS:
        t = np.load(WC14_RUNS / f"{row}.npz")
        jobs = [
            (int(n), to_kpsfr(t[n]) if np.isfinite(t[n]).all() else None, wc14_truth(n))
            for n in names
        ]
        summary[row] = aggregate(_pool_map(jobs))
        runs[row] = json.loads((WC14_RUNS / f"{row}.json").read_text())
    record = {
        "data": "WorldCup 2014 test (Homayounfar et al.), 186 images",
        "runs": runs,
        "metrics": "reference/kpsfr_metrics_3d4b796.py (KpSFR 3d4b796)",
        "summary": summary,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "wc14.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


# ---------------------------------------------------------------- table


def _fmt(v: dict, k: str) -> str:
    if v[k]["mean"] is None:
        return "–"
    if k.startswith("iou"):
        return f"{100 * v[k]['mean']:.1f} / {100 * v[k]['median']:.1f}"
    if k == "reproj":
        return f"{v[k]['mean']:.4f} / {v[k]['median']:.4f}"
    return f"{v[k]['mean']:.2f} / {v[k]['median']:.2f}"


HEAD = (
    "| Row | Answered | IoU_part % | IoU_whole % | Proj. (KpSFR 100×60) | "
    "Proj. ×0.9144 (NBJW) | Proj. true m | Reproj. (/720) |\n"
    "|---|---|---|---|---|---|---|---|\n"
)


def _line(label: str, v: dict) -> str:
    cells = " | ".join(
        _fmt(v, k)
        for k in (
            "iou_part",
            "iou_whole",
            "proj_kpsfr",
            "proj_nbjw",
            "proj_m",
            "reproj",
        )
    )
    return f"| {label} | {100 * v['answered']:.1f} % | {cells} |\n"


def table() -> str:
    """The markdown tables of ``LITERATURE_COMPARE.md`` (mean / median) from the two records."""
    out = []
    ts = json.loads((OUT / "tswc.json").read_text())
    for split in ("test", "all"):
        n = ts["frames"][split]
        out.append(f"TS-WorldCup, {split} ({n} frames):\n\n" + HEAD)
        for key, v in ts["summary"].items():
            out.append(_line(key, v[split]))
        out.append("\n")
    if (OUT / "wc14.json").exists():
        wc = json.loads((OUT / "wc14.json").read_text())
        out.append("WorldCup 2014 test (186 images, single images):\n\n" + HEAD)
        for row, v in wc["summary"].items():
            out.append(_line(row, v))
        out.append("\n")
    text = "".join(out)
    (OUT / "table.md").write_text(text)
    return text


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=(
            "tswc",
            "tswc-recheck",
            "wc14-check",
            "wc14-run",
            "wc14-score",
            "table",
        ),
    )
    p.add_argument("rows", nargs="*")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--checkout",
        type=Path,
        help="wc14-run: the rows with this checkout's harness and package (B0)",
    )
    args = p.parse_args()
    if args.checkout is not None:
        sys.path[:0] = [
            str(args.checkout / "experiments" / "homography_bench"),
            str(args.checkout / "src"),
        ]
    if args.command == "tswc":
        tswc()
        print(table())
    elif args.command == "tswc-recheck":
        tswc_recheck()
    elif args.command == "wc14-check":
        wc14_check()
    elif args.command == "wc14-run":
        wc14_run(args.rows, args.device)
    elif args.command == "wc14-score":
        wc14_score()
        print(table())
    else:
        print(table())


if __name__ == "__main__":
    main()
