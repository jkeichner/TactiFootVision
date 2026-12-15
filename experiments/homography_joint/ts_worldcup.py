"""TS-WorldCup as an external check (``GUARD_RULE.md``): ``ts_worldcup.py check | run ROW ... | score ROW ... | table``.

**The data.** TS-WorldCup (Chu et al., CVsports 2022, ``ericsujw/KpSFR``):
43 broadcast sequences of the 2014 and 2018 World Cups, 80 to 95 frames
each, 3,812 frames at 1280 x 720 with a homography per frame. Stored under
``<store>/external/ts_worldcup/TS-WorldCup`` (archive sha256 in
``results/ts_worldcup/data.json``). Nothing in this project has read it
before.

**The conversion.** A file's matrix maps 1280 x 720 image pixels to the
template in yards (114.83 x 74.37, origin at a corner; KpSFR's
``utils.gen_im_partial_grid`` projects the template with its inverse). Each
frame is resized to 1920 x 1080 before any method sees it, so the
harness's fixed image points (D1) and sizes hold, and the truth becomes
``diag(105 / 114.83, 68 / 74.37, 1) @ H @ diag(1280 / 1920, 720 / 1080, 1)``:
1080p pixels to corner metres, the harness's convention. The near
touchline is y = 68 m, as GSR's. ``check`` proves it on a contact sheet: the
pitch markings projected with the converted truth onto six frames.

**The frame rate.** Not stated by the dataset. Consecutive frames move 8.0 px
(median, 1080p, the D1 points) against 9.0 px for GSR valid at 25 fps, so
they are consecutive broadcast frames; 25 fps is assumed (one filter step
per frame).

**The truth for scoring.** There are no people. Each sequence becomes a
``GsrClip`` whose "people" are the points of the harness's pitch grid
(``metrics.GRID``, 22 x 15 over 105 x 68 m) that the truth puts inside the
frame, as zero-size boxes at their pixels, one track per grid point. The
frozen ``metrics.score_clip`` then scores unchanged: A2 AUC5 and A3 p90
become the position error of the visible grid points (the A3b grid
statistic with failures counted, at 10 m), D1 is jitter against the truth
on consecutive frames, D1b is truth-free jitter, and C1 is availability.
There is no line-label truth (B1 is not scored) and no motion of people (F
is meaningless and not reported). Values are per sequence, then the mean
over sequences, as ``METRICS.md``.

**Running.** ``run`` runs harness rows live on the resized frames (the
networks for real: B0 needs the keypoint model and the detector, which only
the code before the port has, so B0 runs from the checkout ``hjoint-g-cost``)
and stores each sequence's ``causal`` and ``final`` tracks under
``<joint>/ts_worldcup/runs/ROW``.
"""

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

ROOT = Path("/mnt/storage/tactifoot_research/homography_bench/external/ts_worldcup")
DATA = ROOT / "TS-WorldCup"
ARCHIVE = ROOT / "TS-WorldCup.zip"
OUT = HERE / "results" / "ts_worldcup"
WIDTH, HEIGHT, FPS = 1920, 1080, 25.0
TO_METRES = np.diag([105 / 114.83, 68 / 74.37, 1.0])
FROM_1080 = np.diag([1280 / WIDTH, 720 / HEIGHT, 1.0])


def sequences() -> list[str]:
    """The 43 sequences as ``side/name``, sorted."""
    return sorted(
        str(Path(p).relative_to(DATA / "Annotations" / "80_95"))
        for p in glob.glob(str(DATA / "Annotations" / "80_95" / "*" / "*"))
    )


def frame_paths(seq: str) -> list[Path]:
    return sorted((DATA / "Dataset" / "80_95" / seq).glob("IMG_*.jpg"))


def truth(seq: str) -> list[np.ndarray]:
    """Per frame: 1080p pixels -> corner metres."""
    files = sorted((DATA / "Annotations" / "80_95" / seq).glob("IMG_*_homography.npy"))
    return [TO_METRES @ np.load(f) @ FROM_1080 for f in files]


def read_frame(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path))
    return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)


def clip(seq: str):
    """A ``GsrClip`` whose people are the visible grid points under the truth (see the module)."""
    return _clip(seq, truth(seq), frame_paths(seq))


CUT_OFFSET = 21  # GUARD_RULE.md part 3: pass 2 joins s_i to s_(i + 21) mod 43
POST_CUT = 25  # frames: the first second after a cut


def cut_pairs() -> list[tuple[str, str]]:
    """The 85 cuts of ``GUARD_RULE.md`` part 3: each sequence then the next (42), then each then the 21st after it (43)."""
    s = sequences()
    n = len(s)
    return [(s[i], s[i + 1]) for i in range(n - 1)] + [
        (s[i], s[(i + CUT_OFFSET) % n]) for i in range(n)
    ]


def cut_name(a: str, b: str) -> str:
    return f"{_key(a)}+{_key(b)}"


def cut_clip(a: str, b: str):
    """The cut clip: every frame of ``a`` then every frame of ``b``, with their truth; the cut is at ``len(truth(a))``."""
    return _clip(cut_name(a, b), truth(a) + truth(b), frame_paths(a) + frame_paths(b))


def _clip(name: str, cams: list, paths: list):
    from hbench import data, geometry, metrics

    n = len(cams)
    rows = []
    for t, cam in enumerate(cams):
        xy, ok = geometry.to_image(cam, metrics.GRID, (WIDTH, HEIGHT))
        keep = geometry.in_frame(xy, ok, (WIDTH, HEIGHT))
        for k in np.flatnonzero(keep):
            u, v = xy[k]
            rows.append((t, k, u, v, u, v, *metrics.GRID[k]))
    r = np.array(rows, float).reshape(-1, 8)
    return data.GsrClip(
        name=name, game=name, n=n,
        labelled=np.ones(n, bool), person_frame=r[:, 0].astype(int), person_track=r[:, 1].astype(int),
        person_box=r[:, 2:6], person_pitch=r[:, 6:8], camera=cams, camera_residual=np.zeros(n),
        lines=[{} for _ in range(n)], key_frames=np.zeros(n, bool), width=WIDTH, height=HEIGHT, fps=FPS,
        frame_paths=list(paths),
    )  # fmt: skip


def _marking_points(step: int = 200) -> list[np.ndarray]:
    """Points along each marking in corner metres; the penalty arcs only outside their box."""
    from tactifoot_vision.pitch.markings import GEOMETRY

    out = []
    for m in GEOMETRY:
        if m.kind == "line":
            out.append(m.start + np.linspace(0, 1, step)[:, None] * (m.end - m.start))
            continue
        a = np.linspace(0, 2 * np.pi, 2 * step)
        c = m.centre + m.radius * np.column_stack([np.cos(a), np.sin(a)])
        if m.centre[0] < 20:
            c = c[c[:, 0] > 16.5]
        elif m.centre[0] > 85:
            c = c[c[:, 0] < 105 - 16.5]
        out.append(c)
    return out


def _project(cam: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pitch points into the 1080p frame of ``cam``: (pixels, on the visible side of the horizon)."""
    g = np.linalg.inv(cam)
    p = np.column_stack([pts, np.ones(len(pts))]) @ g.T
    ground = cam @ [960.0, 1079.0, 1.0]  # the pitch point under the bottom centre
    ref = np.sign((g @ (ground / ground[2]))[2])
    xy = p[:, :2] / p[:, 2:]
    return xy, (p[:, 2] * ref > 0) & (np.abs(xy) < 4000).all(1)


def _white_overlap(cam: np.ndarray, image: np.ndarray, shift=(0.0, 0.0)) -> float:
    """Share of the in-frame marking points (shifted by ``shift`` metres) that fall on white pixels."""
    import cv2

    xy, ok = _project(cam, np.vstack(_marking_points()) + np.asarray(shift))
    ok &= (
        (xy[:, 0] >= 0)
        & (xy[:, 0] < WIDTH - 1)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < HEIGHT - 1)
    )
    if ok.sum() < 50:
        return float("nan")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = cv2.dilate(
        ((hsv[..., 2] > 160) & (hsv[..., 1] < 80)).astype(np.uint8),
        np.ones((7, 7), np.uint8),
    )
    q = np.round(xy[ok]).astype(int)
    return float(white[q[:, 1], q[:, 0]].mean())


def check() -> None:
    """The conversion: the markings under the converted truth drawn on six frames, and their white-pixel overlap."""
    import cv2

    OUT.mkdir(parents=True, exist_ok=True)
    seqs = sequences()
    picks = [
        (seqs[i], j)
        for i, j in ((0, 0), (8, 40), (17, 80), (22, 10), (27, 45), (42, 85))
    ]
    tiles = []
    for seq, j in picks:
        cams, paths = truth(seq), frame_paths(seq)
        j = min(j, len(cams) - 1)
        image = read_frame(paths[j])
        for pts in _marking_points():
            xy, keep = _project(cams[j], pts)
            for run in np.split(np.arange(len(xy)), np.flatnonzero(~keep)):
                run = run[keep[run]]
                if len(run) > 1:
                    cv2.polylines(
                        image,
                        [np.round(xy[run]).astype(np.int32)],
                        False,
                        (0, 0, 255),
                        2,
                    )
        cv2.putText(
            image,
            f"{seq} frame {j + 1}",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.6,
            (255, 255, 255),
            4,
        )
        tiles.append(cv2.resize(image, (960, 540)))
    sheet = np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, 6, 2)])
    cv2.imwrite(
        str(OUT / "conversion_check.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85]
    )
    # every sequence's middle frame: the truth against the truth shifted by 2 m along and across
    overlap = {"truth": [], "shift_x2m": [], "shift_y2m": []}
    for seq in seqs:
        cams = truth(seq)
        j = len(cams) // 2
        image = read_frame(frame_paths(seq)[j])
        for key, shift in (
            ("truth", (0, 0)),
            ("shift_x2m", (2, 0)),
            ("shift_y2m", (0, 2)),
        ):
            overlap[key].append(_white_overlap(cams[j], image, shift))
    info = {
        "archive": str(ARCHIVE),
        "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "source": "https://cgv.cs.nthu.edu.tw/KpSFR_data/TS-WorldCup.zip (linked from github.com/ericsujw/KpSFR)",
        "sequences": len(seqs),
        "frames": sum(len(truth(s)) for s in seqs),
        "contact_sheet": [f"{s} frame {j + 1}" for s, j in picks],
        "white_overlap_middle_frames": {
            k: float(np.nanmean(v)) for k, v in overlap.items()
        },
        "white_overlap_truth_beats_both_shifts": int(
            sum(
                t > max(a, b)
                for t, a, b in zip(
                    overlap["truth"],
                    overlap["shift_x2m"],
                    overlap["shift_y2m"],
                    strict=True,
                )
                if np.isfinite([t, a, b]).all()
            )
        ),  # fmt: skip
    }
    (OUT / "data.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


RUNS = Path("/mnt/storage/tactifoot_research/homography_bench/joint/ts_worldcup/runs")
GUARDED = {
    "P-final": "P-final-guard",
    "P-final-seed1": "P-final-seed1-guard",
    "P-final-seed2": "P-final-seed2-guard",
    "P-final-gweights": "P-final-gweights-guard",
}


def _key(seq: str) -> str:
    return seq.replace("/", "__")


def run(rows: list[str], device: str, cuts: bool = False) -> None:
    """Each row live on every sequence's resized frames (``cuts``: every cut clip); tracks to ``RUNS/ROW[/cuts]/<unit>.npz`` with ``run.json``."""
    import time

    from hbench import networks, paths, runner
    from hbench.method import ClipInfo, Inputs

    nets = None
    for row in rows:
        method = runner.get(row)
        out = RUNS / row / "cuts" if cuts else RUNS / row
        out.mkdir(parents=True, exist_ok=True)
        units = (
            [(cut_name(a, b), frame_paths(a) + frame_paths(b)) for a, b in cut_pairs()]
            if cuts
            else [(seq, frame_paths(seq)) for seq in sequences()]
        )
        is_b0 = row.startswith("B0")
        if is_b0 and nets is None:
            nets = networks.Networks(device, detector=True)
        started = time.perf_counter()
        for seq, paths_ in units:
            frames = [read_frame(q) for q in paths_]
            if is_b0:
                boxes = [
                    nets.people(f)[0] for f in frames
                ].__getitem__  # xyxy, as the cache holds
            else:
                boxes = [np.zeros((0, 4), np.float32)] * len(frames)
                boxes = boxes.__getitem__
            info = ClipInfo("ts-worldcup-cuts" if cuts else "ts-worldcup", seq, len(frames), WIDTH, HEIGHT, FPS,
                            Inputs(nets=nets if is_b0 else object()))  # fmt: skip
            tracks = runner.run_frames(method, info, frames.__getitem__, boxes)
            np.savez_compressed(out / f"{_key(seq)}.npz", **tracks)
        record = {"row": row, "config": repr(method.config), "commit": paths.git_commit(),
                  "weights": runner._weights_record(method) if hasattr(runner, "_weights_record") else None,
                  "units": len(units), "cuts": cuts, "wall_seconds": round(time.perf_counter() - started, 1)}  # fmt: skip
        (out / "run.json").write_text(json.dumps(record, indent=1) + "\n")
        print(row, record["wall_seconds"], "s", flush=True)


def _score_row(row: str, truths: dict) -> dict:
    from hbench import metrics

    out = {}
    for seq, truth in truths.items():
        t = np.load(RUNS / row / f"{_key(seq)}.npz")
        out[seq] = {}
        for track in ("causal", "final"):
            values, _ = metrics.score_clip(truth, t[track], t["fresh"], t["confidence"])
            out[seq][track] = {k: values.get(k) for k in KEYS}
    return out


KEYS = (
    "A2_auc5",
    "A3_p90",
    "A1_success@1",
    "C1_availability",
    "C2_gross",
    "D1_p95",
    "D1b_p95",
)


def _mean(per: dict, track: str, key: str) -> float:
    return float(np.nanmean([per[s][track][key] for s in per]))


def _paired(a: dict, b: dict, track: str, key: str, draws: int = 2000) -> dict:
    """Difference b - a of the mean over sequences, with a paired bootstrap 95 % interval."""
    seqs = sorted(a)
    d = np.array([b[s][track][key] - a[s][track][key] for s in seqs], float)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)]
    return {
        "diff": float(d.mean()),
        "low": float(np.percentile(boot, 2.5)),
        "high": float(np.percentile(boot, 97.5)),
    }


def score(rows: list[str], suffix: str = "-guard", out_name: str = "") -> None:
    """Score every row; the guard decision of ``GUARD_RULE.md``; ``results/ts_worldcup/scores.json`` and ``table.md``."""
    from hbench import metrics

    truths = {seq: metrics.clip_truth(clip(seq)) for seq in sequences()}
    per = {row: _score_row(row, truths) for row in rows}
    summary = {row: {track: {k: _mean(per[row], track, k) for k in KEYS} for track in ("causal", "final")}
               for row in rows}  # fmt: skip
    for row in rows:
        worst = max(
            per[row],
            key=lambda s: -1.0
            if per[row][s]["causal"]["D1b_p95"] is None
            else per[row][s]["causal"]["D1b_p95"],
        )
        summary[row]["worst_causal_d1b"] = {
            "sequence": worst,
            "d1b_p95": per[row][worst]["causal"]["D1b_p95"],
        }
    decision = {}
    for frozen in GUARDED:
        guard = frozen + suffix
        if frozen not in per or guard not in per:
            continue
        same_final = all(
            np.array_equal(np.load(RUNS / frozen / f"{_key(s)}.npz")["final"],
                           np.load(RUNS / guard / f"{_key(s)}.npz")["final"], equal_nan=True)
            for s in sequences()
        )  # fmt: skip
        j = {
            k: _paired(per[frozen], per[guard], "causal", k)
            for k in ("D1b_p95", "D1_p95", "A2_auc5", "A3_p90")
        }
        c1 = j["D1b_p95"]["low"] <= 0 and j["D1_p95"]["low"] <= 0
        c2 = j["A2_auc5"]["diff"] >= -0.020 and j["A3_p90"]["diff"] <= 0.243
        c3 = (
            summary[guard]["worst_causal_d1b"]["d1b_p95"]
            <= summary[frozen]["worst_causal_d1b"]["d1b_p95"] + 0.005
        )
        decision[frozen] = {"final_identical": same_final, "differences": j, "1_jitter": bool(c1),
                            "2_position": bool(c2), "3_worst": bool(c3)}  # fmt: skip
    complete = len(decision) == len(GUARDED)
    verdict = None
    if complete:
        if not all(d["final_identical"] for d in decision.values()):
            verdict = "stop: final tracks differ"
        else:
            ok = all(
                d["1_jitter"] and d["2_position"] and d["3_worst"]
                for d in decision.values()
            )
            verdict = "adopted" if ok else "rejected"
    record = {"rule": "GUARD_RULE.md", "rows": rows, "summary": summary, "decision": decision,
              "verdict": verdict, "per_sequence": per}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"scores{out_name}.json").write_text(json.dumps(record, indent=1) + "\n")
    md = ["| Row | track | AUC5 (grid) | p90 m | success@1 m | D1 p95 m | D1b p95 m | availability | worst sequence, causal D1b p95 m |",
          "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for row in rows:
        for track in ("causal", "final"):
            v = summary[row][track]
            w = summary[row]["worst_causal_d1b"]
            md.append(f"| {row} | {track} | {v['A2_auc5']:.3f} | {v['A3_p90']:.3f} | {v['A1_success@1']:.3f} | "
                      f"{v['D1_p95']:.3f} | {v['D1b_p95']:.3f} | {v['C1_availability']:.3f} | "
                      f"{(w['sequence'].split('/')[1] + ' ' + format(w['d1b_p95'], '.3f')) if track == 'causal' else ''} |")  # fmt: skip
    md += ["", "| weights | final identical | D1b p95 diff [95 %] | D1 p95 diff [95 %] | AUC5 diff | p90 diff | 1 | 2 | 3 |",
           "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for frozen, d in decision.items():
        j = d["differences"]
        md.append(f"| {frozen} | {d['final_identical']} | {j['D1b_p95']['diff']:+.4f} [{j['D1b_p95']['low']:+.4f}, {j['D1b_p95']['high']:+.4f}] | "
                  f"{j['D1_p95']['diff']:+.4f} [{j['D1_p95']['low']:+.4f}, {j['D1_p95']['high']:+.4f}] | {j['A2_auc5']['diff']:+.4f} | "
                  f"{j['A3_p90']['diff']:+.4f} | {d['1_jitter']} | {d['2_position']} | {d['3_worst']} |")  # fmt: skip
    md += ["", f"Verdict: **{verdict}**"]
    (OUT / f"table{out_name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("check", "run", "score"))
    p.add_argument("rows", nargs="*")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--guard-suffix",
        default="-guard",
        help="score: the guard row of FROZEN is FROZEN + this",
    )
    p.add_argument(
        "--out-name", default="", help="score: suffix of scores*.json and table*.md"
    )
    p.add_argument(
        "--cuts", action="store_true", help="run: the cut clips of GUARD_RULE.md part 3"
    )
    p.add_argument(
        "--checkout",
        type=Path,
        help="run the rows with this checkout's harness and package (B0)",
    )
    args = p.parse_args()
    if args.checkout is not None:
        sys.path[:0] = [
            str(args.checkout / "experiments" / "homography_bench"),
            str(args.checkout / "src"),
        ]
    if args.command == "check":
        check()
    elif args.command == "run":
        run(args.rows, args.device, args.cuts)
    else:
        score(args.rows, args.guard_suffix, args.out_name)


if __name__ == "__main__":
    main()
