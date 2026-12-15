"""Per-clip metrics of METRICS.md (v1) for one track of matrices.

Conventions where METRICS.md leaves a choice (also in results/BASELINE.md):

* A frame *fails* when its matrix is missing, non-finite or singular, or
  when one of its ``feet`` points lies beyond the matrix's horizon (the side
  the frame's bottom centre is not on). The failure is per frame and used by
  every metric; in a frame that did not fail, a ``grid`` or region point
  beyond the horizon scores 10 m.
* GSR truth frames: labelled, with GSR's camera (rebuilt, see ``data``) and
  at least one person within 3 m of the pitch. ``lines`` truth frames:
  labelled key frames (``data.key_frames``) whose annotation determines a
  homography (``lines.determined``); for B1 a frame also fails when an
  annotated point lies beyond the matrix's horizon.
"""

from dataclasses import dataclass

import numpy as np

from hbench import data, geometry, lines

FAILED_M = 10.0
SUCCESS_M = (0.5, 1.0, 2.0, 5.0)
MIN_FRAMES = 50
TAIL_PENALTY_M = 10.0
GROSS_M = 10.0
OUTAGE_M = 5.0
SPEED_LAG = 2  # frames either side
MAX_SPEED = 12.0
D3_LAG = 5
GRID = geometry.pitch_grid(22, 15)
AREA_GRID = geometry.step_grid(1.0, 0, 105, 0, 68)
_PB_L, _PB_HW = 16.5, 20.16
PENALTY_GRID = np.vstack(
    [
        geometry.step_grid(1.0, 0, _PB_L, 34 - _PB_HW, 34 + _PB_HW),
        geometry.step_grid(1.0, 105 - _PB_L, 105, 34 - _PB_HW, 34 + _PB_HW),
    ]
)
# GSR's main camera is on the y = 68 touchline: the far third is y <= 68 / 3.
FAR_GRID = geometry.step_grid(2.0, 0, 105, 0, 68 / 3)
REGION_MIN_POINTS = 5


def d1_points(size=(data.WIDTH, data.HEIGHT)) -> np.ndarray:
    """5 x 3 fixed image points over the lower 60 % of the frame (cell centres)."""
    w, h = size
    xs = (np.arange(5) + 0.5) / 5 * w
    ys = h * 0.4 + (np.arange(3) + 0.5) / 3 * h * 0.6
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


D1_POINTS = d1_points()


@dataclass
class ClipTruth:
    """What the truth gives per frame, computed once per clip and shared by every track."""

    clip: data.GsrClip
    truth_frames: np.ndarray  # (n,) bool
    feet_px: list  # per frame (k, 2) pixels or None
    feet_xy: list  # per frame (k, 2) truth metres
    feet_rows: list  # per frame row positions into clip.person_*
    grid_px: (
        list  # per frame: (pixels, pitch points) of GSR's camera's visible grid points
    )
    penalty_px: list
    far_px: list
    area_true: list  # per frame bool mask over AREA_GRID, or None
    d1_true: (
        np.ndarray
    )  # (n, 15, 2) camera positions of D1 points, NaN beyond horizon / no camera
    motion: np.ndarray  # (n,) px, NaN when undefined
    line_frames: np.ndarray  # (n,) bool: lines truth frames (key frames, determined)


def _visible(camera, points, size):
    xy, ok = geometry.to_image(camera, points, size)
    keep = geometry.in_frame(xy, ok, size)
    return xy[keep], points[keep]


def clip_truth(clip: data.GsrClip) -> ClipTruth:
    size = (clip.width, clip.height)
    n = clip.n
    truth = np.zeros(n, bool)
    feet_px, feet_xy, feet_rows = [None] * n, [None] * n, [None] * n
    grid_px, penalty_px, far_px, area_true = (
        [None] * n,
        [None] * n,
        [None] * n,
        [None] * n,
    )
    d1_true = np.full((n, len(D1_POINTS), 2), np.nan)
    for t in range(n):
        camera = clip.camera[t]
        if not clip.labelled[t] or camera is None:
            continue
        xy, ok = geometry.to_pitch(camera, D1_POINTS, size)
        d1_true[t][ok] = xy[ok]
        rows = clip.people(t)
        pitch = clip.person_pitch[rows]
        good = np.isfinite(pitch).all(1)
        good[good] = data.on_pitch(pitch[good])
        if not good.any():
            continue
        truth[t] = True
        rows = rows[good]
        box = clip.person_box[rows]
        feet_px[t] = np.column_stack([(box[:, 0] + box[:, 2]) / 2, box[:, 3]])
        feet_xy[t] = clip.person_pitch[rows]
        feet_rows[t] = rows
        grid_px[t] = _visible(camera, GRID, size)
        penalty_px[t] = _visible(camera, PENALTY_GRID, size)
        far_px[t] = _visible(camera, FAR_GRID, size)
        xy, ok = geometry.to_image(camera, AREA_GRID, size)
        area_true[t] = geometry.in_frame(xy, ok, size)
    motion = np.full(n, np.nan)
    for t in range(n - D3_LAG):
        a, b = clip.camera[t], clip.camera[t + D3_LAG]
        if a is None or b is None or not truth[t]:
            continue
        xy, ok = geometry.to_pitch(a, D1_POINTS, size)
        back, ok2 = geometry.to_image(b, xy, size)
        good = ok & ok2
        if good.any():
            motion[t] = np.hypot(*(back[good] - D1_POINTS[good]).T).mean()
    line_frames = np.array(
        [
            bool(
                clip.labelled[t]
                and clip.key_frames[t]
                and lines.determined(clip.lines[t])
            )
            for t in range(n)
        ]
    )
    return ClipTruth(clip, truth, feet_px, feet_xy, feet_rows, grid_px, penalty_px, far_px,
                     area_true, d1_true, motion, line_frames)  # fmt: skip


def _matrix(track: np.ndarray, t: int):
    m = track[t]
    return m if geometry.usable(m) else None


def _point_errors(matrix, px, truth_xy, size):
    xy, ok = geometry.to_pitch(matrix, px, size)
    err = np.hypot(*(xy - truth_xy).T)
    return np.where(ok, err, FAILED_M), xy, ok


def _p(values, q):
    return float(np.percentile(values, q)) if len(values) else np.nan


def _conditional(values: np.ndarray) -> tuple[float, float]:
    if len(values) < MIN_FRAMES:
        return FAILED_M, FAILED_M
    return float(np.median(values)), _p(values, 90)


def _auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Probability that a random positive scores above a random negative (ties count half)."""
    pos, neg = score[positive], score[~positive]
    if not len(pos) or not len(neg):
        return np.nan
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    values = np.concatenate([pos, neg])[order]
    # average ranks for ties
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[j + 1] == values[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float(
        (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
        / (len(pos) * len(neg))
    )


def _aurc(confidence: np.ndarray, bad: np.ndarray) -> float:
    """Area under the risk-coverage curve: frames by falling confidence, mean of the running error rate."""
    if not len(confidence):
        return np.nan
    order = np.argsort(-confidence, kind="mergesort")
    risk = np.cumsum(bad[order]) / np.arange(1, len(order) + 1)
    return float(risk.mean())


def score_clip(truth: ClipTruth, track: np.ndarray, fresh: np.ndarray | None,
               confidence: np.ndarray | None) -> tuple[dict, dict]:  # fmt: skip
    """``(values, detail)``: one clip's metric values and the per-frame arrays compare.py needs."""
    clip = truth.clip
    size = (clip.width, clip.height)
    n = clip.n
    frames = np.flatnonzero(truth.truth_frames)
    present = np.array([np.isfinite(track[t]).all() for t in range(n)])
    failed = np.ones(n, bool)
    e_f = np.full(n, np.nan)
    tail = np.full(n, np.nan)
    bias = np.full((n, 2), np.nan)
    grid_e = np.full(n, np.nan)
    positions = np.full((len(clip.person_frame), 2), np.nan)  # predicted feet, for F
    region_errors = {"penalty": [], "far": []}
    iou = np.full(n, np.nan)
    beyond = np.zeros(n, bool)
    for t in frames:
        m = _matrix(track, t)
        if m is None:
            failed[t] = True
            tail[t] = TAIL_PENALTY_M
            iou[t] = 0.0
            for key, pts in (
                ("penalty", truth.penalty_px[t]),
                ("far", truth.far_px[t]),
            ):
                if len(pts[0]) >= REGION_MIN_POINTS:
                    region_errors[key].append(np.full(len(pts[0]), FAILED_M))
            continue
        err, xy, ok = _point_errors(m, truth.feet_px[t], truth.feet_xy[t], size)
        beyond[t] = not ok.all()
        failed[t] = beyond[t]
        if failed[t]:
            tail[t] = TAIL_PENALTY_M
            iou[t] = 0.0
            for key, pts in (
                ("penalty", truth.penalty_px[t]),
                ("far", truth.far_px[t]),
            ):
                if len(pts[0]) >= REGION_MIN_POINTS:
                    region_errors[key].append(np.full(len(pts[0]), FAILED_M))
            continue
        e_f[t] = err.mean()
        tail[t] = np.percentile(err, 95)
        bias[t] = (xy - truth.feet_xy[t]).mean(0)
        positions[truth.feet_rows[t]] = xy
        px, pts = truth.grid_px[t]
        if len(px):
            grid_e[t] = _point_errors(m, px, pts, size)[0].mean()
        for key, (px, pts) in (
            ("penalty", truth.penalty_px[t]),
            ("far", truth.far_px[t]),
        ):
            if len(px) >= REGION_MIN_POINTS:
                region_errors[key].append(_point_errors(m, px, pts, size)[0])
        xy_a, ok_a = geometry.to_image(m, AREA_GRID, size)
        cand = geometry.in_frame(xy_a, ok_a, size)
        true = truth.area_true[t]
        union = (cand | true).sum()
        iou[t] = (cand & true).sum() / union if union else 0.0

    v: dict[str, float] = {"truth_frames": float(len(frames))}
    if not len(frames):
        return v, {}
    ef = e_f[frames]
    fl = failed[frames]
    ef10 = np.where(fl, FAILED_M, ef)
    for s in SUCCESS_M:
        v[f"A1_success@{s:g}"] = float(np.mean(~fl & (ef < s)))
    v["A2_auc5"] = float(np.mean(np.where(fl, 0.0, np.maximum(0.0, 1 - ef / 5))))
    v["A3_p90"] = _p(ef10, 90)
    v["A3b_feet_median"], v["A3b_feet_p90"] = _conditional(ef[~fl])
    g = grid_e[frames][~fl]
    v["A3b_grid_median"], v["A3b_grid_p90"] = _conditional(g[np.isfinite(g)])
    v["A4_capped_mean"] = float(np.mean(np.minimum(ef10, FAILED_M)))
    v["A5_point_tail"] = float(np.mean(tail[frames]))
    for key, errs in region_errors.items():
        v[f"A6_{key}_p90"] = _p(np.concatenate(errs), 90) if errs else np.nan
    b = bias[frames][~fl]
    v["A7_bias_x"], v["A7_bias_y"] = (
        float(x) for x in (b.mean(0) if len(b) else (np.nan, np.nan))
    )
    v["A9_iou"] = float(np.mean(iou[frames]))
    # C
    v["C1_availability"] = float(np.mean(present[frames]))
    if fresh is not None:
        v["C1b_fresh"] = float(np.mean(fresh[frames] & present[frames]))
    v["C1c_valid"] = float(np.mean(~fl))
    v["C2_gross"] = float(np.mean(~fl & (ef > GROSS_M)))
    emitted = frames[present[frames]]
    v["C3_beyond_horizon"] = float(np.mean(beyond[emitted])) if len(emitted) else 0.0
    bad = np.zeros(n, bool)
    bad[frames] = fl | (ef > OUTAGE_M)
    v["C4_longest_outage_s"] = _longest_run(bad) / clip.fps
    # D
    d1, d1b = jitter(track, truth, failed)
    v["D1_median"], v["D1_p95"] = (
        _p(d1[np.isfinite(d1)], 50),
        _p(d1[np.isfinite(d1)], 95),
    )
    triples = np.isfinite(truth.d1_true).all(2)
    have_truth = triples[:-2] & triples[1:-1] & triples[2:]
    v["D1_coverage"] = (
        float(np.isfinite(d1)[have_truth].mean()) if have_truth.any() else np.nan
    )
    v["D1b_median"], v["D1b_p95"] = (
        _p(d1b[np.isfinite(d1b)], 50),
        _p(d1b[np.isfinite(d1b)], 95),
    )
    motion = truth.motion[frames]
    defined = np.isfinite(motion)
    if defined.sum() >= 5:
        cut = np.percentile(motion[defined], 80)
        fast = defined & (motion >= cut)
        v["D3_motion_p90"] = _p(ef10[fast], 90)
    else:
        v["D3_motion_p90"] = np.nan
    # E (diagnostic; pooled over clips in aggregation, so only the detail here)
    # F
    v |= downstream(clip, positions, truth)
    detail = {
        "frames": frames,
        "e_f": ef,
        "failed": fl,
        "d1": d1,
        "d1b": d1b,
        "confidence": confidence[frames]
        if confidence is not None
        else np.full(len(frames), np.nan),
    }
    return v, detail


def _longest_run(flags: np.ndarray) -> int:
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def jitter(track: np.ndarray, truth: ClipTruth, failed: np.ndarray):
    """D1 and D1b second differences, ``(n - 2, 15)`` metres; NaN where a triple has no value.

    D1: of the error vector against GSR's camera (points GSR's camera puts
    beyond its horizon left out). D1b: of the matrix's projection alone. A
    triple with a frame without a usable matrix, or with one of the points
    beyond that matrix's horizon, has no value.
    """
    clip = truth.clip
    size = (clip.width, clip.height)
    n = clip.n
    pred = np.full((n, len(D1_POINTS), 2), np.nan)
    for t in range(n):
        m = _matrix(track, t)
        if m is None or (truth.truth_frames[t] and failed[t]):
            continue
        xy, ok = geometry.to_pitch(m, D1_POINTS, size)
        pred[t][ok] = xy[ok]
    second = pred[:-2] - 2 * pred[1:-1] + pred[2:]
    d1b = np.hypot(second[..., 0], second[..., 1])
    err = pred - truth.d1_true
    second_e = err[:-2] - 2 * err[1:-1] + err[2:]
    d1 = np.hypot(second_e[..., 0], second_e[..., 1])
    return d1, d1b


def camera_jitter(truth: ClipTruth) -> np.ndarray:
    """D1b of GSR's camera itself."""
    second = truth.d1_true[:-2] - 2 * truth.d1_true[1:-1] + truth.d1_true[2:]
    return np.hypot(second[..., 0], second[..., 1])


def downstream(
    clip: data.GsrClip, positions: np.ndarray, truth: ClipTruth
) -> dict[str, float]:
    """F1 to F3 over the people on the pitch in truth frames (ground-truth boxes through the matrix)."""
    n = clip.n
    fps = clip.fps
    true_pos = np.full((len(clip.person_frame), 2), np.nan)
    for t in np.flatnonzero(truth.truth_frames):
        true_pos[truth.feet_rows[t]] = truth.feet_xy[t]
    abs_err, covered, true_defined, fast, pred_defined = [], 0, 0, 0, 0
    rel_errors = []
    for track_id in np.unique(clip.person_track):
        rows = np.flatnonzero(clip.person_track == track_id)
        tp = np.full((n, 2), np.nan)
        pp = np.full((n, 2), np.nan)
        tp[clip.person_frame[rows]] = true_pos[rows]
        pp[clip.person_frame[rows]] = positions[rows]
        lag = SPEED_LAG
        dt = 2 * lag / fps
        ts = np.hypot(*(tp[2 * lag :] - tp[: -2 * lag]).T) / dt
        ps = np.hypot(*(pp[2 * lag :] - pp[: -2 * lag]).T) / dt
        td, pd_ = np.isfinite(ts), np.isfinite(ps)
        both = td & pd_
        abs_err.append(np.abs(ps[both] - ts[both]))
        true_defined += td.sum()
        covered += both.sum()
        pred_defined += pd_.sum()
        fast += (ps[pd_] > MAX_SPEED).sum()
        step_ok = np.isfinite(tp[1:]).all(1) & np.isfinite(tp[:-1]).all(1)
        step_ok &= np.isfinite(pp[1:]).all(1) & np.isfinite(pp[:-1]).all(1)
        if step_ok.any():
            lt = np.hypot(*(tp[1:] - tp[:-1])[step_ok].T).sum()
            lp = np.hypot(*(pp[1:] - pp[:-1])[step_ok].T).sum()
            if lt > 1.0:
                rel_errors.append(abs(lp - lt) / lt)
    errors = np.concatenate(abs_err) if abs_err else np.zeros(0)
    return {
        "F1_speed_mae": float(errors.mean()) if len(errors) else np.nan,
        "F1b_coverage": float(covered / true_defined) if true_defined else np.nan,
        "F2_distance_rel_error": float(np.mean(rel_errors)) if rel_errors else np.nan,
        "F3_implausible_speed": float(fast / pred_defined) if pred_defined else np.nan,
    }


def line_scores(clip: data.GsrClip, track: np.ndarray, frames: np.ndarray):
    """B1 counts and B2 distances on ``frames`` of a GSR clip."""
    size = (clip.width, clip.height)
    out = []
    for t in frames:
        m = _matrix(track, t)
        if m is not None:
            pts = np.vstack(list(clip.lines[t].values())) * size
            if not geometry.to_pitch(m, pts, size)[1].all():
                m = None
        out.append(lines.score_frame(m, clip.lines[t], size))
    return out


def summarise_lines(scores: list) -> dict[str, float]:
    if not scores:
        return {}
    acc = np.array([s.accuracy for s in scores])
    tp = sum(s.tp for s in scores)
    total = sum(s.tp + s.fp + s.fn for s in scores)
    distances = [s.distances for s in scores if len(s.distances)]
    v = {"line_frames": float(len(scores))}
    for j, th in enumerate(lines.THRESHOLDS_PX):
        v[f"B1_acc@{th:g}"] = float(acc[:, j].mean())
        v[f"B1_summed@{th:g}"] = float(tp[j] / total[j]) if total[j] else np.nan
    v["B2_median_px"] = (
        float(np.median(np.concatenate(distances))) if distances else np.nan
    )
    return v


def confidence_scores(
    e_f: np.ndarray, failed: np.ndarray, confidence: np.ndarray
) -> dict[str, float]:
    """E: AUROC of the confidence for e_f > 2 m (higher = the confidence ranks bad frames lower), and AURC."""
    keep = ~failed & np.isfinite(confidence) & np.isfinite(e_f)
    if keep.sum() < 10:
        return {}
    bad = e_f[keep] > 2.0
    return {
        "E_auroc": _auroc(-confidence[keep], bad),
        "E_aurc": _aurc(confidence[keep], bad),
    }
