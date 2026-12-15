"""Before/after figures for the homography pull requests: ``pr_figures.py [FIGURE ...]``.

FIGURE is any of ``frames``, ``per-clip``, ``stability``, ``demo``,
``limits`` (default: all). Before is the harness row ``B0``, after is
``P-final``. Every figure reads saved outputs only:

* GSR test and SN-Calib test: the held-out session's runs and per-frame
  scores (``<storage>/runs/{B0,P-final}/...``, ``<storage>/scores/...``),
  nothing rescored;
* the demo: the two pipeline runs of ``<storage>/pr_figures/demo``
  (``run_demo.sh`` there makes them);
* the opposite-side and along-the-pitch cases: GSR valid runs, and the
  oracle fit to SN-Calib test's human line labels, computed here only to
  name an image's camera position (``by_camera.camera``).

Every clip and frame is chosen by the rule in ``figures/pr/FIGURES.md``,
written before any picture was looked at; ``<storage>/pr_figures/picks.json``
records the picks and the numbers printed in the figures.
"""

import argparse
import io
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

from by_camera import camera as view_of  # noqa: E402
from hbench import data, geometry, paths  # noqa: E402
from hbench import lines as L  # noqa: E402

OUT = HERE / "figures" / "pr"
SCRATCH = paths.STORAGE / "pr_figures"
DEMO = SCRATCH / "demo"
BEFORE, AFTER = "B0", "P-final"
TITLE = {BEFORE: "Before: keypoint estimator", AFTER: "After: line estimator"}
ESTIMATE = (255, 0, 255)  # BGR magenta: the estimate's markings, both columns
TRUTH = (255, 255, 255)
GREY, BLUE = "#8a8a8a", "#1f6fd1"
FONT = "/usr/share/fonts/noto/NotoSans-Regular.ttf"
FONT_BOLD = "/usr/share/fonts/noto/NotoSans-Bold.ttf"
PERCENTILES = (5, 25, 50, 75, 95)
PANEL_W = 900  # figure 1 and 5 panels: two make 1800 px
WEBP_SECONDS = 8
BLUR_SIGMA = 1.0  # px, figure 3's footage only
PICKS: dict = {}


# ---------------------------------------------------------------- saved outputs


def detail(method: str, split: str, track: str = "final"):
    return np.load(paths.STORAGE / "scores" / method / split / f"detail_{track}.npz")


def metrics(method: str, split: str) -> dict:
    return json.loads(
        (paths.STORAGE / "scores" / method / split / "metrics.json").read_text()
    )


def matrices(method: str, split: str, clip: str, track: str = "final") -> np.ndarray:
    return np.load(paths.RUNS / method / split / f"{clip}.npz")[track]


def frame_errors(split: str) -> list[tuple]:
    """``(B0 e_f - P-final e_f, clip, frame, B0 e_f, P-final e_f)`` over the frames where neither failed."""
    b, a = detail(BEFORE, split), detail(AFTER, split)
    rows = []
    for clip in data.gsr_clips(split):
        fb, fa = b[f"{clip}/frames"], a[f"{clip}/frames"]
        if not np.array_equal(fb, fa):
            raise SystemExit(f"{clip}: the two rows score different truth frames")
        eb, ea = b[f"{clip}/e_f"], a[f"{clip}/e_f"]
        ok = (
            ~b[f"{clip}/failed"]
            & ~a[f"{clip}/failed"]
            & np.isfinite(eb)
            & np.isfinite(ea)
        )
        rows += [(float(x - y), clip, int(t), float(x), float(y))
                 for t, x, y in zip(fb[ok], eb[ok], ea[ok], strict=True)]  # fmt: skip
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    return rows


def nearest_rank(n: int, p: float) -> int:
    """0-based index of the ``p``-th percentile of ``n`` sorted values (nearest rank)."""
    return max(1, math.ceil(p / 100 * n)) - 1


# ---------------------------------------------------------------- drawing


def font(size: int, bold: bool = False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def draw_markings(img: np.ndarray, matrix, frame_size, colour=ESTIMATE, thickness=3):
    """The pitch markings through a frame -> pitch ``matrix`` (of a ``frame_size`` frame) onto ``img`` (any size)."""
    if matrix is None or not geometry.usable(matrix):
        return img
    h, w = img.shape[:2]
    scale = np.array([w / frame_size[0], h / frame_size[1]])
    limit = 4 * max(w, h)
    for points in L.POLYLINES.values():
        xy, ok = geometry.to_image(matrix, points, frame_size)
        xy = xy * scale
        ok &= np.isfinite(xy).all(1) & (np.abs(xy) < limit).all(1)
        run: list = []
        for p, good in zip(xy, ok, strict=True):
            if good:
                run.append(p)
                continue
            if len(run) > 1:
                _poly(img, np.array(run), colour, thickness)
            run = []
        if len(run) > 1:
            _poly(img, np.array(run), colour, thickness)
    return img


def _poly(img, pts, colour, thickness):
    cv2.polylines(img, [np.round(pts * 4).astype(np.int32)], False, colour,
                  thickness, cv2.LINE_AA, shift=2)  # fmt: skip


def draw_truth(img: np.ndarray, annotated: dict, thickness=1):
    """Human line annotations (normalised points per class), thin and white."""
    h, w = img.shape[:2]
    for pts in annotated.values():
        p = pts * np.array([w, h])
        if len(p) > 1:
            _poly(img, p, TRUTH, thickness)
        for q in p:
            cv2.circle(img, (int(round(q[0])), int(round(q[1]))), thickness + 2,
                       TRUTH, -1, cv2.LINE_AA)  # fmt: skip
    return img


def to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def label(im: Image.Image, lines: list[str], xy=(10, 10), size=24, corner="tl"):
    """Lines of text in a dark translucent box (first line bold)."""
    fonts = [font(size, bold=(i == 0)) for i in range(len(lines))]
    d = ImageDraw.Draw(im)
    boxes = [d.textbbox((0, 0), t, font=f) for t, f in zip(lines, fonts, strict=True)]
    pad, gap = size // 3, size // 5
    tw = max(b[2] for b in boxes)
    th = sum(b[3] for b in boxes) + gap * (len(lines) - 1)
    x, y = xy
    if corner == "tr":
        x = im.width - xy[0] - tw - 2 * pad
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).rounded_rectangle(
        (x, y, x + tw + 2 * pad, y + th + 2 * pad), radius=6, fill=(0, 0, 0, 165)
    )
    out = Image.alpha_composite(im.convert("RGBA"), overlay)
    d = ImageDraw.Draw(out)
    cy = y + pad
    for t, f, b in zip(lines, fonts, boxes, strict=True):
        d.text((x + pad, cy), t, font=f, fill=(255, 255, 255))
        cy += b[3] + gap
    return out.convert("RGB")


def header(
    width: int, titles: list[str], height=56, size=28, legend: str | None = None
):
    """A dark band with one title per column (and a legend line under them)."""
    h = height + (34 if legend else 0)
    band = Image.new("RGB", (width, h), (25, 25, 25))
    d = ImageDraw.Draw(band)
    col = width // len(titles)
    for i, t in enumerate(titles):
        f = font(size, bold=True)
        tw = d.textlength(t, font=f)
        d.text(
            (i * col + (col - tw) / 2, (height - size) / 2 - 4), t, font=f, fill="white"
        )
    if legend:
        f = font(22)
        x0 = 20
        y = height + 4
        d.line((x0, y + 13, x0 + 40, y + 13), fill=(255, 0, 255), width=4)
        d.text(
            (x0 + 50, y), "pitch markings through the estimate", font=f, fill="white"
        )
        x1 = x0 + 60 + d.textlength("pitch markings through the estimate", font=f) + 30
        d.line((x1, y + 13, x1 + 40, y + 13), fill="white", width=1)
        d.text((x1 + 50, y), legend, font=f, fill="white")
    return band


def stack(
    rows: list[list[Image.Image]], top: Image.Image | None = None, gap=4
) -> Image.Image:
    w = sum(p.width for p in rows[0]) + gap * (len(rows[0]) - 1)
    h = (
        sum(r[0].height for r in rows)
        + gap * (len(rows) - 1)
        + (top.height + gap if top else 0)
    )
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    y = 0
    if top:
        canvas.paste(top, (0, 0))
        y = top.height + gap
    for r in rows:
        x = 0
        for p in r:
            canvas.paste(p, (x, y))
            x += p.width + gap
        y += r[0].height + gap
    return canvas


def save_jpeg(im: Image.Image, path: Path, limit_kb: int) -> int:
    for q in range(88, 40, -4):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=q, optimize=True, progressive=True)
        if buf.tell() <= limit_kb * 1000:
            path.write_bytes(buf.getvalue())
            return q
    raise SystemExit(f"{path.name}: above {limit_kb} KB even at quality 44")


# (every n-th frame of 25 fps, quality), tried in order until the file fits
WEBP_TRIES = ((1, 50), (1, 40), (1, 30), (2, 50), (2, 40), (2, 30), (2, 20))


def save_webp(frames: list[Image.Image], path: Path, limit_mb=2.5) -> dict:
    for step, q in WEBP_TRIES:
        buf = io.BytesIO()
        part = frames[::step]
        part[0].save(buf, "WEBP", save_all=True, append_images=part[1:],
                     duration=40 * step, loop=0, quality=q, method=4)  # fmt: skip
        if buf.tell() <= limit_mb * 1e6:
            path.write_bytes(buf.getvalue())
            return {
                "quality": q,
                "fps": 25 / step,
                "frames": len(part),
                "bytes": buf.tell(),
            }
    raise SystemExit(f"{path.name}: above {limit_mb} MB at every setting")


def gsr_panel(split, clip_data, t, matrix, err_lines, width=PANEL_W, truth=True):
    img = cv2.imread(str(clip_data.frame_paths[t]))
    h = round(img.shape[0] * width / img.shape[1])
    img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    draw_markings(img, matrix, (clip_data.width, clip_data.height), thickness=2)
    if truth:
        draw_truth(img, clip_data.lines[t])
    return label(to_pil(img), err_lines)


def fmt_err(e) -> str:
    if e is None:
        return "no matrix"
    if e == "failed":
        return "failed: no usable matrix, or people beyond its horizon"
    return f"position error {e:.2f} m"


# ---------------------------------------------------------------- figure 1


def fig_frames() -> None:
    rows = frame_errors("test")
    n = len(rows)
    used, picks = set(), []
    for p in PERCENTILES:
        k = nearest_rank(n, p)
        k0 = k
        while rows[k][1] in used:
            k += 1
        used.add(rows[k][1])
        d, clip, t, eb, ea = rows[k]
        picks.append({"percentile": p, "rank": k + 1, "nearest_rank": k0 + 1, "clip": clip,
                      "frame": t, "image": f"{t + 1:06d}.jpg", "B0_m": eb, "P-final_m": ea,
                      "difference_m": d})  # fmt: skip
    PICKS["frames_heldout"] = {"ranked_frames": n, "picks": picks}
    panels = []
    for pk in picks:
        clip = data.read_gsr("test", pk["clip"])
        t = pk["frame"]
        row = []
        for m, e in ((BEFORE, pk["B0_m"]), (AFTER, pk["P-final_m"])):
            text = [f"{pk['clip']}  frame {t}", fmt_err(e)]
            if m == BEFORE:
                text.append(f"{pk['percentile']}th percentile of before - after")
            row.append(
                gsr_panel("test", clip, t, matrices(m, "test", pk["clip"])[t], text)
            )
        panels.append(row)
    top = header(2 * PANEL_W + 4, [TITLE[BEFORE], TITLE[AFTER]],
                 legend="human line annotations (truth)")  # fmt: skip
    q = save_jpeg(stack(panels, top), OUT / "frames_heldout.jpg", 500)
    PICKS["frames_heldout"]["jpeg_quality"] = q


# ---------------------------------------------------------------- figure 2


def counts(before, after, lower_better: bool, tol: float) -> tuple[int, int, int]:
    d = np.asarray(after) - np.asarray(before)
    if lower_better:
        d = -d
    return int((d > tol).sum()), int((np.abs(d) <= tol).sum()), int((d < -tol).sum())


def fig_per_clip() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mb = metrics(BEFORE, "test")["tracks"]["final"]["per_clip"]
    ma = metrics(AFTER, "test")["tracks"]["final"]["per_clip"]
    clips = sorted(mb)
    if sorted(ma) != clips or len(clips) != 49:
        raise SystemExit("the two rows' GSR test clips differ")
    plt.rcParams.update({"font.size": 15, "font.family": "Noto Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2), dpi=100)
    record = {}
    for ax, key, name, unit, lower, log in (
        (axes[0], "A2_auc5", "AUC5 (position accuracy, higher is better)", "", False, False),
        (axes[1], "D1b_p95", "Jitter D1b p95 (lower is better)", " (m)", True, True),
    ):  # fmt: skip
        x = np.array([mb[c][key] for c in clips])
        y = np.array([ma[c][key] for c in clips])
        better, equal, worse = counts(x, y, lower, 0.0005)
        record[key] = {"better": better, "equal": equal, "worse": worse,
                       "clips": {c: [float(a), float(b)] for c, a, b in zip(clips, x, y, strict=True)}}  # fmt: skip
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        if log:
            lo, hi = lo / 1.4, hi * 1.4
            ax.set_xscale("log")
            ax.set_yscale("log")
        else:
            pad = (hi - lo) * 0.06
            lo, hi = lo - pad, min(1.0, hi + pad)
        ax.plot([lo, hi], [lo, hi], color="#444444", lw=1, zorder=1)
        ax.scatter(x, y, s=46, color=BLUE, edgecolor="white", linewidth=0.6, zorder=2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel(f"Before: keypoint estimator{unit}", color="#555555")
        ax.set_ylabel(f"After: line estimator{unit}", color=BLUE)
        ax.set_title(name, fontsize=16)
        side = "below" if lower else "above"
        # the box goes to the empty half: below the diagonal for AUC5, above it for jitter
        bx, by, va, ha = (
            (0.03, 0.97, "top", "left") if lower else (0.97, 0.03, "bottom", "right")
        )
        ax.text(bx, by,
                f"after better: {better} clips\nequal: {equal}\nafter worse: {worse}\n"
                f"(better = {side} the diagonal)",
                transform=ax.transAxes, va=va, ha=ha, fontsize=14,
                bbox={"facecolor": "white", "edgecolor": "#bbbbbb"})  # fmt: skip
        ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("GSR test, 49 clips, one point per clip (final track)", fontsize=16)
    fig.tight_layout()
    fig.savefig(OUT / "per_clip_heldout.png", facecolor="white")
    plt.close(fig)
    _shrink_png(OUT / "per_clip_heldout.png")
    PICKS["per_clip_heldout"] = record


def _shrink_png(path: Path) -> None:
    im = Image.open(path).convert("RGB")
    im.quantize(colors=128, method=Image.Quantize.MEDIANCUT).save(path, optimize=True)


# ---------------------------------------------------------------- figure 3


def fig_stability() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mb = metrics(BEFORE, "test")["tracks"]["final"]["per_clip"]
    ma = metrics(AFTER, "test")["tracks"]["final"]["per_clip"]
    diffs = sorted((mb[c]["D1b_p95"] - ma[c]["D1b_p95"], c) for c in mb)
    d, clip = diffs[len(diffs) // 2]
    info = data.read_gsr("test", clip)
    n = info.n
    start = n // 2 - WEBP_SECONDS * 25 // 2
    stop = start + WEBP_SECONDS * 25
    PICKS["stability_heldout"] = {"clip": clip, "difference_m": d,
                                  "B0_D1b_p95": mb[clip]["D1b_p95"], "P-final_D1b_p95": ma[clip]["D1b_p95"],
                                  "frames": [start, stop - 1]}  # fmt: skip
    tracks = {m: matrices(m, "test", clip) for m in (BEFORE, AFTER)}
    frames = []
    for t in range(start, stop):
        img = cv2.imread(str(info.frame_paths[t]))
        img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
        # the grass texture costs most of the file; a light blur of the footage (not the markings) keeps it in size
        img = cv2.GaussianBlur(img, (0, 0), BLUR_SIGMA)
        pair = []
        for m in (BEFORE, AFTER):
            p = draw_markings(
                img.copy(), tracks[m][t], (info.width, info.height), thickness=2
            )
            pair.append(
                label(to_pil(p), [TITLE[m], f"{clip}  frame {t}"], size=17, xy=(8, 8))
            )
        frames.append(stack([pair], gap=0))
    PICKS["stability_heldout"]["webp"] = save_webp(
        frames, OUT / "stability_heldout.webp"
    )

    plt.rcParams.update({"font.size": 14, "font.family": "Noto Sans"})
    fig, ax = plt.subplots(figsize=(16, 6), dpi=100)
    for m, colour in ((BEFORE, GREY), (AFTER, BLUE)):
        d1b = detail(m, "test")[f"{clip}/d1b"]  # (n - 2, 15): triple t, t+1, t+2
        with np.errstate(invalid="ignore"):
            per_frame = np.nanmean(np.where(np.isfinite(d1b), d1b, np.nan), axis=1)
        x = np.arange(1, n - 1) / 25.0
        p95 = (mb if m == BEFORE else ma)[clip]["D1b_p95"]
        ax.plot(
            x,
            per_frame,
            color=colour,
            lw=1.2,
            label=f"{TITLE[m]} (clip D1b p95 {p95:.3f} m)",
        )
    ax.axvspan(
        start / 25,
        (stop - 1) / 25,
        color="#f2e6a6",
        alpha=0.6,
        lw=0,
        label="the 8 s in the animation",
    )
    ax.set_yscale("log")
    ax.set_xlim(0, n / 25)
    ax.set_xlabel("time in the clip (s)")
    ax.set_ylabel("second difference (m per frame²)\nmean over 15 image points")
    ax.set_title(f"{clip} (GSR test): second difference of the projected image points, every frame",
                 fontsize=15)  # fmt: skip
    ax.legend(loc="upper right", frameon=True, fontsize=12)
    ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "stability_heldout.png", facecolor="white")
    plt.close(fig)
    _shrink_png(OUT / "stability_heldout.png")


# ---------------------------------------------------------------- figure 4


def read_video_frames(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    out, i = {}, 0
    last = max(wanted)
    while i <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = frame
        i += 1
    cap.release()
    return out


def video_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def fig_demo() -> None:
    vids = {
        m: DEMO / d / "annotated.mp4" for m, d in ((BEFORE, "before"), (AFTER, "after"))
    }
    n = min(video_frames(v) for v in vids.values())
    start = n // 2 - WEBP_SECONDS * 25 // 2
    stop = start + WEBP_SECONDS * 25
    moments = [int(p * n) for p in (0.25, 0.5, 0.75)]
    wanted = set(range(start, stop)) | set(moments)
    got = {m: read_video_frames(v, wanted) for m, v in vids.items()}
    PICKS["default_pipeline_demo"] = {"frames_in_video": n, "webp_frames": [start, stop - 1],
                                      "moments": moments}  # fmt: skip
    frames = []
    for t in range(start, stop):
        pair = []
        for m in (BEFORE, AFTER):
            img = cv2.resize(got[m][t], (640, 360), interpolation=cv2.INTER_AREA)
            pair.append(
                label(to_pil(img), [TITLE[m], f"{t / 25:.1f} s"], size=17, xy=(8, 8))
            )
        frames.append(stack([pair], gap=0))
    PICKS["default_pipeline_demo"]["webp"] = save_webp(
        frames, OUT / "default_pipeline_demo.webp"
    )
    rows = []
    for m in (BEFORE, AFTER):
        row = []
        for t in moments:
            img = cv2.resize(got[m][t], (800, 450), interpolation=cv2.INTER_AREA)
            row.append(
                label(to_pil(img), [TITLE[m], f"{t / 25:.1f} s (frame {t})"], size=34)
            )
        rows.append(row)
    q = save_jpeg(stack(rows), OUT / "default_pipeline_demo.jpg", 500)
    PICKS["default_pipeline_demo"]["jpeg_quality"] = q


# ---------------------------------------------------------------- figure 5


def gsr_view(matrix) -> str:
    """``by_camera.camera`` on a 1920 x 1080 frame -> pitch matrix (its pixels are 960 x 540)."""
    if matrix is None:
        return "unsolved"
    return view_of(matrix @ np.diag([2.0, 2.0, 1.0]))


def error_at(method: str, split: str, clip: str, t: int):
    z = detail(method, split)
    frames = list(z[f"{clip}/frames"])
    if t not in frames:
        return "not a truth frame"
    i = frames.index(t)
    return "failed" if z[f"{clip}/failed"][i] else float(z[f"{clip}/e_f"][i])


def gsr_opposite_frames() -> list[dict]:
    """The labelled frames of the clips VIEW_RULE.md names that its rule calls opposite-side (GSR's camera), with both rows' errors.

    Recorded only: these frames turned out to be artefacts of GSR's rebuilt
    camera (FIGURES.md), so figure 5 (a) does not use them.
    """
    out = []
    for clip in ("SNGS-055", "SNGS-089"):
        info = data.read_gsr("valid", clip)
        for t in range(info.n):
            if info.labelled[t] and gsr_view(info.camera[t]) == "opposite":
                out.append({"clip": clip, "frame": t,
                            "camera_residual_px": float(info.camera_residual[t]),
                            "B0": error_at(BEFORE, "valid", clip, t),
                            "P-final": error_at(AFTER, "valid", clip, t)})  # fmt: skip
    return out


def opposite_case() -> dict:
    """The first SN-Calib valid image (name order) that the oracle fit to its labels calls opposite-side and where P-final's matrix faces another way."""
    split = "calib-valid"
    names = data.calib_names(split)
    images = data.read_calib(split)
    runs = {
        m: np.load(paths.RUNS / m / split / "images.npz")
        for m in ("J-oracle-lines", BEFORE, AFTER)
    }
    for m, z in runs.items():
        if list(z["names"]) != names:
            raise SystemExit(f"{m} {split} is not in name order")
    for i, name in enumerate(names):
        oracle = runs["J-oracle-lines"]["final"][i]
        after = runs[AFTER]["final"][i]
        if view_of(oracle) != "opposite" or not np.isfinite(after).all():
            continue
        if view_of(after) == "opposite":
            continue
        out = {"split": split, "name": name, "index": i, "lines": images[i].lines}
        for m in (BEFORE, AFTER):
            mat = runs[m]["final"][i]
            mat = mat if np.isfinite(mat).all() else None
            out[m] = {"matrix": mat, "view": view_of(mat) if mat is not None else "none",
                      "lines@5": float(L.score_frame(mat, images[i].lines, (960, 540)).accuracy[0])}  # fmt: skip
        return out
    raise SystemExit("no opposite-side SN-Calib valid image with a P-final matrix")


def calib_panel(split, name, matrix, text):
    img = cv2.imread(str(paths.calib_root(split) / f"{name}.jpg"))
    size = (img.shape[1], img.shape[0])
    p = cv2.resize(
        img,
        (PANEL_W, round(size[1] * PANEL_W / size[0])),
        interpolation=cv2.INTER_CUBIC,
    )
    draw_markings(p, matrix, (960, 540), thickness=2)
    draw_truth(p, data_lines(split, name))
    return label(to_pil(p), text)


_LINES: dict = {}


def data_lines(split, name):
    if split not in _LINES:
        _LINES[split] = {im.name: im.lines for im in data.read_calib(split)}
    return _LINES[split][name]


def along_case() -> dict:
    """The first SN-Calib test image (name order) where P-final has no matrix and the oracle fit to its labels says "along"."""
    from hbench import cache
    from hbench.method import ClipInfo, Inputs, get
    from hbench.runner import run_frames

    split = "calib-test"
    names = data.calib_names(split)
    images = data.read_calib(split)
    after = np.load(paths.RUNS / AFTER / split / "images.npz")
    before = np.load(paths.RUNS / BEFORE / split / "images.npz")
    if list(after["names"]) != names or list(before["names"]) != names:
        raise SystemExit("calib-test runs are not in name order")
    oracle = get("J-oracle-lines")
    cached = cache.load(split, "images")
    tried = 0
    for i, name in enumerate(names):
        if np.isfinite(after["final"][i]).all():
            continue
        tried += 1
        info = ClipInfo(
            split, name, 1, 960, 540, data.FPS, Inputs(cached).with_offset(i)
        )
        fit = run_frames(oracle, info, lambda _: None, lambda _, j=i: cached.people(j))[
            "final"
        ][0]
        if view_of(fit) != "along":
            continue
        mb = before["final"][i] if np.isfinite(before["final"][i]).all() else None
        return {"split": split, "name": name, "index": i, "lines": images[i].lines,
                "B0_matrix": mb, "oracle_view": "along", "images_checked": tried,
                "B0_lines@5": float(L.score_frame(mb, images[i].lines, (960, 540)).accuracy[0])}  # fmt: skip
    raise SystemExit("no along-the-pitch SN-Calib test image without a P-final matrix")


def fig_limits() -> None:
    rows = []
    record = {}
    # (a) opposite side
    record["gsr_frames_view_rule_names"] = gsr_opposite_frames()
    a = opposite_case()
    record["a_opposite"] = {"split": a["split"], "name": a["name"], "index": a["index"],
                            **{m: {k: a[m][k] for k in ("view", "lines@5")} for m in (BEFORE, AFTER)}}  # fmt: skip
    row = []
    for m in (BEFORE, AFTER):
        r = a[m]
        text = [f"(a) opposite-side view: SN-Calib valid image {a['name']}",
                "no matrix" if r["matrix"] is None else
                f"fitted as a {r['view']} view: line accuracy@5 {r['lines@5']:.2f}"]  # fmt: skip
        row.append(calib_panel(a["split"], a["name"], r["matrix"], text))
    rows.append(row)
    # (b) along the pitch, single image
    b = along_case()
    record["b_along"] = {
        k: b[k] for k in ("split", "name", "index", "images_checked", "B0_lines@5")
    }
    record["b_along"]["B0_has_matrix"] = b["B0_matrix"] is not None
    row = []
    for matrix in (b["B0_matrix"], None):
        score = (
            f"line accuracy@5 {b['B0_lines@5']:.2f}"
            if matrix is not None
            else "no matrix"
        )
        row.append(
            calib_panel(
                "calib-test",
                b["name"],
                matrix,
                [f"(b) along the pitch: SN-Calib test image {b['name']}", score],
            )
        )
    rows.append(row)
    # (c) GSR test, 1st percentile of figure 1's ranking
    ranked = frame_errors("test")
    k = nearest_rank(len(ranked), 1)
    d, clip, t, eb, ea = ranked[k]
    record["c_p1"] = {"rank": k + 1, "of": len(ranked), "clip": clip, "frame": t,
                      "B0_m": eb, "P-final_m": ea, "difference_m": d}  # fmt: skip
    info = data.read_gsr("test", clip)
    row = []
    for m, e in ((BEFORE, eb), (AFTER, ea)):
        text = [f"(c) GSR test {clip} frame {t}", fmt_err(e)]
        if m == BEFORE:
            text.append("1st percentile of before - after")
        row.append(gsr_panel("test", info, t, matrices(m, "test", clip)[t], text))
    rows.append(row)
    top = header(2 * PANEL_W + 4, [TITLE[BEFORE], TITLE[AFTER]],
                 legend="human line annotations (truth)")  # fmt: skip
    record["jpeg_quality"] = save_jpeg(stack(rows, top), OUT / "known_limits.jpg", 500)
    PICKS["known_limits"] = record


FIGURES = {"frames": fig_frames, "per-clip": fig_per_clip, "stability": fig_stability,
           "demo": fig_demo, "limits": fig_limits}  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("figures", nargs="*", help=", ".join(FIGURES))
    args = p.parse_args()
    if unknown := set(args.figures) - set(FIGURES):
        p.error(f"unknown figures: {sorted(unknown)}")
    OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    record_path = SCRATCH / "picks.json"
    if record_path.exists():
        PICKS.update(json.loads(record_path.read_text()))
    for name in args.figures or FIGURES:
        FIGURES[name]()
        record_path.write_text(json.dumps(PICKS, indent=1, default=str) + "\n")
        print(name, json.dumps(PICKS.get(_key(name)), default=str)[:1500], flush=True)


def _key(name: str) -> str:
    return {"frames": "frames_heldout", "per-clip": "per_clip_heldout",
            "stability": "stability_heldout", "demo": "default_pipeline_demo",
            "limits": "known_limits"}[name]  # fmt: skip


if __name__ == "__main__":
    main()
