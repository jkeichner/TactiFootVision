"""GSR clips and SN-Calib images with the truth the benchmark scores against.

GSR (``Labels-GameState.json`` v1.3) ships no camera annotation, so GSR's
camera matrix is rebuilt per frame: ``bbox_pitch_raw`` is each box's bottom
(left, middle, right) through the annotated camera without its distortion,
so a homography fitted to those pixel -> pitch pairs is the camera's
pinhole part (residual ~1 px, the boxes being whole pixels). ``bbox_pitch``
(with distortion) stays the ``feet`` truth.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from hbench import paths

WIDTH, HEIGHT, FPS = 1920, 1080, 25.0
HALF_LENGTH, HALF_WIDTH = 52.5, 34.0
ON_PITCH_MARGIN_M = 3.0
PEOPLE = ("player", "goalkeeper", "referee")


def off_plane(name: str) -> bool:
    """Line classes left out everywhere: goal posts and crossbars (off the pitch plane) and "Line unknown".

    SoccerNet spells one of them with a trailing space ("Goal left post left ").
    """
    return name.startswith("Goal ") or name.strip() == "Line unknown"


# Camera rebuild: people needed, and the largest residual (px) kept.
CAMERA_MIN_PEOPLE = 4
CAMERA_MAX_RESIDUAL_PX = 3.0
# A frame is a key frame of its line labels when some line's points do not
# move linearly through it (second difference above this, in 1080p pixels).
KEY_FRAME_PX = 0.01


@dataclass
class GsrClip:
    name: str
    game: str
    n: int
    labelled: np.ndarray  # (n,) bool
    # people, one row each: frame index, track id, gt box xyxy, truth pitch xy (corner metres)
    person_frame: np.ndarray
    person_track: np.ndarray
    person_box: np.ndarray
    person_pitch: np.ndarray
    camera: list  # (n,) frame -> pitch 3x3 or None (rebuilt, see the module)
    camera_residual: np.ndarray  # (n,) px, NaN without a camera
    lines: list  # (n,) {class: (P, 2) normalised points}
    key_frames: np.ndarray  # (n,) bool
    width: int = WIDTH
    height: int = HEIGHT
    fps: float = FPS
    frame_paths: list = field(default_factory=list)

    def people(self, index: int) -> np.ndarray:
        """Row positions of frame ``index``'s people."""
        lo, hi = np.searchsorted(self.person_frame, [index, index + 1])
        return np.arange(lo, hi)


def on_pitch(xy: np.ndarray) -> np.ndarray:
    return (np.abs(xy[:, 0] - HALF_LENGTH) <= HALF_LENGTH + ON_PITCH_MARGIN_M) & (
        np.abs(xy[:, 1] - HALF_WIDTH) <= HALF_WIDTH + ON_PITCH_MARGIN_M
    )


def gsr_clips(split: str) -> list[str]:
    root = paths.gsr_root(split)
    return sorted(
        p.name for p in root.iterdir() if (p / "Labels-GameState.json").exists()
    )


def gsr_frame_paths(split: str, clip: str, n: int = 750) -> list[Path]:
    folder = paths.gsr_root(split) / clip / "img1"
    return [folder / f"{i + 1:06d}.jpg" for i in range(n)]


def calib_names(split: str) -> list[str]:
    root = paths.calib_root(split)
    return sorted(p.stem for p in root.glob("*.json") if p.stem.isdigit())


def cache_units(split: str) -> dict[str, list[Path]]:
    """What the cache stores per file: a GSR clip's frames, or all SN-Calib images of a split."""
    if split in paths.GSR_SPLITS:
        return {c: gsr_frame_paths(split, c) for c in gsr_clips(split)}
    root = paths.calib_root(split)
    return {"images": [root / f"{n}.jpg" for n in calib_names(split)]}


def fit_camera(pixels: np.ndarray, pitch: np.ndarray, groups: np.ndarray):
    """Frame -> pitch homography from box bottoms and their ``bbox_pitch_raw``; ``(None, nan)`` when underdetermined.

    Least squares on every point, then again without points more than
    ``CAMERA_MAX_RESIDUAL_PX`` off (in the image); kept when at least
    ``CAMERA_MIN_PEOPLE`` people remain.
    """
    keep = np.ones(len(pixels), bool)
    for _ in range(2):
        if len(np.unique(groups[keep])) < CAMERA_MIN_PEOPLE:
            return None, np.nan
        inverse, _ = cv2.findHomography(pitch[keep], pixels[keep], 0)
        if inverse is None or not np.isfinite(inverse).all():
            return None, np.nan
        projected = cv2.perspectiveTransform(pitch[:, None].astype(float), inverse)[
            :, 0
        ]
        residual = np.linalg.norm(projected - pixels, axis=1)
        keep = residual <= CAMERA_MAX_RESIDUAL_PX
    if len(np.unique(groups[keep])) < CAMERA_MIN_PEOPLE:
        return None, np.nan
    matrix = np.linalg.inv(inverse)
    return matrix / np.linalg.norm(matrix), float(residual[keep].max())


def key_frames(lines: list[dict], labelled: np.ndarray) -> np.ndarray:
    """Frames whose line labels were drawn, not interpolated (see ``KEY_FRAME_PX``).

    The first and last labelled frames are key frames; a frame no line runs
    through with the same points on both sides cannot be told apart and is
    not one.
    """
    n = len(lines)
    key = np.zeros(n, bool)
    labelled_idx = np.flatnonzero(labelled)
    if len(labelled_idx):
        key[labelled_idx[0]] = key[labelled_idx[-1]] = True
    scale = np.array([WIDTH, HEIGHT])
    for t in range(1, n - 1):
        a, b, c = lines[t - 1], lines[t], lines[t + 1]
        for name, points in b.items():
            if name in a and name in c and len(a[name]) == len(points) == len(c[name]):
                second = (a[name] - 2 * points + c[name]) * scale
                if np.abs(second).max() > KEY_FRAME_PX:
                    key[t] = True
                    break
    return key


def read_gsr(split: str, clip: str) -> GsrClip:
    folder = paths.gsr_root(split) / clip
    labels = json.loads((folder / "Labels-GameState.json").read_text())
    n = int(labels["info"]["seq_length"])
    index_of = {
        str(i["image_id"]): int(Path(i["file_name"]).stem) - 1 for i in labels["images"]
    }
    labelled = np.zeros(n, bool)
    for image in labels["images"]:
        labelled[index_of[str(image["image_id"])]] = (
            image.get("is_labeled", True) is not False
        )
    categories = {c["id"]: c["name"] for c in labels["categories"]}
    lines: list[dict] = [{} for _ in range(n)]
    rows = []
    cam_points: list[list] = [[] for _ in range(n)]
    for a in labels["annotations"]:
        t = index_of[str(a["image_id"])]
        if not labelled[t]:
            continue
        if a["supercategory"] == "pitch":
            lines[t] = {
                k: np.array([[p["x"], p["y"]] for p in v], float)
                for k, v in a["lines"].items()
                if not off_plane(k) and len(v)
            }
            continue
        if (
            a["supercategory"] != "object"
            or categories.get(a["category_id"]) not in PEOPLE
        ):
            continue
        box = a["bbox_image"]
        x1, y1, w, h = (
            float(box["x"]),
            float(box["y"]),
            float(box["w"]),
            float(box["h"]),
        )
        foot = a.get("bbox_pitch")
        pitch = (
            (
                foot["x_bottom_middle"] + HALF_LENGTH,
                foot["y_bottom_middle"] + HALF_WIDTH,
            )
            if foot
            else (np.nan, np.nan)
        )
        rows.append((t, int(a["track_id"]), x1, y1, x1 + w, y1 + h, *pitch))
        raw = a.get("bbox_pitch_raw")
        if raw:
            for side, u in (("left", x1), ("middle", x1 + w / 2), ("right", x1 + w)):
                cam_points[t].append(
                    (u, y1 + h, raw[f"x_bottom_{side}"] + HALF_LENGTH,
                     raw[f"y_bottom_{side}"] + HALF_WIDTH, len(rows))
                )  # fmt: skip
    rows_arr = np.array(rows, float).reshape(-1, 8)
    order = np.lexsort((rows_arr[:, 1], rows_arr[:, 0]))
    rows_arr = rows_arr[order]
    camera, residual = [], np.full(n, np.nan)
    for t in range(n):
        if not cam_points[t]:
            camera.append(None)
            continue
        p = np.array(cam_points[t], float)
        matrix, res = fit_camera(p[:, :2], p[:, 2:4], p[:, 4])
        camera.append(matrix)
        residual[t] = res
    return GsrClip(
        name=clip,
        game=str(labels["info"].get("game_id", "")),
        n=n,
        labelled=labelled,
        person_frame=rows_arr[:, 0].astype(int),
        person_track=rows_arr[:, 1].astype(int),
        person_box=rows_arr[:, 2:6],
        person_pitch=rows_arr[:, 6:8],
        camera=camera,
        camera_residual=residual,
        lines=lines,
        key_frames=key_frames(lines, labelled),
        frame_paths=gsr_frame_paths(split, clip, n),
    )


@dataclass
class CalibImage:
    name: str
    lines: dict  # {class: (P, 2) normalised points}, off-plane classes left out
    game: str
    width: int = 960
    height: int = 540


def read_calib(split: str) -> list[CalibImage]:
    root = paths.calib_root(split)
    info_path = root / "match_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    images = []
    for name in calib_names(split):
        raw = json.loads((root / f"{name}.json").read_text())
        meta = info.get(f"{name}.jpg", {})
        game = "/".join(
            str(meta.get(k, "")).strip() for k in ("league", "season", "match")
        )
        images.append(
            CalibImage(
                name=name,
                lines={
                    k: np.array([[p["x"], p["y"]] for p in v], float)
                    for k, v in raw.items()
                    if not off_plane(k) and len(v)
                },
                game=game,
            )
        )
    return images
