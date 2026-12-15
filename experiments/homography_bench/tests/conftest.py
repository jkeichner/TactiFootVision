import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hbench import data, geometry, lines  # noqa: E402

SIZE = (640, 360)
FRAMES = 12


def base_homography() -> np.ndarray:
    """Frame -> pitch: a view of the left penalty area from the near touchline, horizon above the frame."""
    pitch = np.array([[0, 8], [32, 8], [32, 60], [0, 60]], np.float32)
    image = np.array([[60, 40], [600, 40], [635, 355], [5, 355]], np.float32)
    return cv2.getPerspectiveTransform(image, pitch).astype(float)


def pan(t: int) -> np.ndarray:
    """The base view panned ``0.3 t`` metres along the pitch."""
    shift = np.array([[1, 0, 0.3 * t], [0, 1, 0], [0, 0, 1.0]])
    return shift @ base_homography()


@pytest.fixture(scope="session")
def synthetic_matrices(tmp_path_factory) -> list[np.ndarray]:
    """The true matrices, as tv.data.synthetic_pitch_clip carries them."""
    from tactifoot_vision.data import synthetic_pitch_clip

    clip = synthetic_pitch_clip(
        tmp_path_factory.mktemp("synthetic") / "pan.mp4",
        [pan(t) for t in range(FRAMES)],
        SIZE,
        line_width=0.3,
    )
    return [np.asarray(f.homography, float) for f in clip.frames]


def gsr_from(matrices: list[np.ndarray]) -> data.GsrClip:
    """A GSR-like clip whose truth is exactly ``matrices``: people, camera, line labels, every frame a key frame."""
    people = np.array(
        [[x, y] for x in (4.0, 10.0, 16.0, 22.0) for y in (20.0, 34.0, 48.0)]
    )
    rows, frame_lines = [], []
    for t, m in enumerate(matrices):
        px, ok = geometry.to_image(m, people, SIZE)
        keep = geometry.in_frame(px, ok, SIZE)
        for track, (u, v) in enumerate(px):
            if keep[track]:
                rows.append((t, track, u - 8, v - 30, u + 8, v, *people[track]))
        labelled = {}
        for name, poly in lines.POLYLINES.items():
            xy, ok = geometry.to_image(m, poly, SIZE)
            inside = geometry.in_frame(xy, ok, SIZE)
            if inside.sum() >= 2:
                labelled[name] = xy[inside][:: max(1, inside.sum() // 6)] / SIZE
        frame_lines.append(labelled)
    r = np.array(rows, float)
    n = len(matrices)
    return data.GsrClip(
        name="synthetic",
        game="0",
        n=n,
        labelled=np.ones(n, bool),
        person_frame=r[:, 0].astype(int),
        person_track=r[:, 1].astype(int),
        person_box=r[:, 2:6],
        person_pitch=r[:, 6:8],
        camera=[m / np.linalg.norm(m) for m in matrices],
        camera_residual=np.zeros(n),
        lines=frame_lines,
        key_frames=np.ones(n, bool),
        width=SIZE[0],
        height=SIZE[1],
    )


@pytest.fixture(scope="session")
def synthetic_gsr(synthetic_matrices) -> data.GsrClip:
    return gsr_from(synthetic_matrices)


def track(matrices) -> np.ndarray:
    out = np.full((len(matrices), 3, 3), np.nan)
    for i, m in enumerate(matrices):
        if m is not None:
            out[i] = m
    return out
