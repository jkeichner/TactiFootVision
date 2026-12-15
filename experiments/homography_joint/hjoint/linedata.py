"""Training images and their rendered line targets, with augmentation.

A target channel is ``exp(-d^2 / 2 sigma^2)`` of the distance ``d`` (output
cells) to the polyline through the class's annotated points: SoccerNet's
labels are points along each visible marking (two for most straight lines,
more along curves), so the polyline is the visible part of the marking.
Output cell ``i`` covers input pixels ``[s i, s i + s)`` of the canvas
(stride ``s``); a label at fraction ``f`` of an image ``W`` wide is at input
pixel ``W f`` and output coordinate ``W f / s - 0.5`` (cell centres at
integers). A horizontal flip mirrors the pitch along its length in a main
view (left and right swap) and across it in a view along the pitch (top and
bottom swap).
"""

import json

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from hjoint import classes as C
from hjoint.net import NetSpec

SIGMA = 1.0  # output cells
_SHIFT = 4  # cv2 fixed-point bits for sub-cell drawing


def render(lines: dict, spec: NetSpec, sigma: float = SIGMA) -> np.ndarray:
    """(20, H, W) float32 targets at ``spec.out_size`` from ``{class: (P, 2) input pixels}``."""
    w, h = spec.out_size
    target = np.zeros((C.NUM_CLASSES, h, w), np.float32)
    for name, pts in lines.items():
        k = C.INDEX.get(name)
        if k is None or len(pts) < 2:
            continue
        o = np.asarray(pts, float) / spec.stride - 0.5
        canvas = np.full((h, w), 255, np.uint8)
        poly = np.round(o * (1 << _SHIFT)).astype(np.int32)
        cv2.polylines(canvas, [poly], False, 0, 1, cv2.LINE_8, _SHIFT)
        d = np.minimum(cv2.distanceTransform(canvas, cv2.DIST_L2, 3), 100.0)
        target[k] = np.exp(-(d**2) / (2 * sigma**2)) * (d < 4 * sigma)
    return target


def load_index(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def letterbox(image: np.ndarray, spec: NetSpec) -> np.ndarray:
    """A BGR image at ``spec.image_size`` as the network's RGB canvas (padded at the bottom with grey)."""
    w, h = spec.input_size
    canvas = np.full((h, w, 3), 114, np.uint8)
    canvas[: image.shape[0], : image.shape[1]] = image[..., ::-1]
    return canvas


class LineDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        spec: NetSpec,
        augment: bool = True,
        interpolated_weight: float = 0.5,
        seed: int = 0,
    ):
        self.rows = rows
        self.spec = spec
        self.augment = augment
        self.interpolated_weight = interpolated_weight
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        row = self.rows[i]
        rng = np.random.default_rng((self.seed, self.epoch, i))
        image = cv2.imread(row["image"])
        size = self.spec.image_size
        if (image.shape[1], image.shape[0]) != size:
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        lines = {k: np.asarray(v, float) * size for k, v in row["lines"].items()}
        if self.augment:
            along = row.get("view") == "along the pitch"
            image, lines = _augment(
                image, lines, rng, C.FLIP_ACROSS if along else C.FLIP
            )
        target = render(lines, self.spec)
        weight = 1.0
        if row.get("source") == "gsr" and not row.get("key", True):
            weight = self.interpolated_weight
        x = torch.from_numpy(
            np.ascontiguousarray(letterbox(image, self.spec).transpose(2, 0, 1))
        )
        return x, torch.from_numpy(target), torch.tensor(weight, dtype=torch.float32)


def _augment(
    image: np.ndarray, lines: dict, rng, flip=C.FLIP
) -> tuple[np.ndarray, dict]:
    h, w = image.shape[:2]
    # zoom into a random window (half the time), as a closer camera would see it
    if rng.random() < 0.5:
        s = rng.uniform(1.0, 1.6)
        cw, ch = w / s, h / s
        x0, y0 = rng.uniform(0, w - cw), rng.uniform(0, h - ch)
        m = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]])
        image = cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_LINEAR)
        lines = {k: v * s - [x0 * s, y0 * s] for k, v in lines.items()}
    # mirror: the pitch's classes swap by ``flip``
    if rng.random() < 0.5:
        image = image[:, ::-1]
        lines = {C.NAMES[flip[C.INDEX[k]]] if k in C.INDEX else k: np.column_stack([w - v[:, 0], v[:, 1]])
                 for k, v in lines.items()}  # fmt: skip
    # colour: brightness, contrast, saturation, hue
    hsv = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2HSV).astype(
        np.float32
    )
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
    hsv[..., 1] *= rng.uniform(0.7, 1.3)
    hsv[..., 2] = hsv[..., 2] * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20)
    image = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.2:
        k = int(rng.choice([3, 5]))
        image = cv2.GaussianBlur(image, (k, k), 0)
    return image, lines
