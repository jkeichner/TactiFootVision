# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "numpy==2.1.1", "scipy==1.16.2", "scikit-learn==1.5.2", "pandas==2.3.3",
#   "torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.0", "opencv-python==4.12.0.88",
#   "umap-learn==0.5.7", "numba==0.62.1", "pynndescent==0.5.13",
#   "pillow", "tqdm", "pyyaml", "pyarrow", "hydra-core>=1.3.2", "iopath>=0.1.10",
# ]
# ///
"""Contact sheet of the regions for a visual check: box, center crop, SAM2, parsed shirt, pose torso."""

import os
import sys
from pathlib import Path

import features as F
import numpy as np

cv2, out = F.cv2, Path(os.environ.get("TF_OUT", "."))
exp = F.load_experiment()
models = F.Models(exp)
sources = {"train": lambda: F.tracking_clips(exp, "train"), "v3": F.v3_halves}
for split in sys.argv[1:]:
    rng, tiles = np.random.default_rng(1), []
    clips = list(sources[split]())
    for k in rng.choice(len(clips), 12, replace=len(clips) < 12):
        frames = clips[k][1]()
        _, load, rows = frames[rng.integers(len(frames))]
        frame = load()
        size = frame.shape[1::-1]
        boxes = [b for r in rows if (b := exp.clamp_box(*map(float, r[3:]), *size))]
        masks, joints = models.masks(frame, boxes), models.shoulders_hips(frame, boxes)
        for i in rng.choice(len(boxes), min(3, len(boxes)), replace=False):
            x1, y1, x2, y2 = boxes[i]
            a, t, c, d = F.window(exp, boxes[i], 0.2, size)
            shirt = np.zeros(masks[i].shape, bool)
            shirt[y1:y2, x1:x2] = models.shirts([frame[y1:y2, x1:x2]])[0]
            row = [frame[y1:y2, x1:x2], frame[t:d, a:c]]
            torso = F.torso_mask(joints[i], boxes[i], masks[i])
            row += [
                F.cut(frame, m, "black")[0] if m.any() else np.zeros((9, 9, 3), np.uint8)
                for m in (masks[i], shirt, torso)
            ]
            tile = np.full((130, 5 * 70, 3), 60, np.uint8)
            for j, image in enumerate(row):
                s = min(126 / image.shape[0], 66 / image.shape[1])
                image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
                tile[2 : 2 + image.shape[0], 70 * j + 2 : 70 * j + 2 + image.shape[1]] = image
            tiles.append(tile)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    sheet = np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(out / f"sheet_{split}.png"), sheet)
