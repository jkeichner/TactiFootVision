# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "numpy==2.1.1", "scipy==1.16.2", "scikit-learn==1.5.2", "pandas==2.3.3",
#   "torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.0", "opencv-python==4.12.0.88",
#   "umap-learn==0.5.7", "numba==0.62.1", "pynndescent==0.5.13",
#   "pillow", "tqdm", "pyyaml", "pyarrow", "hydra-core>=1.3.2", "iopath>=0.1.10",
# ]
# ///
"""SAM2 mask of the player of Figure 1, and stage times with the rules of the timing table."""

import json
import os
import time
from pathlib import Path

import features as F  # first: it adds the parent folder to the path
import analysis  # isort: skip
import numpy as np
from extract import TIMED
from january import SPLITS, Clip, experiment_args

cv2, out = F.cv2, Path(os.environ.get("TF_OUT", "."))
exp = F.load_experiment()
exp.configure_logging("WARNING")
models = F.Models(exp)

# --- Figure 1 ---
for split in ("train", "test"):
    clips = dict(F.tracking_clips(exp, split))
    if "SNMOT-146" in clips:
        key, load, rows = next(f for f in clips["SNMOT-146"]() if f[0] == 511)
        frame = load()
        kept = [(r, b) for r in rows if (b := exp.clamp_box(*map(float, r[3:]), *frame.shape[1::-1])) is not None]
        masks = models.masks(frame, [b for _, b in kept])
        i = next(i for i, (r, _) in enumerate(kept) if r[0] == 21)
        x1, y1, x2, y2 = kept[i][1]
        black, inside = F.cut(frame, masks[i], "black")
        a, t, c, d = F.window(exp, kept[i][1], 0.2, frame.shape[1::-1])
        cv2.imwrite(str(out / "box.png"), frame[y1:y2, x1:x2])
        cv2.imwrite(str(out / "sam2_black.png"), black)
        cv2.imwrite(str(out / "sam2_mask.png"), inside.astype(np.uint8) * 255)
        cv2.imwrite(str(out / "center.png"), frame[t:d, a:c])
        info = {"split": split, "box": [x1, y1, x2, y2], "mask_bounds": F.bounds(masks[i]), "center": [a, t, c, d]}
        info["player_share"] = {"box": masks[i][y1:y2, x1:x2].mean(), "center": masks[i][t:d, a:c].mean()}
        (out / "figure1.json").write_text(json.dumps(info, default=float))
        print(info, flush=True)

# --- times: sequential, decoding included, frames in the page cache, models warm ---


def each_frame(clip, rows, work):
    for f in clip.frames:
        frame = cv2.imread(str(clip.meta.image_dir / f"{f:06d}.jpg"))
        boxes = [b for r in rows.get(f, []) if (b := exp.clamp_box(*map(float, r[3:]), *frame.shape[1::-1]))]
        if boxes:
            work(frame, boxes)


def torso(into):
    def work(frame, boxes):
        masks, joints = models.masks(frame, boxes), models.shoulders_hips(frame, boxes)
        for box, mask, points in zip(boxes, masks, joints):
            region = F.torso_mask(points, box, mask)
            if F.big_enough(region):
                into.append(F.lab(*F.cut(frame, region, "black")))
            else:
                a, t, c, d = F.window(exp, box, 0.2, frame.shape[1::-1])
                if F.usable(frame[t:d, a:c]):
                    into.append(F.lab(frame[t:d, a:c]))

    return work


def seconds(fn):
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


args = experiment_args(exp, Path("/tmp/unused"), "clip")
sources, table = dict(F.tracking_clips(exp, "train")), []
for n, name in enumerate((TIMED[0], *TIMED)):  # the first pass warms the models up
    clip = Clip(exp, SPLITS / "train" / name, args)
    rows = {k: r for k, _, r in sources[name]()}
    if n == 0:
        clip.frames = clip.frames[:3]
    each_frame(clip, rows, lambda frame, boxes: None)
    colors = []

    def clip_rgb(clip=clip):
        crops = [c for c in clip.center([0.2])[0.2][0] if F.usable(c)]
        hist = exp.compute_color_hist_features(crops, "rgb", 32, 1.0)
        analysis.kmeans(np.concatenate([models.clip.embed(crops), hist], axis=1))

    row = {
        "clip_rgb_pipeline": seconds(clip_rgb),
        "sam2_with_decoding": seconds(lambda clip=clip: clip.masked("sam2_mask", models.sam2)),
        "pose_with_decoding": seconds(lambda: each_frame(clip, rows, models.shoulders_hips)),
        "parsing_with_decoding": seconds(
            lambda: each_frame(clip, rows, lambda f, b: models.shirts([f[y:v, x:u] for x, y, u, v in b]))
        ),
        "torso_color_pipeline": seconds(
            lambda: (each_frame(clip, rows, torso(colors)), analysis.kmeans(np.float32(colors)))
        ),
    }
    if n:
        table.append({"clip": name, "crops": len(colors), **row})
        print(table[-1], flush=True)
    (out / "seconds.json").write_text(json.dumps(table, indent=1))
for k in table[0]:
    if k != "clip":
        print(k, round(float(np.median([r[k] for r in table])), 2), flush=True)
