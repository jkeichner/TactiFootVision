# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "numpy==2.1.1", "scipy==1.16.2", "scikit-learn==1.5.2", "pandas==2.3.3",
#   "torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.0", "opencv-python==4.12.0.88",
#   "umap-learn==0.5.7", "numba==0.62.1", "pynndescent==0.5.13",
#   "pillow", "tqdm", "pyyaml", "pyarrow", "hydra-core>=1.3.2", "iopath>=0.1.10",
# ]
# ///
"""CLIP features of the crop-width interventions (addendum of PROTOCOL.md), development clips of one match."""

import sys
import time

import features as F
import numpy as np
from extract import game_id
from january import SPLITS

cv2 = F.cv2
OUT = F.FEATURES / "train_width"
FILLED = (0.2, 0.3, 0.4, 1.0)
SIDES = ((0.3, 0.2), (0.2, 0.3), (0.4, 0.2), (0.2, 0.4))
SMALL = (0.3, 0.4, 1.0)


def variants(exp, frame, box, mask):
    size = frame.shape[1::-1]

    def cut(w, h):
        x1, _, x2, _ = F.window(exp, box, w, size)
        _, y1, _, y2 = F.window(exp, box, h, size)
        return frame[y1:y2, x1:x2].copy(), mask[y1:y2, x1:x2]

    center = cut(0.2, 0.2)[0]
    if not F.usable(center):
        return None
    out = {}
    for r in FILLED:
        crop, inside = cut(r, r)
        if inside.any():
            crop[~inside] = np.round(crop[inside].mean(0))
        out[f"f{r}"] = crop
    for w, h in SIDES:
        out[f"w{w}h{h}"] = cut(w, h)[0]
    for r in SMALL:
        out[f"l{r}"] = cv2.resize(cut(r, r)[0], center.shape[1::-1], interpolation=cv2.INTER_AREA)
    square = {}
    for r in (0.2, 0.25, 0.3, 0.4, 0.6, 1.0):  # CLIP sees the central square of the crop
        _, inside = cut(r, r)
        h, w = inside.shape
        s = min(h, w)
        square[r] = inside[(h - s) // 2 : (h - s) // 2 + s, (w - s) // 2 : (w - s) // 2 + s].mean()
    return out, list(square.values())


def main():
    match, exp = sys.argv[1], F.load_experiment()
    exp.configure_logging("WARNING")
    models = F.Models(exp)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, load in F.tracking_clips(exp, "train"):
        target = OUT / f"{name}.npz"
        if str(game_id(SPLITS / "train" / name)) != match or target.exists():
            continue
        start, frames = time.time(), load()
        crops, meta, square = F.defaultdict(list), [], []
        for (key, _, rows), frame in zip(frames, models.pool.map(lambda f: f[1](), frames)):
            size = frame.shape[1::-1]
            kept = [(r, b) for r in rows if (b := exp.clamp_box(*map(float, r[3:]), *size)) is not None]
            if not kept:
                continue
            for (row, box), mask in zip(kept, models.masks(frame, [b for _, b in kept])):
                made = variants(exp, frame, box, mask)
                if made is None:
                    continue
                for k, crop in made[0].items():
                    crops[k].append(crop)
                square.append(made[1])
                meta.append([key, row[0], row[1], row[2]])
        out = {"meta": np.array(meta, np.int64), "square": np.array(square, np.float32)}
        for k, v in crops.items():
            hist = np.stack([F.hist32(c) for c in v])
            out[k] = np.concatenate([models.embed("clip", v), hist], axis=1)
        temporary = OUT / f".{name}.tmp.npz"
        np.savez(temporary, **out)
        temporary.rename(target)
        print(name, len(meta), f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
