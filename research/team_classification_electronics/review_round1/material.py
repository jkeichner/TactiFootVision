# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "numpy==2.1.1", "scipy==1.16.2", "scikit-learn==1.5.2", "pandas==2.3.3",
#   "torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.0", "opencv-python==4.12.0.88",
#   "umap-learn==0.5.7", "numba==0.62.1", "pynndescent==0.5.13",
#   "pillow", "tqdm", "pyyaml", "pyarrow", "hydra-core>=1.3.2", "iopath>=0.1.10",
# ]
# ///
"""Region crops of single frames for figures, and extraction times of one process on six held-out clips."""

import json
import os
from pathlib import Path

import features as F
import numpy as np

cv2, out = F.cv2, Path(os.environ.get("TF_OUT", "."))
FRAMES = {
    "test": ["SNMOT-116", "SNMOT-132", "SNMOT-190"],
    "valid": ["SNGS-021", "SNGS-040", "SNGS-045", "SNGS-050", "SNGS-055", "SNGS-060", "SNGS-075"],
}
TIMED = 2  # clips per match, held-out A

exp = F.load_experiment()
exp.configure_logging("WARNING")
models = F.Models(exp)
sources = {"test": dict(F.tracking_clips(exp, "test")), "valid": dict(F.gsr_clips())}
for split, clips in FRAMES.items():
    for clip in clips:
        if clip not in sources[split]:
            print("no clip", clip, flush=True)
            continue
        frames = sources[split][clip]()
        for at in (len(frames) // 4, len(frames) // 2):
            key, load, rows = frames[at]
            frame = load()
            size = frame.shape[1::-1]
            kept = [(r, b) for r in rows if (b := exp.clamp_box(*map(float, r[3:]), *size))]
            boxes = [b for _, b in kept]
            masks, joints = models.masks(frame, boxes), models.shoulders_hips(frame, boxes)
            folder = out / "crops" / f"{split}_{clip}_{key}"
            folder.mkdir(parents=True)
            cv2.imwrite(str(folder / "frame.jpg"), frame)
            index = []
            for i, ((row, box), mask) in enumerate(zip(kept, masks)):
                x1, y1, x2, y2 = box
                a, t, c, d = F.window(exp, box, 0.2, size)
                torso = F.torso_mask(joints[i], box, mask)
                parts = {"box": frame[y1:y2, x1:x2], "center": frame[t:d, a:c]}
                parts |= {n: F.cut(frame, m, "black")[0] for n, m in (("sam2", mask), ("torso", torso)) if m.any()}
                for name, crop in parts.items():
                    if crop.size:
                        cv2.imwrite(str(folder / f"{i:02d}_{name}.png"), crop)
                index.append({"i": i, "track": int(row[0]), "team": int(row[1]), "gk": bool(row[2]), "box": box})
            (folder / "index.json").write_text(json.dumps(index, default=int))

names = sorted(sources["test"])
seconds = {}
for clip in names[:: max(1, len(names) // (3 * TIMED))][: 3 * TIMED]:
    seconds[clip] = F.clip_features(exp, models, sources["test"][clip](), "test")["seconds"].tolist()
    print(clip, np.round(seconds[clip], 1), flush=True)
(out / "seconds.json").write_text(json.dumps({"order": ["sam2", "pose", "parse", "clip x7", "siglip x5"], **seconds}))
