# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "numpy==2.1.1", "scipy==1.16.2", "scikit-learn==1.5.2", "pandas==2.3.3",
#   "torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.0", "opencv-python==4.12.0.88",
#   "umap-learn==0.5.7", "numba==0.62.1", "pynndescent==0.5.13",
#   "pillow", "tqdm", "pyyaml", "pyarrow", "hydra-core>=1.3.2", "iopath>=0.1.10",
# ]
# ///
"""Features of every box and region variant of PROTOCOL.md, one .npz per clip. No scores here.

A finished clip is skipped, so the job can be stopped and started again.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "koshkina")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from extract import track_roles  # noqa: E402  (the module of the November revision)
from january import REPO, SPLITS, Clip, experiment_args, load_experiment, make_sam2, usable  # noqa: E402
from koshkina import hist8_single, preprocess_crop  # noqa: E402

FEATURES = Path("/home/kuba/tactifoot_team_review_r1/features")
GSR = REPO / "data/SoccerNetGS/valid"
V3 = Path("/mnt/storage/tactifoot_research/detector_data/raw/soccernet_v3")
TRACKED = Path("/home/kuba/tactifoot_bytetrack_bench/track_0.3/new")
POSE = ("usyd-community/vitpose-base-simple", "a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45")
PARSE = ("mattmdjaga/segformer_b2_clothes", "584abc1e1d260e23c0fc627c5217a09b2b461046")

SHARES = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
HEIGHTS = (0.2, 0.3, 0.4, 0.6)
REGIONS = ("sam2_black", "sam2_mean", "parse_mean", "pose_box")
HELD = {"clip": ("c0.2", "c1.0", *REGIONS, "sam2_box"), "siglip": ("c0.2", *REGIONS), "resnet": ("c0.2",)}
EMBED = {
    "train": {
        "clip": ("c0.1", "c0.15", "c0.25", *(f"p{v}" for v in HEIGHTS), *HELD["clip"]),
        "siglip": ("c0.1", "c0.15", "c0.25", *HELD["siglip"]),
    },
    "test": HELD,
    "valid": HELD,
    "v3": HELD,
    "detected": {"clip": ("c0.2",), "siglip": ("c0.2",)},
}


# --- boxes: (frame key, image loader, rows of [track, team, goalkeeper, x, y, w, h]) -------------------------------


def tracking_clips(exp, split):
    args = experiment_args(exp, Path("/tmp/unused"), "clip")
    for seq in sorted(p for p in (SPLITS / split).iterdir() if (p / "seqinfo.ini").is_file()):

        def load(seq=seq):
            clip = Clip(exp, seq, args)
            roles = track_roles(seq)
            gt = clip.gt[clip.gt["frame"].isin(set(clip.frames)) & clip.gt["track_id"].isin(clip.teams)]
            rows = defaultdict(list)
            for b in gt.itertuples():
                t = int(b.track_id)
                rows[int(b.frame)].append([t, clip.teams[t], roles[t] == "goalkeeper", b.x, b.y, b.w, b.h])
            return [(f, image_file(seq / f"img1/{f:06d}.jpg"), rows[f]) for f in sorted(rows)]

        yield seq.name, load


def gsr_clips():
    for seq in sorted(GSR.glob("SNGS-*")):

        def load(seq=seq):
            data = json.loads((seq / "Labels-GameState.json").read_text())
            frame_of = {i["image_id"]: int(Path(i["file_name"]).stem) for i in data["images"]}
            rows = defaultdict(list)
            for a in data["annotations"]:
                info = a.get("attributes") or {}
                if info.get("role") not in ("player", "goalkeeper") or info.get("team") not in ("left", "right"):
                    continue
                f = frame_of[a["image_id"]]
                if f % 5 == 1:
                    b = a["bbox_image"]
                    gk = info["role"] == "goalkeeper"
                    rows[f].append([a["track_id"], int(info["team"] == "right"), gk, b["x"], b["y"], b["w"], b["h"]])
            return [(f, image_file(seq / f"img1/{f:06d}.jpg"), rows[f]) for f in sorted(rows)]

        yield seq.name, load


def v3_halves():
    for labels in sorted(V3.glob("*/*/*/Labels-v3.json")):
        actions = json.loads(labels.read_text())["actions"]
        if {a["imageMetadata"]["set"] for a in actions.values()} != {"test"}:
            continue
        for half in (1, 2):
            frames, track = [], 0
            for name, action in actions.items():
                if action["imageMetadata"]["half"] != half:
                    continue
                rows = []
                for b in action["bboxes"]:
                    role = b["class"]
                    if role.startswith(("Player team", "Goalkeeper team")):
                        p = b["points"]
                        x, y = min(p["x1"], p["x2"]), min(p["y1"], p["y2"])
                        w, h = abs(p["x2"] - p["x1"]), abs(p["y2"] - p["y1"])
                        rows.append([track, int(role.endswith("right")), role.startswith("Goal"), x, y, w, h])
                        track += 1
                if rows:
                    size = (action["imageMetadata"]["width"], action["imageMetadata"]["height"])
                    frames.append(
                        (int(Path(name).stem), image_zip(labels.with_name("Frames-v3.zip"), name, size), rows)
                    )
            if track >= 40:
                league, _, match = labels.parts[-4:-1]
                yield f"{league}__{match.replace(' ', '_')}__h{half}", lambda frames=frames: frames


def detected_clips():
    for path in sorted(TRACKED.glob("SNMOT-*.npz")):

        def load(path=path):
            z = np.load(path)
            rows = defaultdict(list)
            for (f, x1, y1, x2, y2, t), name in zip(z["rows"], z["names"]):
                if f % 5 == 0 and name in ("player", "goalkeeper"):
                    rows[int(f) + 1].append([int(t), -1, name == "goalkeeper", x1, y1, x2 - x1, y2 - y1])
            return [(f, image_file(SPLITS / f"test/{path.stem}/img1/{f:06d}.jpg"), rows[f]) for f in sorted(rows)]

        yield path.stem, load


def image_file(path):
    return lambda: cv2.imread(str(path))


def image_zip(path, name, size):
    def read():
        with zipfile.ZipFile(path) as z:
            image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
        if image.shape[1::-1] != size:
            raise ValueError(f"{path} {name}: {image.shape} against {size}")
        return image

    return read


# --- models ---------------------------------------------------------------------------------------------------------


class Models:
    def __init__(self, exp):
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation, VitPoseForPoseEstimation

        self.sam2 = make_sam2(exp, audit=False)
        self.clip, self.siglip = exp.get_embedder("clip"), exp.get_embedder("siglip")
        self.resnet = exp.get_embedder("resnet", resnet_batch_size=16)
        self.pose_in = AutoImageProcessor.from_pretrained(POSE[0], revision=POSE[1])
        self.pose = VitPoseForPoseEstimation.from_pretrained(POSE[0], revision=POSE[1]).cuda().eval()
        self.parse_in = AutoImageProcessor.from_pretrained(PARSE[0], revision=PARSE[1])
        self.parse = SegformerForSemanticSegmentation.from_pretrained(PARSE[0], revision=PARSE[1]).cuda().eval()
        self.pool = ThreadPoolExecutor(8)

    @torch.inference_mode()
    def masks(self, frame, boxes):
        self.sam2.prepare_frame(frame)
        self.sam2.normalize = True
        m, _, _ = self.sam2._predictor.predict(box=np.float32(boxes), multimask_output=False)
        return (m[:, 0] if m.ndim == 4 else m).astype(bool)

    @torch.inference_mode()
    def shoulders_hips(self, frame, boxes):
        xywh = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.pose_in(rgb, boxes=[xywh], return_tensors="pt").to("cuda")
        found = self.pose_in.post_process_pose_estimation(self.pose(**inputs), boxes=[np.float32(xywh)])[0]
        return [
            (p["keypoints"].cpu().numpy()[[5, 6, 12, 11]], p["scores"].cpu().numpy()[[5, 6, 12, 11]]) for p in found
        ]

    @torch.inference_mode()
    def shirts(self, crops):
        out = []
        chunks = [crops[i : i + 2] for i in range(0, len(crops), 2)]

        def prepare(chunk):
            return self.parse_in([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in chunk], return_tensors="pt").pixel_values

        for chunk, pixels in zip(chunks, self.pool.map(prepare, chunks)):
            with torch.autocast("cuda", torch.float16):
                logits = self.parse(pixel_values=pixels.cuda()).logits
            for one, crop in zip(logits.float(), chunk):
                full = torch.nn.functional.interpolate(one[None], size=crop.shape[:2], mode="bilinear")[0].argmax(0)
                out.append(((full == 4) | (full == 7)).cpu().numpy())
        return out

    @torch.inference_mode()
    def embed(self, name, crops):
        keep = [i for i, c in enumerate(crops) if usable(c)]
        if name == "resnet":
            got = self.resnet._extract_features([crops[i] for i in keep])
        else:
            process = self.clip.processor if name == "clip" else self.siglip._siglip_processor
            chunks = [keep[i : i + 64] for i in range(0, len(keep), 64)]

            def prepare(chunk):
                rgb = [cv2.cvtColor(crops[i], cv2.COLOR_BGR2RGB) for i in chunk]
                return process(images=[Image.fromarray(c) for c in rgb], return_tensors="pt").pixel_values

            got = []
            for pixels in self.pool.map(prepare, chunks):
                if name == "clip":
                    got.append(self.clip.model(pixel_values=pixels.cuda()).pooler_output.cpu().numpy())
                else:
                    model = self.siglip._siglip_model
                    got.append(model(pixel_values=pixels.cuda()).last_hidden_state.mean(1).cpu().numpy())
            got = np.concatenate(got)
        out = np.full((len(crops), got.shape[1]), np.nan, np.float32)
        out[keep] = got
        return out


# --- regions and descriptors ----------------------------------------------------------------------------------------


def bounds(mask):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return (x, y, x + w, y + h) if w else None


def cut(image, mask, fill):
    """Bounds of the mask; outside it black or the mean colour of the inside."""
    x1, y1, x2, y2 = bounds(mask)
    crop, inside = image[y1:y2, x1:x2].copy(), mask[y1:y2, x1:x2]
    crop[~inside] = 0 if fill == "black" else np.round(crop[inside].mean(0))
    return crop, inside


def hist32(crop, inside=None):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    m = None if inside is None else inside.astype(np.uint8)
    parts = [cv2.calcHist([rgb], [c], m, [32], [0, 256]).ravel() for c in range(3)]
    return np.concatenate([p / max(p.sum(), 1) for p in parts]).astype(np.float32)


def hist8_all(crop):
    image = preprocess_crop(crop)
    parts = [np.histogram(image[..., c], bins=8)[0] for c in range(3)]
    return np.concatenate([p / p.sum() for p in parts]).astype(np.float32)


def lab(crop, inside=None):
    pixels = cv2.cvtColor(np.float32(crop) / 255, cv2.COLOR_BGR2LAB)
    return (pixels.reshape(-1, 3) if inside is None else pixels[inside]).mean(0)


def window(exp, box, ratio, size, height=0.5):
    x1, y1, x2, y2 = exp.center_shrink_box(*box, *size, ratio)
    shift = int(round((height - 0.5) * (box[3] - box[1])))
    return x1, y1 + shift, x2, y2 + shift


def torso_mask(joints, box, mask):
    """Hull of shoulders and hips, dilated by 5% of the box width, inside the player mask."""
    points, score = joints
    torso = np.zeros(mask.shape, np.uint8)
    if score.min() >= 0.3:
        cv2.fillConvexPoly(torso, cv2.convexHull(np.int32(np.round(points))), 1)
        k = 2 * max(1, round(0.05 * (box[2] - box[0]))) + 1
        torso = cv2.dilate(torso, np.ones((k, k), np.uint8))
    return torso.astype(bool) & mask


def big_enough(mask):
    b = bounds(mask)
    return b is not None and mask.sum() >= 16 and min(b[2] - b[0], b[3] - b[1]) >= 4


def clip_features(exp, models, frames, split):
    names = {n for group in EMBED[split].values() for n in group}
    regions = split != "detected"
    crops, feats, meta, clock = defaultdict(list), defaultdict(list), [], defaultdict(float)
    images = models.pool.map(lambda f: f[1](), frames)
    for (key, _, rows), frame in zip(frames, images):
        size = frame.shape[1::-1]
        kept = [(r, b) for r in rows if (b := exp.clamp_box(*map(float, r[3:]), *size)) is not None]
        if not kept:
            continue
        boxes = [b for _, b in kept]
        start = time.perf_counter()
        masks = models.masks(frame, boxes)
        clock["sam2"] += time.perf_counter() - start
        if regions:
            start = time.perf_counter()
            joints = models.shoulders_hips(frame, boxes)
            clock["pose"] += time.perf_counter() - start
            start = time.perf_counter()
            shirts = models.shirts([frame[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes])
            clock["parse"] += time.perf_counter() - start
        for i, (row, box) in enumerate(kept):
            x1, y1, x2, y2 = box
            mask = masks[i]
            failed = not mask.any()
            b = bounds(mask)
            if failed or min(b[2] - b[0], b[3] - b[1]) <= 1:
                failed, mask = True, np.zeros(mask.shape, bool)
                mask[y1:y2, x1:x2] = True
            made = {f"c{r}": window(exp, box, r, size) for r in (0.2, 1.0)}
            if split == "train":
                made |= {f"c{r}": window(exp, box, r, size) for r in (0.1, 0.15, 0.25)}
                made |= {f"p{v}": window(exp, box, 0.2, size, v) for v in HEIGHTS}
            center = None
            for name, (a, t, c, d) in made.items():
                crop = frame[t:d, a:c].copy()
                if not usable(crop):
                    crop = None
                if name == "c0.2":
                    center = crop
                crops[name].append(crop if name in names else None)
                feats[f"hist32/{name}"].append(np.full(96, np.nan) if crop is None else hist32(crop))
            black, inside = cut(frame, mask, "black")
            good = usable(black)
            feats["hist32/sam2"].append(hist32(black, inside) if good else np.full(96, np.nan))
            feats["hist32/sam2_black"].append(hist32(black) if good else np.full(96, np.nan))
            feats["hist8/sam2"].append(hist8_single(preprocess_crop(black)) if good else np.full(24, np.nan))
            feats["hist8/sam2_black"].append(hist8_all(black) if good else np.full(24, np.nan))
            feats["lab/sam2"].append(lab(black, inside) if good else np.full(3, np.nan))
            feats["hist8/c0.2"].append(np.full(24, np.nan) if center is None else hist8_single(preprocess_crop(center)))
            feats["lab/c0.2"].append(np.full(3, np.nan) if center is None else lab(center))
            flags = [failed, False, False]
            if regions:
                crops["sam2_black"].append(black)
                crops["sam2_mean"].append(cut(frame, mask, "mean")[0])
                bx1, by1, bx2, by2 = bounds(mask)
                crops["sam2_box"].append(frame[by1:by2, bx1:bx2].copy())

                shirt = np.zeros(mask.shape, bool)
                shirt[y1:y2, x1:x2] = shirts[i]
                torso = torso_mask(joints[i], box, mask)
                for j, (name, region) in enumerate((("parse", shirt), ("pose", torso)), 1):
                    if big_enough(region):
                        crop, part = cut(frame, region, "black")
                        filled = cut(frame, region, "mean")[0]
                        a, t, c, d = bounds(region)
                        plain = frame[t:d, a:c].copy()
                    else:
                        flags[j] = True
                        crop = filled = plain = center
                        part = None if center is None else np.ones(center.shape[:2], bool)
                    ok = crop is not None
                    feats[f"hist32/{name}"].append(hist32(crop, part) if ok else np.full(96, np.nan))
                    feats[f"hist8/{name}"].append(hist8_single(preprocess_crop(crop)) if ok else np.full(24, np.nan))
                    feats[f"lab/{name}"].append(lab(crop, part) if ok else np.full(3, np.nan))
                    crops[f"{name}_{'mean' if name == 'parse' else 'box'}"].append(filled if name == "parse" else plain)
                share = []
                for r in SHARES:
                    a, t, c, d = window(exp, box, r, size)
                    share.append([mask[t:d, a:c].mean(), shirt[t:d, a:c].mean()])
                for v in HEIGHTS:
                    a, t, c, d = window(exp, box, 0.2, size, v)
                    share.append([mask[t:d, a:c].mean(), shirt[t:d, a:c].mean()] if d > t else [np.nan, np.nan])
                feats["shares"].append(np.ravel(share))
            meta.append([key, row[0], row[1], row[2], x1, y1, x2, y2, *flags])
    out = {k: np.asarray(v, np.float32) for k, v in feats.items()}
    for model, wanted in EMBED[split].items():
        start = time.perf_counter()
        for name in wanted:
            out[f"{model}/{name}"] = models.embed(model, crops[name])
        clock[model] += time.perf_counter() - start
    out["meta"] = np.asarray(meta, np.int64)
    out["seconds"] = np.array([clock[k] for k in ("sam2", "pose", "parse", "clip", "siglip")])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("INDEX", "COUNT"))
    args = parser.parse_args()
    if args.shard[1] > 1:
        torch.cuda.set_per_process_memory_fraction(0.36)
    try:
        import compute_state
    except ImportError:
        compute_state = None
    exp = load_experiment()
    exp.configure_logging("WARNING")
    models = Models(exp)
    sources = {
        "train": lambda: tracking_clips(exp, "train"),
        "test": lambda: tracking_clips(exp, "test"),
        "valid": gsr_clips,
        "v3": v3_halves,
        "detected": detected_clips,
    }
    for split in args.splits:
        folder = FEATURES / split
        folder.mkdir(parents=True, exist_ok=True)
        for n, (name, load) in enumerate(sources[split]()):
            if n == args.limit:
                break
            if n % args.shard[1] != args.shard[0]:
                continue
            target = folder / f"{name}.npz"
            if not target.exists():
                start = time.time()
                out = clip_features(exp, models, load(), split)
                temporary = folder / f".{name}.tmp.npz"
                np.savez(temporary, **out)
                temporary.rename(target)
                times = " ".join(f"{v:.1f}" for v in out["seconds"])
                failed = out["meta"][:, 8:].mean(0).round(4).tolist()
                print(
                    f"{split} {name} boxes {len(out['meta'])} {time.time() - start:.0f}s [{times}] failed {failed}"
                    f" gpu {torch.cuda.max_memory_reserved() / 1e9:.1f} GB",
                    flush=True,
                )
            if compute_state and compute_state.should_stop():
                compute_state.exit_resumable()
    print("done", flush=True)


if __name__ == "__main__":
    main()
