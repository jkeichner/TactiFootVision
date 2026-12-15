"""Cached network outputs: the detector's people boxes and the keypoint model's first instance, per frame.

One ``.npz`` per clip (GSR) or per split (SN-Calib, ``images.npz``) under
``<storage>/cache/<split>/``, with ``manifest.json`` beside them naming the
weights' hashes, the settings and the commit. A file is written only once
its clip is complete, so an interrupted build resumes where it stopped.
"""

import hashlib
import json
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from hbench import data, networks, paths


@dataclass
class CachedClip:
    """Network outputs of one clip's frames, in frame order."""

    kp_xy: np.ndarray  # (N, 32, 2) float32, NaN without an instance
    kp_conf: np.ndarray  # (N, 32)
    kp_instance: np.ndarray  # (N,)
    box_offsets: np.ndarray  # (N + 1,): frame i's boxes are boxes[o[i]:o[i+1]]
    boxes: np.ndarray  # (M, 4) xyxy
    box_conf: np.ndarray  # (M,)

    def __len__(self) -> int:
        return len(self.kp_xy)

    def keypoints(self, index: int) -> networks.Keypoints:
        return networks.Keypoints(
            self.kp_xy[index], self.kp_conf[index], float(self.kp_instance[index])
        )

    def people(self, index: int) -> np.ndarray:
        return self.boxes[self.box_offsets[index] : self.box_offsets[index + 1]]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_dir(split: str) -> Path:
    return paths.CACHE / split


def cache_file(split: str, clip: str) -> Path:
    return cache_dir(split) / f"{clip}.npz"


def load(split: str, clip: str) -> CachedClip:
    with np.load(cache_file(split, clip)) as f:
        return CachedClip(**{k: f[k] for k in CachedClip.__dataclass_fields__})


def manifest() -> dict:
    return {
        "keypoint_weights": str(paths.KEYPOINT_WEIGHTS.resolve()),
        "keypoint_sha256": sha256(paths.KEYPOINT_WEIGHTS),
        "keypoint_settings": networks.KEYPOINT_SETTINGS,
        "detector_weights": str(paths.DETECTOR_WEIGHTS.resolve()),
        "detector_sha256": sha256(paths.DETECTOR_WEIGHTS),
        "detector_settings": networks.DETECTOR_SETTINGS,
    }


def read_frames(frame_paths: list[Path], prefetch: int = 8) -> Iterator[np.ndarray]:
    """Decoded frames in order, read ahead on threads."""
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(cv2.imread, str(p)) for p in frame_paths[:prefetch]]
        for i in range(len(frame_paths)):
            frame = futures[i].result()
            if frame is None:
                raise FileNotFoundError(frame_paths[i])
            if i + prefetch < len(frame_paths):
                futures.append(pool.submit(cv2.imread, str(frame_paths[i + prefetch])))
            futures[i] = None
            yield frame


def compute(nets: networks.Networks, frame_paths: list[Path]) -> CachedClip:
    xy, conf, inst, offsets, boxes, box_conf = [], [], [], [0], [], []
    for frame in read_frames(frame_paths):
        k = nets.keypoints(frame)
        b, c = nets.people(frame)
        xy.append(k.xy)
        conf.append(k.conf)
        inst.append(k.instance_conf)
        boxes.append(b)
        box_conf.append(c)
        offsets.append(offsets[-1] + len(b))
    return CachedClip(
        np.stack(xy).astype(np.float32),
        np.stack(conf).astype(np.float32),
        np.asarray(inst, np.float32),
        np.asarray(offsets, np.int64),
        np.concatenate(boxes).reshape(-1, 4).astype(np.float32),
        np.concatenate(box_conf).astype(np.float32),
    )


_lock = threading.Lock()


def build(
    split: str, clips: list[str] | None = None, device: str | None = None
) -> None:
    """Fill the cache of ``split`` (every clip, or ``clips``), skipping complete clips."""
    folder = cache_dir(split)
    folder.mkdir(parents=True, exist_ok=True)
    record = manifest()
    record_path = folder / "manifest.json"
    if record_path.exists():
        old = json.loads(record_path.read_text())
        for key in (
            "keypoint_sha256",
            "detector_sha256",
            "keypoint_settings",
            "detector_settings",
        ):
            if old[key] != record[key]:
                raise SystemExit(
                    f"{folder} was built with another {key}; use a new storage folder"
                )
        record = old
    record.setdefault("built", [])
    units = data.cache_units(split)
    if clips:
        units = {c: units[c] for c in clips}
    todo = [c for c in units if not cache_file(split, c).exists()]
    if not todo:
        return
    nets = networks.Networks(device)
    for clip in todo:
        started = time.perf_counter()
        cached = compute(nets, units[clip])
        tmp = cache_file(split, clip).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **cached.__dict__)
        tmp.rename(cache_file(split, clip))
        print(
            f"{split}/{clip}: {len(cached)} frames, {time.perf_counter() - started:.0f} s",
            flush=True,
        )
        with _lock:
            record["built"].append(
                {
                    "clip": clip,
                    "frames": len(cached),
                    "commit": paths.git_commit(),
                    "at": datetime.now(UTC).isoformat(timespec="seconds"),
                }
            )
            record_path.write_text(json.dumps(record, indent=1) + "\n")
