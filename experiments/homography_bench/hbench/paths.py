"""Where the benchmark reads data and writes caches and results."""

import os
import subprocess
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
REPO = BENCH.parents[1]
DATA = REPO / "data"
MODELS = REPO / "models"
STORAGE = Path(
    os.environ.get("HBENCH_STORAGE", "/mnt/storage/tactifoot_research/homography_bench")
)
CACHE = STORAGE / "cache"
RUNS = STORAGE / "runs"
TABLES = BENCH / "results"

GSR_SPLITS = ("valid", "test")
CALIB_SPLITS = ("calib-valid", "calib-test")
SPLITS = GSR_SPLITS + CALIB_SPLITS

KEYPOINT_WEIGHTS = MODELS / "pitch_yolo11m_pose.pt"
DETECTOR_WEIGHTS = MODELS / "detector_yolo11l.pt"


def gsr_root(split: str) -> Path:
    """The GSR split with every frame on disk.

    ``data/SoccerNetGS/test`` keeps only every 5th image, so the full test
    split was downloaded again under the storage folder.
    """
    full = STORAGE / "data" / "SoccerNetGS" / split
    if full.exists():
        return full
    return DATA / "SoccerNetGS" / split


def calib_root(split: str) -> Path:
    return DATA / "SoccerNetCalibration" / split.removeprefix("calib-")


def git_commit() -> str:
    try:
        sha = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")
