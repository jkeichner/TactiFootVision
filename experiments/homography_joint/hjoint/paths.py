"""Where approach C keeps its data, runs and weights."""

import os
from pathlib import Path

JOINT = Path(
    os.environ.get(
        "HJOINT_STORAGE", "/mnt/storage/tactifoot_research/homography_bench/joint"
    )
)
DATA = JOINT / "data"
RUNS = JOINT / "runs"
WEIGHTS = JOINT / "weights"
GPU_YIELD = JOINT.parent / "GPU_YIELD"
