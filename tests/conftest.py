"""Fixtures shared by several test modules."""

import os
from pathlib import Path

import pytest

# One thread per process, set before numpy and torch load: on the tests' tiny
# matrices and networks a thread pool costs far more than it gives, above all
# when several pytest workers or suites share the cores.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from tactifoot_vision.pipeline import POSTPROCESSES

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture
def postprocess_registry(monkeypatch):
    """``POSTPROCESSES``, with whatever a test registers removed afterwards."""
    monkeypatch.setattr(POSTPROCESSES, "_factories", dict(POSTPROCESSES._factories))
    return POSTPROCESSES


# ----------------------------------------- checkpoints of the -m model tests
# The files in models/; each trained one has a .json sidecar.
@pytest.fixture(scope="session")
def detector_weights() -> Path:
    """The football detector: YOLO11l at 1280, ball/goalkeeper/player/referee."""
    return MODELS_DIR / "detector_yolo11l.pt"


@pytest.fixture(scope="session")
def pose_checkpoint() -> Path:
    """A YOLO pose checkpoint (the former pitch keypoint model): a task the detector refuses."""
    return MODELS_DIR / "pitch_yolo11m_pose.pt"


@pytest.fixture(scope="session")
def line_weights() -> Path:
    """The pitch line model r18s2w640 trained through tv.train (``_tvtrain``; its manifest, with the sha256, beside it)."""
    return MODELS_DIR / "pitch_lines_r18s2w640_tvtrain.pt"


@pytest.fixture(scope="session")
def rfdetr_coco_weights() -> Path:
    """RF-DETR base with the COCO classes."""
    return MODELS_DIR / "rfdetr_base.pth"


@pytest.fixture(scope="session")
def rfdetr_sample_weights() -> Path:
    """RF-DETR base fine-tuned for one epoch on football_yolo_sample100: football
    classes and a recorded size, but no accuracy to speak of."""
    return MODELS_DIR / "rfdetr_smoketest_sample.pth"


@pytest.fixture(scope="session")
def yolo_football_weights() -> Path:
    """YOLO11m trained on football_yolo, the YOLO to compare RF-DETR with."""
    path = MODELS_DIR / "yolo11m_football.pt"
    if not path.is_file():
        pytest.skip(f"no football YOLO11m checkpoint at {path}")
    return path


@pytest.fixture(scope="session")
def rfdetr_football_weights() -> Path:
    """RF-DETR base fine-tuned on football_yolo, accurate enough to score."""
    path = MODELS_DIR / "rfdetr_football.pth"
    if not path.is_file():
        pytest.skip(f"no fine-tuned football RF-DETR checkpoint at {path}")
    return path
