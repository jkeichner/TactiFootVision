"""Seeding every random step a method may take, and single-threaded worker processes."""

import random

import numpy as np


def single_thread() -> None:
    """Worker initializer: OpenCV and torch at one thread (the BLAS variables are set by the caller)."""
    import cv2

    cv2.setNumThreads(1)
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(1)


def seed_everything(seed: int) -> None:
    """Seed ``random``, ``numpy``, OpenCV (RANSAC) and torch."""
    import cv2

    random.seed(seed)
    np.random.seed(seed)
    cv2.setRNGSeed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
