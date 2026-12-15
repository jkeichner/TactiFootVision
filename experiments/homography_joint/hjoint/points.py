"""One frame's line points from the line network (torch-free, so scoring runs on cached points stay light)."""

from dataclasses import dataclass

import numpy as np


@dataclass
class LinePoints:
    """One frame's decoded points: class index, frame pixels (x, y), probability."""

    cls: np.ndarray
    xy: np.ndarray
    prob: np.ndarray

    @classmethod
    def empty(cls) -> "LinePoints":
        return cls(
            np.zeros(0, np.int64), np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
        )
