"""B0 and its two reference rows: the package's HomographyEstimator on the cached keypoints.

Frozen before scoring (METRICS.md, Protocol): keypoint model
``pitch_yolo11m_pose.pt`` (sha256 5be9954a...) at 960 on a square canvas,
instance threshold 0.1 (pitch-keypoints 03's), keypoint threshold 0.3,
RANSAC 2 m, ``smoothing_window=1``, ``max_age=50``, line refinement with its
default thresholds and the detector's people boxes as mask; ``final`` =
``smooth_homographies`` with its defaults. B0-kp: the same without the line
refinement. B0-default: the package defaults (``HomographyEstimator()``:
keypoint threshold 0.5, RANSAC 10 m, ``smoothing_window=3``, ``max_age=50``,
no refinement), the default preset's instance threshold 0.5, no post-process.
"""

from dataclasses import dataclass

import numpy as np
import supervision as sv

from hbench.method import Method, Step, register
from hbench.smooth import smooth


@dataclass(frozen=True)
class EstimatorConfig:
    instance_conf: float = 0.1
    min_confidence: float = 0.3
    ransac_threshold: float = 2.0
    smoothing_window: int = 1
    max_age: int | None = 50
    refine_with_lines: bool = True
    smooth_final: bool = True


class PackageEstimator(Method):
    """``tv.pitch.HomographyEstimator`` frame by frame; ``final`` = ``smooth_homographies`` when configured."""

    def __init__(self, config: EstimatorConfig) -> None:
        super().__init__(config)
        self.needs_frame = config.refine_with_lines

    def start(self, info) -> None:
        from tactifoot_vision.pitch import HomographyEstimator

        super().start(info)
        c = self.config
        self.estimator = HomographyEstimator(
            min_confidence=c.min_confidence,
            ransac_threshold=c.ransac_threshold,
            smoothing_window=c.smoothing_window,
            max_age=c.max_age,
            refine_with_lines=c.refine_with_lines,
        )

    def step(self, frame, boxes, index) -> Step:
        found = self.info.inputs.keypoints(index, frame)
        keypoints = None
        if (
            found.instance_conf >= self.config.instance_conf
            and np.isfinite(found.xy).all()
        ):
            keypoints = sv.KeyPoints(xy=found.xy[None], confidence=found.conf[None])
        matrix = self.estimator.update(keypoints, frame, boxes)
        fit = self.estimator.line_fit
        fresh = self.estimator.used_indices is not None or fit is not None
        confidence = None
        if self.config.refine_with_lines and matrix is not None:
            confidence = fit.inlier_share if fit is not None else 0.0
        return Step(None if matrix is None else matrix.copy(), fresh, confidence)

    def finish(self, steps):
        if not self.config.smooth_final:
            return None
        info = self.info
        return smooth([s.matrix for s in steps], info.fps, (info.width, info.height))


B0 = EstimatorConfig()
register("B0", PackageEstimator, B0)
register("B0-kp", PackageEstimator, EstimatorConfig(refine_with_lines=False))
register(
    "B0-default",
    PackageEstimator,
    EstimatorConfig(
        instance_conf=0.5,
        min_confidence=0.5,
        ransac_threshold=10.0,
        smoothing_window=3,
        refine_with_lines=False,
        smooth_final=False,
    ),
)


class SingleFrame(PackageEstimator):
    """B0 with every frame on its own (the estimator reset before each): the old per-frame evaluation, for the sanity check."""

    def step(self, frame, boxes, index) -> Step:
        self.estimator.reset()
        return super().step(frame, boxes, index)


register("B0-single", SingleFrame, EstimatorConfig(smooth_final=False))
