"""The two networks every candidate may use: the package detector and the pitch keypoint model.

Both are run as B0 runs them, so the cache and the cost run see the same
outputs: the detector at its checkpoint size (1280) with ``conf=0.3`` and
``iou=0.5`` (the default preset), people only; the keypoint model at 960 on
the frame padded to a centred grey square (its manifest: it was trained on
square canvases), first instance only, kept whatever its confidence.
"""

from dataclasses import dataclass

import numpy as np

from hbench import paths

DETECTOR_SETTINGS = {"conf": 0.3, "iou": 0.5, "imgsz": None, "people_only": True}
KEYPOINT_SETTINGS = {"imgsz": 960, "input": "square", "pad_value": 114, "conf": 0.01}
NUM_KEYPOINTS = 32


@dataclass
class Keypoints:
    """The keypoint model's first instance: ``xy`` (32, 2) and ``conf`` (32,) in frame pixels, NaN without one."""

    xy: np.ndarray
    conf: np.ndarray
    instance_conf: float

    @classmethod
    def empty(cls) -> "Keypoints":
        return cls(
            np.full((NUM_KEYPOINTS, 2), np.nan, np.float32),
            np.zeros(NUM_KEYPOINTS, np.float32),
            0.0,
        )


def square_canvas(
    frame: np.ndarray, pad_value: int = 114
) -> tuple[np.ndarray, int, int]:
    """``frame`` centred on a square grey canvas, and the (x, y) offset of its corner."""
    h, w = frame.shape[:2]
    side = max(h, w)
    canvas = np.full((side, side, 3), pad_value, frame.dtype)
    x0, y0 = (side - w) // 2, (side - h) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = frame
    return canvas, x0, y0


class Networks:
    """The detector and the keypoint model, loaded once."""

    def __init__(self, device: str | None = None, *, detector: bool = True) -> None:
        import tactifoot_vision as tv

        self.keypoint_model = tv.load_model(
            "yolo_pose",
            paths.KEYPOINT_WEIGHTS,
            conf=KEYPOINT_SETTINGS["conf"],
            imgsz=KEYPOINT_SETTINGS["imgsz"],
            device=device,
        )
        self.detector = (
            tv.load_model(
                "yolo",
                paths.DETECTOR_WEIGHTS,
                conf=DETECTOR_SETTINGS["conf"],
                iou=DETECTOR_SETTINGS["iou"],
                device=device,
            )
            if detector
            else None
        )

    def people(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """People boxes (xyxy) and their confidences: every class but the ball."""
        found = self.detector.predict(frame)
        people = found[found.data["class_name"] != "ball"]
        return people.xyxy.astype(np.float32), people.confidence.astype(np.float32)

    def keypoints(self, frame: np.ndarray) -> Keypoints:
        canvas, x0, y0 = square_canvas(frame, KEYPOINT_SETTINGS["pad_value"])
        found = self.keypoint_model.predict(canvas)
        if len(found) == 0:
            return Keypoints.empty()
        xy = found.xy[0].astype(np.float32) - np.array([x0, y0], np.float32)
        return Keypoints(
            xy,
            found.confidence[0].astype(np.float32),
            float(found.data["box_confidence"][0]),
        )
