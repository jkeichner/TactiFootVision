"""ByteTrack (from the ``trackers`` library) behind the :class:`Tracker` interface."""

import logging

import numpy as np
import supervision as sv

from tactifoot_vision.enums import TrackerType
from tactifoot_vision.tracking.base import TRACKERS, Tracker

logger = logging.getLogger(__name__)


@TRACKERS.register(TrackerType.BYTETRACK)
class ByteTrackTracker(Tracker):
    """Box-only multi-object tracking with ByteTrack's two-round matching.

    It runs ``trackers.BoTSORTTracker`` without camera motion and appearance,
    which leaves ByteTrack as ``sv.ByteTrack`` had it: IoU fused with the
    detection score, then a round on IoU alone in which weak detections keep
    the tracks of the last frame. Single tracks can still differ, and
    ``sv.ByteTrack`` also spent an id on every box seen only once; on
    SoccerNet's 49 test clips HOTA and IDF1 are as good as its were.
    ``trackers.ByteTrackTracker`` never fuses the score and lets weak
    detections revive lost tracks, so its tracks differ more.

    Args:
        track_activation_threshold: detections above this confidence are matched
            first; a new track needs 0.1 more.
        lost_track_buffer: frames (at 30 fps; scaled to ``frame_rate``) a lost track is kept.
        minimum_matching_threshold: IoU-cost threshold for matching tracks and detections.
        frame_rate: fixed frame rate; ``None`` uses the fps passed to :meth:`reset`.
        minimum_consecutive_frames: frames a track must be seen before it gets an id.
    """

    name = TrackerType.BYTETRACK.value

    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        frame_rate: float | None = None,
        minimum_consecutive_frames: int = 1,
    ) -> None:
        self.track_activation_threshold = track_activation_threshold
        self.lost_track_buffer = lost_track_buffer
        self.minimum_matching_threshold = minimum_matching_threshold
        self.frame_rate = frame_rate
        self.minimum_consecutive_frames = minimum_consecutive_frames
        self.reset()

    def reset(self, fps: float | None = None) -> None:
        from trackers import BoTSORTTracker

        rate = self.frame_rate or fps or 30.0
        self._tracker = BoTSORTTracker(
            # In frames of this video; sv.ByteTrack dropped a track one frame late.
            lost_track_buffer=max(1, int(round(rate) / 30 * self.lost_track_buffer))
            + 1,
            frame_rate=30,
            high_conf_det_threshold=self.track_activation_threshold,
            track_activation_threshold=self.track_activation_threshold + 0.1,
            minimum_iou_threshold_first_assoc=1 - self.minimum_matching_threshold,
            minimum_iou_threshold_second_assoc=0.5,
            minimum_iou_threshold_unconfirmed_assoc=0.3,
            # The library counts the detection that starts a track, sv.ByteTrack
            # did not; at 1 the first frame's tracks get their ids at once.
            minimum_consecutive_frames=self.minimum_consecutive_frames + 1,
            instant_first_frame_activation=self.minimum_consecutive_frames == 1,
            enable_cmc=False,
        )
        logger.debug("ByteTrack reset at %.2f fps", rate)

    def update(self, detections: sv.Detections, frame: np.ndarray) -> sv.Detections:
        if detections.confidence is None and len(detections):
            raise ValueError("ByteTrack needs detection confidences")
        # Called on empty frames too, so lost tracks age. The library reorders
        # the detections, so it gets their indices and the ids go back by them.
        tracked = self._tracker.update(
            sv.Detections(
                xyxy=detections.xyxy,
                confidence=detections.confidence,
                data={"index": np.arange(len(detections))},
            )
        )
        ids = np.full(len(detections), -1)
        ids[tracked.data["index"]] = tracked.tracker_id
        kept = detections[ids >= 0]
        kept.tracker_id = ids[ids >= 0] + 1  # ids count from 1
        return kept
