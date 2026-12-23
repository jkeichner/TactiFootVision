"""The inference pipeline: detection -> tracking -> pitch projection -> teams."""

import copy
import logging
import threading
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import numpy as np
import supervision as sv
from tqdm.auto import tqdm

from tactifoot_vision.data.annotations import Task
from tactifoot_vision.data.video import VideoReader, check_frame_range
from tactifoot_vision.enums import DetectionKey, ObjectKind, Role, TrackerType
from tactifoot_vision.models.base import Model
from tactifoot_vision.pipeline.result import (
    BALL_ANCHOR,
    NO_TEAM,
    PERSON_ANCHOR,
    FrameResult,
    ObjectMasks,
    PipelineResult,
    project_detections,
)
from tactifoot_vision.pitch.fit import LinePoints
from tactifoot_vision.pitch.homography import HomographyEstimator, HomographyFit
from tactifoot_vision.pitch.pitch import SoccerPitch
from tactifoot_vision.pitch.undistortion import FisheyeUndistortion
from tactifoot_vision.teams.classifier import MIN_UMAP_SAMPLES, TeamClassifier
from tactifoot_vision.teams.crops import extract_crops
from tactifoot_vision.tracking.base import Tracker, create_tracker

logger = logging.getLogger(__name__)

# Frames Pipeline.run holds at once, from decoded to finished (6 MB each at 1080p).
FRAMES_IN_FLIGHT = 5

_REFERENCE_HEIGHT = 1080  # px: frame height ball_max_side is given at


def _load_matrix(path: str | Path) -> np.ndarray:
    """A 3x3 matrix from a ``.npy``, or from the ``frame_to_pitch`` array of an ``.npz``."""
    loaded = np.load(path)
    if isinstance(loaded, np.ndarray):
        return loaded
    with loaded:
        if "frame_to_pitch" not in loaded:
            raise ValueError(f"{path} has no array frame_to_pitch")
        return loaded["frame_to_pitch"]


class Pipeline:
    """Turns a match video into per-frame tracks, pitch positions and teams.

    Per frame: detect, split off the ball candidates (the ``ball_class``
    detections no larger than ``ball_max_side``) and take the most
    confident as the ball, track the people,
    find the painted pitch markings with the line model, fit the homography
    to them (causally: this frame and the estimator's state) and project
    everyone onto the pitch (people at the bottom centre of their box, the ball candidates
    at their centre). The pass ends with the steps that need data only it
    has (ADR 0002): every track gets one team by majority vote over the crops
    sampled during the pass. To choose the live ball among the candidates,
    run the :func:`~tactifoot_vision.pipeline.track_ball` post-process.

    Args:
        detector: a detection :class:`Model` (``data["class_name"]`` filled).
        line_model: a ``lines`` :class:`Model` (see
            :class:`~tactifoot_vision.models.PitchLineModel`) finding points
            on the pitch markings, which ``homography`` fits; without it, and
            without ``fixed_homography``, there is no homography and
            ``pitch_xy`` is NaN.
        fixed_homography: one 3x3 frame -> pitch homography for the whole
            video, for a camera that does not move (a calibrated static
            camera): an array, the path of a ``.npy`` holding one, or the
            path of an ``.npz`` with it under ``frame_to_pitch``. Every frame
            then carries this matrix and no line model is run, so
            ``line_model`` must be left out.
        undistortion: a :class:`~tactifoot_vision.pitch.FisheyeUndistortion`
            (or the path of an ``.npz`` it loads) of that static camera, when
            its frames are fisheye images and ``fixed_homography`` holds in
            the undistorted image: the anchors are moved there before the
            projection, and the frames stay as recorded. Needs
            ``fixed_homography``. Each ``FrameResult.homography`` is then a
            matrix of the undistorted image, so what maps the pitch back to
            frame pixels (``visible_area`` in the export, ``track_ball``'s
            ball boxes, drawn pitch lines) is off by the distortion.
        tracker: a :class:`Tracker`, a registered tracker name, or ``None``
            (no tracking; each detection is then classified on its own).
        team_classifier: a :class:`TeamClassifier`, fitted on each run's player
            crops (see ``refit_teams``). ``None`` skips teams.
        refit_teams: fit the team classifier again on every run, so a run on
            another match never inherits the previous match's kits. ``False``
            keeps a classifier that is already fitted (by an earlier run or by
            :meth:`TeamClassifier.fit`) and only fits an unfitted one.
        pitch: pitch model; defaults to ``homography.pitch`` or ``SoccerPitch()``.
        homography: homography estimator; one is created when omitted.
        ball_class: detector class name of the ball.
        ball_max_side: ball candidates whose longer box side exceeds this
            many pixels, scaled to a frame 1080 pixels high, are dropped
            (``None`` keeps all). In SoccerNet GSR valid 2 of the
            40,900 labelled balls are larger; candidates that large are
            mostly people.
        include_classes: people classes to keep (the ball is always kept); ``None`` keeps all.
        team_classes: classes that belong to a team. ``"goalkeeper"`` joins the
            team whose players are nearest on the pitch; the others are
            clustered by kit. Remaining classes (referees) get ``NO_TEAM``.
        team_sample_stride: crop tracks for the team vote every this many
            processed frames (plus the first frame of every track).
        team_samples_per_track: votes kept per track (a uniform random sample of
            its crops), which bounds memory on full matches.
            Both settings only bound the work with a tracker: with
            ``tracker=None`` every detection is its own "track", so every
            team-class person is embedded on every frame.
        crop_scale, crop_center_ratio: crop geometry passed to
            :func:`~tactifoot_vision.teams.extract_crops`.
        keep_masks: keep the tracker's segmentation masks (SAM2) in
            :attr:`FrameResult.masks` so ``FrameAnnotator(draw_masks=True)`` can
            draw them. Each mask is cropped to the pixels it covers
            (:class:`ObjectMasks`), so memory grows with the people's on-screen
            area instead of the frame area: on a wide 1080p broadcast view about
            1 kB per person per frame (~40 MB per minute at 25 fps with 23
            people), where full-frame masks would take 2 MB per person per frame.
            Close-ups cost more. Off by default.
    """

    def __init__(
        self,
        detector: Model,
        line_model: Model | None = None,
        fixed_homography: np.ndarray | str | Path | None = None,
        undistortion: FisheyeUndistortion | str | Path | None = None,
        tracker: Tracker | TrackerType | str | None = TrackerType.BYTETRACK,
        team_classifier: TeamClassifier | None = None,
        refit_teams: bool = True,
        pitch: SoccerPitch | None = None,
        homography: HomographyEstimator | None = None,
        ball_class: str = ObjectKind.BALL,
        ball_max_side: float | None = 45.0,
        include_classes: Sequence[str] | None = None,
        team_classes: Sequence[str] = (Role.PLAYER, Role.GOALKEEPER),
        team_sample_stride: int = 10,
        team_samples_per_track: int = 20,
        crop_scale: float = 0.8,
        crop_center_ratio: float = 0.6,
        keep_masks: bool = False,
    ) -> None:
        if detector.task != Task.DETECT:
            raise ValueError(
                f"detector must be a detection model, got a {detector.task} model"
            )
        if line_model is not None and line_model.task != Task.LINES:
            raise ValueError(
                f"line_model must be a lines model, got a {line_model.task} model"
            )
        if fixed_homography is not None:
            if line_model is not None:
                raise ValueError(
                    "fixed_homography and line_model are two sources of the "
                    "homography; give one"
                )
            if isinstance(fixed_homography, str | Path):
                fixed_homography = _load_matrix(fixed_homography)
            fixed_homography = np.asarray(fixed_homography, dtype=float)
            if fixed_homography.shape != (3, 3):
                raise ValueError(
                    f"fixed_homography must be a 3x3 matrix, got shape {fixed_homography.shape}"
                )
        if undistortion is not None:
            if fixed_homography is None:
                raise ValueError(
                    "undistortion goes with fixed_homography: it moves points into "
                    "the undistorted image that homography is of"
                )
            if isinstance(undistortion, str | Path):
                undistortion = FisheyeUndistortion.load(undistortion)
        if team_sample_stride < 1:
            raise ValueError("team_sample_stride must be >= 1")
        if ball_max_side is not None and ball_max_side <= 0:
            raise ValueError("ball_max_side must be positive or None")
        if pitch is not None and homography is not None and homography.pitch != pitch:
            raise ValueError(
                f"pitch {pitch} differs from the homography estimator's {homography.pitch}"
            )
        self.detector = detector
        self.line_model = line_model
        self.fixed_homography = fixed_homography
        self.undistortion = undistortion
        self.tracker = create_tracker(tracker) if isinstance(tracker, str) else tracker
        self.team_classifier = team_classifier
        self.refit_teams = refit_teams
        self.pitch = pitch or (homography.pitch if homography else SoccerPitch())
        self.homography = homography or HomographyEstimator(self.pitch)
        self.ball_class = str(ball_class)
        self.ball_max_side = ball_max_side
        self.include_classes = (
            None if include_classes is None else tuple(include_classes)
        )
        self.team_classes = tuple(str(name) for name in team_classes)
        self.team_sample_stride = team_sample_stride
        self.team_samples_per_track = team_samples_per_track
        missing = {ball_class, *self.team_classes} - set(detector.class_names)
        if missing:
            logger.warning(
                "The detector has no class %s (it has %s); check ball_class / team_classes",
                ", ".join(sorted(missing)),
                ", ".join(detector.class_names),
            )
        self.crop_scale = crop_scale
        self.crop_center_ratio = crop_center_ratio
        self.keep_masks = keep_masks

    def run(
        self,
        video: str | Path | VideoReader,
        start: int = 0,
        end: int | None = None,
        stride: int = 1,
        progress: bool = True,
    ) -> PipelineResult:
        """Process the frames ``start <= index < end`` every ``stride`` frames.

        ``end=None`` runs to the end of the video, like :meth:`VideoReader.frames`.
        The range is checked before any model runs: a negative ``start``, an
        empty range (``end <= start``) or a ``start`` past the last frame is a
        ``ValueError``.

        The detector, the line model, the tracker, the homography estimator
        and the team embedder each run on a thread of their own, on different
        frames at once; each still gets the frames one at a time and in order,
        so the result is that of a serial pass. They share a frame's array: a
        model or tracker of your own must not write to it, and a
        ``VideoReader`` of your own must yield a new one per frame. At most
        ``FRAMES_IN_FLIGHT`` frames are held. An error in any stage, or Ctrl-C,
        ends the run when the calls under way return (in a process's first run
        with UMAP that can take the 7 s it compiles) and leaves no thread at
        work; a second Ctrl-C does not wait for them.
        """
        reader = video if isinstance(video, VideoReader) else VideoReader(video)
        check_frame_range(start, end, stride)
        if end == start:
            raise ValueError(f"The frame range start={start}, end={end} is empty")
        if reader.frame_count and start >= reader.frame_count:
            raise ValueError(
                f"start={start} is past the end of {reader.path} "
                f"({reader.frame_count} frames)"
            )
        last = reader.frame_count if end is None else min(end, reader.frame_count)
        total = len(range(start, last, stride))
        if self.tracker is not None:
            self.tracker.reset(fps=reader.fps / stride)
        self.homography.reset(frame_rate=reader.fps / stride)
        samples = _TeamSamples(per_key=self.team_samples_per_track)
        frames: list[FrameResult] = []
        keys: list[np.ndarray] = []
        in_flight: deque[Future[tuple[FrameResult, np.ndarray]]] = deque()
        with (
            _Stages() as stages,
            tqdm(
                total=total or None,
                disable=not progress,
                desc="Pipeline",
                unit="frame",
            ) as bar,
        ):
            classifier = self.team_classifier
            fits_teams = classifier is not None and (
                self.refit_teams or not classifier.is_fitted
            )
            warm_up: Future[None] | None = None

            def finish_oldest() -> None:
                nonlocal warm_up
                # raises what any stage of the frame raised
                result, frame_keys = in_flight.popleft().result()
                frames.append(result)
                keys.append(frame_keys)
                bar.update()
                if warm_up is not None:
                    if warm_up.done():
                        warm_up.result()  # raises what it raised
                # Not before: a run with fewer crops uses no UMAP.
                elif fits_teams and samples.stored >= MIN_UMAP_SAMPLES:
                    warm_up = stages.submit("teams", classifier.warm_up)

            for position, (index, frame) in enumerate(
                reader.frames(start=start, end=end, stride=stride)
            ):
                in_flight.append(
                    self._start_frame(
                        stages, index, frame, reader.fps, position, samples
                    )
                )
                if len(in_flight) >= FRAMES_IN_FLIGHT:
                    finish_oldest()
            while in_flight:
                finish_oldest()
            if warm_up is not None:
                warm_up.result()
        logger.info("Processed %d frames of %s", len(frames), reader.path)
        if len(frames) < total:
            logger.warning(
                "%s ended after %d of %d expected frames (unreadable or truncated video?)",
                reader.path,
                len(frames),
                total,
            )
        if self.team_classifier is not None:
            self._assign_teams(frames, keys, samples)
        return PipelineResult(
            frames=frames,
            fps=reader.fps,
            frame_size=reader.size,
            class_names=list(self.detector.class_names),
            pitch=self.pitch,
            video_path=reader.path,
            # without a tracker the keys are made up per detection: no track to key
            track_embeddings=samples.means() if self.tracker is not None else {},
            track_embedding_samples=(
                samples.counts() if self.tracker is not None else {}
            ),
            # the filter the per-frame homographies ran: smooth_homographies works from it
            temporal_filter=self.homography.temporal_filter
            if self.line_model is not None
            else None,
            temporal_filter_recorded=self.line_model is not None,
        )

    # -------------------------------------------------------------- per frame
    def _start_frame(
        self,
        stages: "_Stages",
        index: int,
        frame: np.ndarray,
        fps: float,
        position: int,
        samples: "_TeamSamples",
    ) -> "Future[tuple[FrameResult, np.ndarray]]":
        """Hand one frame to every stage; the future gives its result and object keys."""
        size = (frame.shape[1], frame.shape[0])
        found = stages.submit("detect", self._detect, frame)
        tracked = stages.submit("track", lambda: self._track(found.result()[0], frame))
        points = fitted = None
        if self.line_model is not None:
            points = stages.submit("lines", self.line_model.predict, frame)
            fitted = stages.submit("fit", lambda: self._fit(points.result(), size))

        def finish() -> tuple[FrameResult, np.ndarray]:
            people, masks = tracked.result()
            candidates = found.result()[1]
            matrix, fit = (
                (self.fixed_homography, None) if fitted is None else fitted.result()
            )
            people.data[DetectionKey.PITCH_XY] = project_detections(
                people, PERSON_ANCHOR, matrix, self.undistortion
            )
            candidates.data[DetectionKey.PITCH_XY] = project_detections(
                candidates, BALL_ANCHOR, matrix, self.undistortion
            )
            people.data[DetectionKey.TEAM_ID] = np.full(len(people), NO_TEAM, dtype=int)
            keys = _object_keys(people, samples)
            if self.team_classifier is not None:
                self._sample_crops(frame, people, keys, position, samples)
            result = FrameResult(
                index=index,
                timestamp=index / fps,
                detections=people,
                ball=copy.deepcopy(candidates[:1]),  # a slice would share their arrays
                ball_candidates=candidates,
                line_points=None if points is None else points.result(),
                homography=matrix,
                masks=masks,
                homography_fit=fit,
            )
            return result, keys

        return stages.submit("finish", finish)

    def _detect(self, frame: np.ndarray) -> tuple[sv.Detections, sv.Detections]:
        """The people of a frame and its ball candidates, best first."""
        detections = self.detector.predict(frame)
        if DetectionKey.CLASS_NAME not in detections.data:
            if len(detections):
                raise ValueError(
                    f"{type(self.detector).__name__} must fill data['class_name']"
                )
            detections.data[DetectionKey.CLASS_NAME] = np.zeros(0, dtype=str)
        is_ball = detections.data[DetectionKey.CLASS_NAME] == self.ball_class
        candidates = detections[is_ball]
        if self.ball_max_side is not None:
            sides = candidates.xyxy[:, 2:] - candidates.xyxy[:, :2]
            scale = _REFERENCE_HEIGHT / frame.shape[0]
            candidates = candidates[sides.max(axis=1) * scale <= self.ball_max_side]
        candidates = candidates[np.argsort(-candidates.confidence, kind="stable")]
        people = detections[~is_ball]
        if self.include_classes is not None:
            people = people[
                np.isin(people.data[DetectionKey.CLASS_NAME], self.include_classes)
            ]
        return people, candidates

    def _track(
        self, people: sv.Detections, frame: np.ndarray
    ) -> tuple[sv.Detections, ObjectMasks | None]:
        """The tracked people, and their masks when they are kept."""
        if self.tracker is not None:
            people = self.tracker.update(people, frame)
        # Full-frame masks (SAM2) cost ~2 MB per object per 1080p frame: keep crops only.
        masks = None
        if self.keep_masks and people.mask is not None:
            masks = ObjectMasks.from_dense(people.mask)
        people.mask = None
        return people, masks

    def _fit(
        self, points: LinePoints, size: tuple[int, int]
    ) -> tuple[np.ndarray | None, HomographyFit | None]:
        matrix = self.homography.update(points, size)
        return matrix, self.homography.fit

    def _sample_crops(
        self,
        frame: np.ndarray,
        people: sv.Detections,
        keys: np.ndarray,
        position: int,
        samples: "_TeamSamples",
    ) -> None:
        """Embed crops of team-class people on sampled frames and on each track's first frame."""
        on_stride = position % self.team_sample_stride == 0
        candidates = [
            i
            for i, (key, name) in enumerate(
                zip(keys, people.data[DetectionKey.CLASS_NAME], strict=True)
            )
            if name in self.team_classes and (on_stride or key not in samples.seen)
        ]
        crops = extract_crops(
            frame,
            people.xyxy[candidates],
            scale=self.crop_scale,
            center_ratio=self.crop_center_ratio,
        )
        # Ask the sample only for valid crops: accepting reserves a slot and marks
        # the track as seen, which a crop that is never embedded must not do.
        valid = [
            (i, crop)
            for i, crop in zip(candidates, crops, strict=True)
            if crop is not None and samples.accepts(int(keys[i]))
        ]
        if not valid:
            return
        embeddings = self.team_classifier.embed([crop for _, crop in valid])
        for (i, _), embedding in zip(valid, embeddings, strict=True):
            samples.add(int(keys[i]), embedding)

    # ------------------------------------------------- end of the pass (ADR 0002)
    def _assign_teams(
        self, frames: list[FrameResult], keys: list[np.ndarray], samples: "_TeamSamples"
    ) -> None:
        """Majority vote per track; goalkeepers join the nearest team; write ``team_id``."""
        classifier = self.team_classifier
        track_class = _majority_classes(frames, keys)
        embeddings = samples.embeddings()
        sample_classes = np.array([track_class[k] for k in samples.keys], dtype=str)
        is_player = np.isin(sample_classes, self.team_classes) & (
            sample_classes != Role.GOALKEEPER
        )
        if classifier.is_fitted and not self.refit_teams:
            logger.info("Keeping the team classifier's earlier fit (refit_teams=False)")
        else:
            if is_player.sum() < classifier.n_teams:
                logger.warning(
                    "Only %d player crops; not enough to fit the team classifier, "
                    "all team ids stay NO_TEAM",
                    is_player.sum(),
                )
                return
            classifier.fit_embeddings(embeddings[is_player])
        labels = classifier.predict_embeddings(embeddings)
        votes: dict[int, Counter[int]] = defaultdict(Counter)
        for key, label in zip(samples.keys, labels, strict=True):
            votes[key][int(label)] += 1
        teams = {
            key: votes[key].most_common(1)[0][0]
            for key, cls in track_class.items()
            if cls in self.team_classes and cls != Role.GOALKEEPER and key in votes
        }
        if Role.GOALKEEPER in self.team_classes:
            goalkeepers = [
                k for k, cls in track_class.items() if cls == Role.GOALKEEPER
            ]
            teams |= _goalkeeper_teams(goalkeepers, frames, keys, teams, votes)
        for frame, frame_keys in zip(frames, keys, strict=True):
            frame.detections.data[DetectionKey.TEAM_ID] = np.array(
                [teams.get(int(k), NO_TEAM) for k in frame_keys], dtype=int
            )
        assigned = sum(team != NO_TEAM for team in teams.values())
        logger.info("Assigned teams to %d of %d tracks", assigned, len(track_class))

    def __repr__(self) -> str:
        return (
            f"Pipeline(detector={self.detector!r}, line_model={self.line_model!r}, "
            f"fixed_homography={'given' if self.fixed_homography is not None else None}, "
            f"tracker={type(self.tracker).__name__ if self.tracker else None}, "
            f"team_classifier={self.team_classifier!r})"
        )


class _Stages:
    """One worker thread per stage of the pass.

    A stage gets the frames in the order they were submitted, one at a time,
    while the other stages work on other frames. Leaving the ``with`` block
    (an exception, Ctrl-C) drops the waiting work and returns once the threads
    have ended. Every step of that can be repeated, as Ctrl-C may interrupt it.
    """

    def __init__(self) -> None:
        self._pools: dict[str, ThreadPoolExecutor] = {}
        self._threads: list[threading.Thread] = []
        self._stopped = False

    def submit[T](self, stage: str, work: Callable[..., T], *args: Any) -> Future[T]:
        if stage not in self._pools:
            self._pools[stage] = ThreadPoolExecutor(
                1, f"pipeline-{stage}", initializer=self._sign_in
            )

        def call() -> T:
            if self._stopped:
                raise CancelledError  # to a stage that waits for this result
            return work(*args)

        return self._pools[stage].submit(call)

    def _sign_in(self) -> None:
        # A pool notes a thread only after starting it, and Ctrl-C can come in
        # between; so each thread does it itself, before its first call.
        self._threads.append(threading.current_thread())

    def __enter__(self) -> Self:
        return self

    def __exit__(self, error: type[BaseException] | None, *_: object) -> None:
        try:
            self._end()
        except KeyboardInterrupt:
            # A first Ctrl-C can land here too, and waits; a second one gives up.
            if error is not KeyboardInterrupt:
                self._end()
            raise

    def _end(self) -> None:
        self._stopped = True
        # Wake every thread before waiting for one: a second Ctrl-C ends the wait.
        for pool in self._pools.values():
            pool.shutdown(wait=False)
        for pool in self._pools.values():
            pool.shutdown()
        for thread in self._threads:
            thread.join()


@dataclass
class _TeamSamples:
    """Crop embeddings collected during the pass, at most ``per_key`` per track.

    Reservoir sampling keeps a uniform sample of each track's crops, so memory
    stays bounded on full matches; :meth:`accepts` is asked before embedding so
    rejected crops are never embedded.
    """

    per_key: int
    by_key: dict[int, list[np.ndarray]] = field(default_factory=dict)
    offered: Counter[int] = field(default_factory=Counter)
    seen: set[int] = field(default_factory=set)
    stored: int = 0  # embeddings held, over all keys
    next_untracked: int = -1  # untracked detections get unique negative keys
    _pending: dict[int, int] = field(default_factory=dict)  # key -> slot to fill
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def accepts(self, key: int) -> bool:
        """Whether the next crop of ``key`` enters the sample (reserves its slot)."""
        self.seen.add(key)
        self.offered[key] += 1
        stored = len(self.by_key.get(key, ()))
        if stored < self.per_key:
            self._pending[key] = stored
            return True
        slot = int(self._rng.integers(self.offered[key]))
        if slot < self.per_key:
            self._pending[key] = slot
            return True
        return False

    def add(self, key: int, embedding: np.ndarray) -> None:
        rows = self.by_key.setdefault(key, [])
        slot = self._pending.pop(key, len(rows))
        value = np.asarray(embedding, dtype=np.float16)
        if slot < len(rows):
            rows[slot] = value
        else:
            rows.append(value)
            self.stored += 1

    @property
    def keys(self) -> list[int]:
        return [key for key, rows in self.by_key.items() for _ in rows]

    def means(self) -> dict[int, np.ndarray]:
        """Mean embedding of each key's sample (float16, as the sample)."""
        return {
            key: np.mean(rows, axis=0, dtype=np.float32).astype(np.float16)
            for key, rows in self.by_key.items()
        }

    def counts(self) -> dict[int, int]:
        """How many embeddings each key's sample holds."""
        return {key: len(rows) for key, rows in self.by_key.items()}

    def embeddings(self) -> np.ndarray:
        rows = [row for rows in self.by_key.values() for row in rows]
        return (
            np.stack(rows).astype(np.float32) if rows else np.zeros((0, 0), np.float32)
        )


def _object_keys(detections: sv.Detections, samples: _TeamSamples) -> np.ndarray:
    """Track ids, or fresh negative ids when there is no tracker."""
    if detections.tracker_id is not None:
        return np.asarray(detections.tracker_id, dtype=int)
    first = samples.next_untracked
    samples.next_untracked -= len(detections)
    return np.arange(first, first - len(detections), -1, dtype=int)


def _majority_classes(
    frames: list[FrameResult], keys: list[np.ndarray]
) -> dict[int, str]:
    """Most frequent detector class of every track (detections may flicker between classes)."""
    counts: dict[int, Counter[str]] = defaultdict(Counter)
    for frame, frame_keys in zip(frames, keys, strict=True):
        for key, name in zip(
            frame_keys, frame.detections.data[DetectionKey.CLASS_NAME], strict=True
        ):
            counts[int(key)][str(name)] += 1
    return {key: count.most_common(1)[0][0] for key, count in counts.items()}


def _goalkeeper_teams(
    goalkeepers: list[int],
    frames: list[FrameResult],
    keys: list[np.ndarray],
    teams: dict[int, int],
    votes: dict[int, Counter[int]],
) -> dict[int, int]:
    """Team of each goalkeeper track: the team whose players are nearest on the pitch.

    Compares the goalkeeper's mean pitch position with each team's mean player
    position over the frames the goalkeeper is visible in (one pass over the
    frames). Without pitch positions the goalkeeper keeps its own crop vote
    (or ``NO_TEAM``).
    """
    wanted = set(goalkeepers)
    own: dict[int, list[np.ndarray]] = defaultdict(list)
    team_sums: dict[int, dict[int, np.ndarray]] = defaultdict(
        dict
    )  # gk -> team -> (x, y, n)
    for frame, frame_keys in zip(frames, keys, strict=True):
        present = [(i, int(k)) for i, k in enumerate(frame_keys) if int(k) in wanted]
        if not present:
            continue
        xy = frame.pitch_xy
        frame_sums: dict[int, np.ndarray] = {}
        for key, point in zip(frame_keys, xy, strict=True):
            team = teams.get(int(key))
            if team is not None and np.isfinite(point).all():
                frame_sums[team] = frame_sums.get(team, np.zeros(3)) + (*point, 1.0)
        for i, goalkeeper in present:
            own[goalkeeper].append(xy[i])
            sums = team_sums[goalkeeper]
            for team, total in frame_sums.items():
                sums[team] = sums.get(team, np.zeros(3)) + total

    result: dict[int, int] = {}
    for goalkeeper in goalkeepers:
        position = _nanmean(own[goalkeeper])
        means = {t: total[:2] / total[2] for t, total in team_sums[goalkeeper].items()}
        if position is not None and means:
            result[goalkeeper] = min(
                means, key=lambda t: np.linalg.norm(means[t] - position)
            )
        elif goalkeeper in votes:
            result[goalkeeper] = votes[goalkeeper].most_common(1)[0][0]
    return result


def _nanmean(points: list[np.ndarray]) -> np.ndarray | None:
    """Mean of the finite points, ``None`` when there are none."""
    if not points:
        return None
    array = np.asarray(points, dtype=float).reshape(-1, 2)
    array = array[np.isfinite(array).all(axis=1)]
    return array.mean(axis=0) if len(array) else None
