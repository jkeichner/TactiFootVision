"""Pipeline.run's stages on their own threads: same result as one frame at a time, errors, Ctrl-C, memory."""

import signal
import sys
import threading
import time
import weakref

import cv2
import numpy as np
import pytest
import supervision as sv

import tactifoot_vision as tv
from line_points import line_points
from tactifoot_vision.data.annotations import Task
from tactifoot_vision.enums import PitchMarking
from tactifoot_vision.models.base import Model
from tactifoot_vision.pipeline import Pipeline
from tactifoot_vision.pipeline import pipeline as module
from tactifoot_vision.pitch import HomographyEstimator
from tactifoot_vision.teams import Embedder, TeamClassifier
from tactifoot_vision.tracking import ByteTrackTracker

WIDTH, HEIGHT, FRAMES = 320, 240, 16
FRAME_TO_PITCH = np.linalg.inv(
    np.array([[2.9, 0.1, 5.0], [0.0, 3.1, 12.0], [0.0, 0.0005, 1.0]])
)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """A clip whose frame ``t`` is grey level ``10 * t``, so a model knows which frame it got."""
    path = tmp_path_factory.mktemp("overlap") / "clip.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (WIDTH, HEIGHT)
    )
    for t in range(FRAMES):
        writer.write(np.full((HEIGHT, WIDTH, 3), 10 * t, np.uint8))
    writer.release()
    return path


def _number(image: np.ndarray) -> int:
    return round(float(image.mean()) / 10)


class Stage:
    """What every fake stage does with a call: write it down, take an uneven time, act on a chosen frame."""

    def __init__(self, name: str, log: list, act=None, slow: float = 0.004) -> None:
        self.name, self.log, self.act, self.slow = name, log, act, slow

    def __call__(self, t: int) -> None:
        self.log.append((self.name, t))
        time.sleep(self.slow * ((7 * t + len(self.name)) % 3))
        if self.act is not None:
            self.act(self.name, t)


class _Fake(Model):
    def _load(self, weights):
        pass

    def _train(self, dataset, config, run_dir):
        raise NotImplementedError


class Detector(_Fake):
    name, task = "fake_detector", Task.DETECT
    class_names = ["ball", "player"]

    def __init__(self, stage: Stage) -> None:
        super().__init__(device="cpu")
        self.stage = stage

    def predict(self, image: np.ndarray) -> sv.Detections:
        t = _number(image)
        self.stage(t)
        corners = [(40 + t, 60), (60 + t, 150), (180 - t, 50), (210 - t, 140)]
        boxes = [(x, y, x + 8, y + 18) for x, y in corners] + [(150, 120, 156, 126)]
        return sv.Detections(
            xyxy=np.array(boxes, np.float32),
            confidence=np.full(5, 0.9, np.float32),
            class_id=np.array([1, 1, 1, 1, 0]),
            data={"class_name": np.array(["player"] * 4 + ["ball"])},
        )


class Lines(_Fake):
    name, task = "fake_lines", Task.LINES
    class_names = [m.value for m in PitchMarking]

    def __init__(self, stage: Stage) -> None:
        super().__init__(device="cpu")
        self.stage = stage

    def predict(self, image: np.ndarray):
        t = _number(image)
        self.stage(t)
        points = line_points(FRAME_TO_PITCH, (WIDTH, HEIGHT))
        # Another view each frame: the causal filter then depends on the order.
        points.xy[:] += np.float32([0.7 * t, 0.2 * (t % 4)])
        return points


class Tracks(ByteTrackTracker):
    def __init__(self, stage: Stage) -> None:
        super().__init__()
        self.stage = stage

    def update(self, detections, frame):
        self.stage(_number(frame))
        return super().update(detections, frame)


class Fit(HomographyEstimator):
    def __init__(self, stage: Stage) -> None:
        super().__init__()
        self.stage = stage

    def update(self, points, frame_size):
        # Lines moved frame t's points by 0.7 t
        first = line_points(FRAME_TO_PITCH, (WIDTH, HEIGHT)).xy[0, 0]
        self.stage(round(float(points.xy[0, 0] - first) / 0.7))
        return super().update(points, frame_size)


class Embed(Embedder):
    name = "fake_embedder"

    def __init__(self, stage: Stage) -> None:
        self.stage = stage

    def embed(self, crops):
        self.stage(_number(crops[0]))
        return np.stack([[*c.shape[:2], c.mean()] for c in crops]).astype(np.float32)


STAGES = ("detector", "lines", "tracker", "fit", "embedder")


def _pipeline(log: list, act=None, slow: float = 0.004) -> Pipeline:
    detector, lines, tracker, fit, embedder = (
        Stage(name, log, act, slow) for name in STAGES
    )
    return Pipeline(
        Detector(detector),
        line_model=Lines(lines),
        tracker=Tracks(tracker),
        homography=Fit(fit),
        team_classifier=TeamClassifier(Embed(embedder), reducer=None),
        team_sample_stride=2,
    )


def _pipeline_threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("pipeline-")]


def _assert_same(a: tv.pipeline.PipelineResult, b: tv.pipeline.PipelineResult) -> None:
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert (x.index, x.timestamp) == (y.index, y.timestamp)
        for name in ("detections", "ball", "ball_candidates"):
            p, q = getattr(x, name), getattr(y, name)
            np.testing.assert_array_equal(p.xyxy, q.xyxy)
            np.testing.assert_array_equal(p.confidence, q.confidence)
            assert p.data.keys() == q.data.keys()
            for key in p.data:
                np.testing.assert_array_equal(p.data[key], q.data[key])
        np.testing.assert_array_equal(x.detections.tracker_id, y.detections.tracker_id)
        np.testing.assert_array_equal(x.homography, y.homography)
        np.testing.assert_array_equal(x.homography_fit.matrix, y.homography_fit.matrix)
        assert x.homography_fit == y.homography_fit
        np.testing.assert_array_equal(x.line_points.xy, y.line_points.xy)
    assert a.track_embeddings.keys() == b.track_embeddings.keys()
    for key, value in a.track_embeddings.items():
        np.testing.assert_array_equal(value, b.track_embeddings[key])
    assert a.track_embedding_samples == b.track_embedding_samples


def test_the_overlap_changes_no_result_and_every_stage_sees_the_frames_in_order(
    video, monkeypatch
):
    log: list = []
    overlapped = _pipeline(log).run(video, progress=False)
    for name in STAGES[:4]:
        assert [t for stage, t in log if stage == name] == list(range(FRAMES))
    embedded = [t for stage, t in log if stage == "embedder"]
    assert embedded == sorted(embedded)

    monkeypatch.setattr(module, "FRAMES_IN_FLIGHT", 1)  # finish each frame first
    log.clear()
    serial = _pipeline(log).run(video, progress=False)
    frames = [t for _, t in log]
    assert frames == sorted(frames)
    _assert_same(overlapped, serial)


def test_the_detector_works_on_the_next_frame_while_the_fit_works_on_this_one(video):
    next_frame_started = threading.Event()

    def act(stage, t):
        if stage == "detector" and t == 1:
            next_frame_started.set()
        if stage == "fit" and t == 0:  # serial code never starts frame 1 before this
            assert next_frame_started.wait(5), "the detector waited for the fit"

    _pipeline([], act).run(video, end=3, progress=False)


class StageError(Exception):
    pass


@pytest.mark.parametrize("stage", STAGES)
def test_an_error_in_a_stage_reaches_the_caller_and_leaves_no_thread(video, stage):
    def act(name, t):
        if (name, t) == (stage, 4):
            raise StageError(f"{stage} at {t}")

    log: list = []
    with pytest.raises(StageError, match=f"{stage} at 4"):
        _pipeline(log, act).run(video, progress=False)
    assert _pipeline_threads() == []
    assert max(t for _, t in log) < 4 + module.FRAMES_IN_FLIGHT  # it stopped


def test_an_unreadable_video_reaches_the_caller_and_leaves_no_thread(
    video, monkeypatch
):
    reader = tv.data.VideoReader(video)
    first = reader.read(0)

    def frames(**_):
        yield 0, first
        raise StageError("decoder")

    monkeypatch.setattr(reader, "frames", frames)
    with pytest.raises(StageError, match="decoder"):
        _pipeline([]).run(reader, progress=False)
    assert _pipeline_threads() == []


def test_ctrl_c_stops_the_run_and_leaves_no_thread(video):
    def act(stage, t):
        if (stage, t) == ("fit", 3):
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)

    log: list = []
    with pytest.raises(KeyboardInterrupt):
        _pipeline(log, act, slow=0.02).run(video, progress=False)
    assert _pipeline_threads() == []
    assert max(t for _, t in log) < FRAMES - 1


def test_ctrl_c_while_a_thread_starts_waits_for_it_too():
    def interrupt() -> None:  # the main thread is still inside Thread.start
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        time.sleep(0.1)

    with pytest.raises(KeyboardInterrupt), module._Stages() as stages:
        stages.submit("slow", interrupt)
        time.sleep(1)
    assert _pipeline_threads() == []


def test_ctrl_c_while_the_stages_end_waits_for_them_too():
    body_done = threading.Event()

    def interrupt() -> None:
        assert body_done.wait(5)
        time.sleep(0.1)  # by now the main thread waits for this call
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        time.sleep(0.1)

    with pytest.raises(KeyboardInterrupt), module._Stages() as stages:
        stages.submit("slow", interrupt)
        body_done.set()
    assert _pipeline_threads() == []


def test_a_call_that_has_not_begun_when_the_run_stops_never_runs(monkeypatch):
    ran, main = [], threading.main_thread()

    def slow_start(self) -> None:  # Ctrl-C comes before the new thread's first step
        signal.pthread_kill(main.ident, signal.SIGINT)
        time.sleep(0.1)

    monkeypatch.setattr(module._Stages, "_sign_in", slow_start)
    with pytest.raises(KeyboardInterrupt), module._Stages() as stages:
        stages.submit("slow", ran.append, "call")
        time.sleep(1)
    while _pipeline_threads():
        time.sleep(0.01)
    assert ran == []


def _exit_interrupted_at(step: int) -> bool:
    """End two busy stages with Ctrl-C at the ``step``-th point of the exit; False if it has fewer.

    The points are those where Python handles a signal: where a function starts
    and where a call has returned.
    """
    begun = threading.Barrier(3)
    ran, hung = [], []

    def detect() -> None:  # busy until the exit has begun
        begun.wait(5)
        give_up = time.monotonic() + 5
        while not stages._stopped and time.monotonic() < give_up:
            time.sleep(0.001)

    def track() -> None:
        begun.wait(5)
        try:
            waiting.result(timeout=2)
        except TimeoutError:
            hung.append(step)

    points = 0

    def interrupt(frame, event, _):
        nonlocal points
        in_end = frame.f_code is module._Stages._end.__code__
        if in_end and event == "return":
            sys.setprofile(None)
        elif points or in_end:
            points += event in ("call", "c_return")
            if points == step:
                raise KeyboardInterrupt

    try:
        with module._Stages() as stages:
            stages.submit("detect", detect)
            waiting = stages.submit("detect", ran.append, "waiting call")
            stages.submit("track", track)
            begun.wait(5)
            sys.setprofile(interrupt)
            raise StageError("the video")
    except (StageError, KeyboardInterrupt) as error:
        interrupted = isinstance(error, KeyboardInterrupt)
    finally:
        sys.setprofile(None)
    assert not hung and not ran and _pipeline_threads() == [], f"at point {step}"
    return interrupted


def test_ctrl_c_at_any_point_of_the_exit_neither_hangs_nor_leaves_a_thread():
    steps = 1
    while _exit_interrupted_at(steps):
        steps += 1
    assert steps > 10  # it went through the pools' own code too


@pytest.mark.parametrize(
    ("end", "per_track", "fitted_before", "warmed_up"),
    [
        (12, 20, False, 1),
        (4, 20, False, 0),  # 8 crops
        (12, 2, False, 0),  # 24 crops, of which 8 are kept
        (12, 20, True, 0),  # keeps its earlier fit
    ],
)
def test_umap_is_compiled_during_the_pass_when_the_fit_will_use_it(
    video, monkeypatch, end, per_track, fitted_before, warmed_up
):
    # 4 players in every second frame: 24 crops after 12 frames
    monkeypatch.setattr(module, "MIN_UMAP_SAMPLES", 10)
    started = threading.Event()
    threads = []

    def spy(self):
        threads.append(threading.current_thread().name)
        started.set()

    def act(stage, t):
        if warmed_up and (stage, t) == ("fit", 11):
            assert started.wait(5), "the warm-up waited for the end of the pass"

    monkeypatch.setattr(TeamClassifier, "warm_up", spy)
    pipeline = _pipeline([], act)
    pipeline.team_samples_per_track = per_track
    if fitted_before:
        pipeline.refit_teams = False
        pipeline.team_classifier.fit_embeddings(np.eye(4, 3))
    pipeline.run(video, end=end, progress=False)
    assert threads == ["pipeline-teams_0"] * warmed_up


def test_an_error_while_umap_compiles_stops_the_run(video, monkeypatch):
    monkeypatch.setattr(module, "MIN_UMAP_SAMPLES", 4)

    def fail(self):
        raise StageError("warm-up")

    monkeypatch.setattr(TeamClassifier, "warm_up", fail)
    log: list = []
    with pytest.raises(StageError, match="warm-up"):
        _pipeline(log, slow=0.02).run(video, progress=False)
    assert _pipeline_threads() == []
    assert max(t for _, t in log) < FRAMES - 1


def test_an_error_in_a_warm_up_that_outlasts_the_pass_reaches_the_caller(
    video, monkeypatch
):
    monkeypatch.setattr(module, "MIN_UMAP_SAMPLES", 4)
    last_frame_done = threading.Event()

    def fail(self):
        assert last_frame_done.wait(5)
        time.sleep(0.1)
        raise StageError("warm-up")

    def act(stage, t):
        if (stage, t) == ("fit", FRAMES - 1):
            last_frame_done.set()

    monkeypatch.setattr(TeamClassifier, "warm_up", fail)
    with pytest.raises(StageError, match="warm-up"):
        _pipeline([], act).run(video, progress=False)
    assert _pipeline_threads() == []


def test_a_slow_stage_does_not_pile_up_frames(video, monkeypatch):
    reader = tv.data.VideoReader(video)
    alive: weakref.WeakSet = weakref.WeakSet()
    most = 0

    class Frame(np.ndarray):  # hashable, so a WeakSet can hold it
        __hash__ = object.__hash__

    read = reader.frames

    def frames(**range_):
        nonlocal most
        for index, frame in read(**range_):
            frame = frame.view(Frame)
            alive.add(frame)
            most = max(most, len(alive))
            yield index, frame

    monkeypatch.setattr(reader, "frames", frames)

    def act(stage, t):
        if stage == "fit":
            time.sleep(0.02)

    result = _pipeline([], act).run(reader, progress=False)
    assert len(result) == FRAMES
    # one more: the loop variable still names the newest frame of the full queue
    assert 1 < most <= module.FRAMES_IN_FLIGHT + 1
