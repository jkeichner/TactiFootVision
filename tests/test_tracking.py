import os
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import supervision as sv

from tactifoot_vision.tracking import (
    ByteTrackTracker,
    SAM2Tracker,
    available_trackers,
    create_tracker,
)
from tactifoot_vision.tracking import sam2 as sam2_module

ROOT = Path(__file__).resolve().parents[1]
# The model tests take another SAM2 checkout from TACTIFOOT_SAM2_REPO.
SAM2_REPO = Path(
    os.environ.get(
        "TACTIFOOT_SAM2_REPO", ROOT / "external" / "segment-anything-2-real-time"
    )
)
FRAME = np.zeros((240, 320, 3), dtype=np.uint8)


def _detections(boxes, names, confidence=0.9) -> sv.Detections:
    names = np.array(names, dtype=str)
    return sv.Detections(
        xyxy=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        confidence=np.full(len(names), confidence, dtype=np.float32),
        class_id=np.array([{"player": 2, "referee": 3}[n] for n in names], dtype=int),
        data={"class_name": names},
    )


# ------------------------------------------------------------------ bytetrack
def test_registry_has_both_backends():
    assert {"bytetrack", "sam2"} <= set(available_trackers())
    assert isinstance(create_tracker("bytetrack"), ByteTrackTracker)


def test_bytetrack_keeps_ids_and_class_names():
    tracker = ByteTrackTracker()
    tracker.reset(fps=25)
    ids = []
    for step in range(6):
        boxes = [[10 + step, 10, 30 + step, 50], [200 - step, 100, 220 - step, 140]]
        detections = _detections(boxes, ["player", "referee"])
        tracked = tracker.update(detections, FRAME)
        assert detections.tracker_id is None  # the input is not modified
        assert len(tracked) == 2
        by_name = dict(zip(tracked.data["class_name"], tracked.tracker_id, strict=True))
        ids.append((by_name["player"], by_name["referee"]))
        # class names stay aligned with their boxes
        player = tracked.data["class_name"] == "player"
        assert tracked.xyxy[player][0][0] == pytest.approx(10 + step)
    assert len(set(ids)) == 1
    assert ids[0][0] != ids[0][1]


def test_bytetrack_empty_output_keeps_data_keys():
    tracker = ByteTrackTracker()
    tracked = tracker.update(_detections(np.zeros((0, 4)), []), FRAME)
    assert len(tracked) == 0
    assert "class_name" in tracked.data
    assert tracked.tracker_id is not None and len(tracked.tracker_id) == 0
    # low-confidence detections do not start tracks but keep their data keys
    tracked = tracker.update(_detections([[0, 0, 10, 10]], ["player"], 0.05), FRAME)
    assert len(tracked) == 0 and "class_name" in tracked.data


@pytest.mark.parametrize(
    ("frame_rate", "fps", "buffer", "longest_gap"),
    [
        (None, 25, 30, 26),
        (None, 60, 30, 61),
        (30, 60, 30, 31),
        (None, 25, 1, 2),
        (0.4, None, 90, 4),
    ],
)
def test_bytetrack_keeps_a_lost_track_for_the_buffer(
    frame_rate, fps, buffer, longest_gap
):  # as sv.ByteTrack 0.25.1
    seen, nothing = _detections([[0, 0, 40, 90]], ["player"]), _detections([], [])

    def id_after(gap: int) -> int:
        tracker = ByteTrackTracker(lost_track_buffer=buffer, frame_rate=frame_rate)
        tracker.reset(fps=fps)
        for detections in [seen, seen, *[nothing] * gap, seen, seen]:
            tracked = tracker.update(detections, FRAME)
        return int(tracked.tracker_id[0])

    assert (id_after(longest_gap), id_after(longest_gap + 1)) == (1, 2)


def _scene(frame: int) -> dict[str, tuple[list[float], float]]:
    """Name -> (box, confidence) of the people a detector sees in one frame of a 25 fps clip."""

    def box(x: float, y: float) -> list[float]:
        return [x, y, x + 24, y + 60]

    people = {
        "steady": (box(100 + 3 * frame, 100), 0.9),
        "crossing": (box(340 - 4 * frame, 125), 0.85),  # passes over "steady"
        "faint": (box(600, 100 + 2 * frame), 0.18 if 20 <= frame < 26 else 0.8),
        "late": (box(900 - 2 * frame, 300), 0.7),
        "occluded": (box(300 + 2 * frame, 400), 0.9),
        "gone": (box(800, 500), 0.9),
        "blip": (box(1100, 50), 0.6),
    }
    hidden = {
        "late": frame < 12,
        "occluded": 30 <= frame < 46,  # shorter than the buffer of 25 frames
        "gone": 10 <= frame < 50,  # longer than it
        # A false positive seen once, after the last new track: sv.ByteTrack
        # spent an id on it, so later ids would differ by one.
        "blip": frame != 55,
    }
    return {name: seen for name, seen in people.items() if not hidden.get(name)}


# Name -> [first frame, last frame, id] of each run of frames with one id, as
# sv.ByteTrack of supervision 0.25.1 (the backend until 2026-12) gave them.
_IDS = {
    1: {
        "steady": [[0, 64, 1]],
        "crossing": [[0, 64, 2]],
        "faint": [[0, 64, 3]],
        "occluded": [[0, 29, 4], [46, 64, 4]],
        "gone": [[0, 9, 5], [51, 64, 7]],
        "late": [[13, 64, 6]],
    },
    3: {
        "steady": [[3, 64, 1]],
        "crossing": [[3, 64, 2]],
        "faint": [[3, 64, 3]],
        "occluded": [[3, 29, 4], [46, 64, 4]],
        "gone": [[3, 9, 5], [53, 64, 7]],
        "late": [[15, 64, 6]],
    },
}


@pytest.mark.parametrize("minimum_consecutive_frames", [1, 3])
def test_bytetrack_gives_the_ids_of_supervisions_bytetrack(minimum_consecutive_frames):
    tracker = ByteTrackTracker(minimum_consecutive_frames=minimum_consecutive_frames)
    tracker.reset(fps=25)
    runs: dict[str, list[list[int]]] = {}
    for frame in range(65):
        scene = _scene(frame)
        tracked = tracker.update(
            sv.Detections(
                xyxy=np.array([box for box, _ in scene.values()], dtype=np.float32),
                confidence=np.array([c for _, c in scene.values()], dtype=np.float32),
                class_id=np.zeros(len(scene), dtype=int),
                data={"class_name": np.array(list(scene))},
            ),
            FRAME,
        )
        names = [str(name) for name in tracked.data["class_name"]]
        assert names == [name for name in scene if name in names]  # the input's order
        for name, track_id in zip(names, tracked.tracker_id, strict=True):
            of_name = runs.setdefault(name, [])
            if of_name and of_name[-1][1:] == [frame - 1, track_id]:
                of_name[-1][1] = frame
            else:
                of_name.append([frame, frame, int(track_id)])
    assert runs == _IDS[minimum_consecutive_frames]


# ----------------------------------------------------------------------- SAM2
class _FakePredictor:
    """Stands in for SAM2's camera predictor: masks are the prompted boxes."""

    def __init__(self) -> None:
        self.prompts: dict[int, np.ndarray] = {}
        self.hidden: set[int] = set()
        self.loads = 0
        self.frame_idx = 0

    def load_first_frame(self, frame):
        self.prompts = {}
        self.shape = frame.shape[:2]
        self.loads += 1

    def add_new_prompt(self, frame_idx, obj_id, bbox):
        assert frame_idx == 0 and bbox.shape == (1, 4)
        self.prompts[obj_id] = bbox[0].astype(int)

    def track(self, frame):
        import torch

        self.frame_idx += 1
        ids = list(self.prompts)
        logits = torch.full((len(ids), 1, *self.shape), -1.0)
        for i, obj_id in enumerate(ids):
            if obj_id not in self.hidden:
                x1, y1, x2, y2 = self.prompts[obj_id]
                logits[i, 0, y1:y2, x1:x2] = 1.0
        return ids, logits


@pytest.fixture
def fake_sam2(monkeypatch):
    predictor = _FakePredictor()
    monkeypatch.setattr(sam2_module, "_build_predictor", lambda *args: predictor)

    def make(**kwargs) -> tuple[SAM2Tracker, _FakePredictor]:
        return SAM2Tracker("sam.pt", "sam.yaml", device="cpu", **kwargs), predictor

    return make


def test_sam2_seeds_from_first_detections(fake_sam2):
    tracker, predictor = fake_sam2()
    detections = _detections(
        [[10, 10, 30, 50], [100, 20, 120, 60]], ["player", "referee"]
    )
    tracked = tracker.update(detections, FRAME)
    assert list(tracked.tracker_id) == [1, 2]
    assert list(tracked.data["class_name"]) == ["player", "referee"]
    assert list(tracked.class_id) == [2, 3]
    assert tracked.mask is not None and tracked.mask.shape == (2, 240, 320)
    np.testing.assert_allclose(tracked.xyxy[0], [10, 10, 29, 49])  # from the mask
    predictor.hidden.add(1)  # an object whose mask vanishes is left out
    tracked = tracker.update(detections, FRAME)
    assert list(tracked.tracker_id) == [2]


def test_sam2_promotes_new_objects_after_min_hits(fake_sam2):
    tracker, predictor = fake_sam2(candidate_min_hits=3, reseed_interval=0)
    known = [[10, 10, 30, 50]]
    tracker.update(_detections(known, ["player"]), FRAME)
    boxes = [*known, [200, 100, 220, 140]]
    counts = []
    for _ in range(4):
        tracked = tracker.update(_detections(boxes, ["player", "referee"]), FRAME)
        counts.append(len(tracked))
    assert counts == [1, 1, 2, 2]  # promoted on the third sighting
    assert predictor.loads == 2  # initial prompt + one re-seed
    by_id = dict(zip(tracked.tracker_id, tracked.data["class_name"], strict=True))
    assert by_id == {1: "player", 2: "referee"}


def test_sam2_reseed_respects_cooldown(fake_sam2):
    tracker, predictor = fake_sam2(candidate_min_hits=1, reseed_interval=5)
    tracker.update(_detections([[10, 10, 30, 50]], ["player"]), FRAME)
    boxes = [[10, 10, 30, 50], [200, 100, 220, 140]]
    tracker.update(_detections(boxes, ["player", "player"]), FRAME)  # frame 1: re-seed
    assert predictor.loads == 2
    boxes.append([100, 150, 120, 190])
    lengths = [
        len(tracker.update(_detections(boxes, ["player"] * 3), FRAME)) for _ in range(5)
    ]
    assert lengths == [2, 2, 2, 2, 3]  # frames 2-5 cool down, frame 6 re-seeds
    tracker.reset()
    assert len(tracker.update(_detections(boxes[:1], ["player"]), FRAME)) == 1


def test_sam2_does_not_give_a_reappearing_track_a_second_id(fake_sam2):
    tracker, predictor = fake_sam2(candidate_min_hits=3, reseed_interval=10)
    boxes = [[10, 10, 30, 50], [100, 20, 120, 60], [200, 100, 220, 140]]
    tracker.update(_detections(boxes[:2], ["player"] * 2), FRAME)
    for _ in range(3):  # frames 1-3: the third player is promoted (re-seed at 3)
        tracker.update(_detections(boxes, ["player"] * 3), FRAME)
    predictor.hidden.add(2)  # frames 4-7: track 2's mask vanishes, the detector
    for _ in range(4):  # still sees it, so it becomes a ready candidate
        tracker.update(_detections(boxes, ["player"] * 3), FRAME)
    predictor.hidden.discard(2)  # back before the cooldown ends at frame 13
    for _ in range(7):
        tracked = tracker.update(_detections(boxes, ["player"] * 3), FRAME)
    assert sorted(tracked.tracker_id) == [1, 2, 3]
    assert predictor.loads == 2


def test_sam2_reseed_skips_ready_candidates_that_are_tracked_again(fake_sam2):
    tracker, predictor = fake_sam2(candidate_min_hits=1, reseed_interval=0)
    box = [[10, 10, 30, 50]]
    tracker.update(_detections(box, ["player"]), FRAME)
    # A ready candidate on top of track 1 (e.g. left from a frame where its mask
    # was empty) must not become a second track.
    tracker._candidates.append(
        sam2_module._Candidate(np.float32(box[0]), 2, "player", last_seen=1, hits=5)
    )
    tracked = tracker.update(_detections(box, ["player"]), FRAME)
    assert list(tracked.tracker_id) == [1]
    assert predictor.loads == 1 and not tracker._candidates


@pytest.mark.filterwarnings("ignore:CUDA is not available or torch_xla")
@pytest.mark.parametrize(
    ("capability", "expected"), [((7, 5), "float16"), ((8, 9), "bfloat16")]
)
def test_sam2_precision_follows_the_gpu(monkeypatch, capability, expected):
    import torch

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: capability)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **_: True)
    monkeypatch.setattr(sam2_module, "_build_predictor", lambda *args: None)
    tracker = SAM2Tracker("sam.pt", "sam.yaml", device="cuda:0")
    assert tracker._autocast().fast_dtype is getattr(torch, expected)


def test_sam2_warns_of_failures_but_not_of_its_missing_extension(tmp_path, monkeypatch):
    pytest.importorskip("hydra")
    pytest.importorskip("iopath")
    (tmp_path / "sam2").mkdir()
    (tmp_path / "sam2" / "build_sam.py").touch()
    (tmp_path / "sam2" / "tiny.yaml").touch()
    build_sam = types.ModuleType("sam2.build_sam")
    build_sam.build_sam2_camera_predictor = lambda **_: None
    monkeypatch.setitem(sys.modules, "sam2", types.ModuleType("sam2"))
    monkeypatch.setitem(sys.modules, "sam2.build_sam", build_sam)
    monkeypatch.setattr(sys, "path", [*sys.path])
    skipping = "\n\nSkipping the post-processing step due to the error above."
    failure = "CUDA error: out of memory" + skipping
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sam2_module._build_predictor(
            tmp_path / "sam2" / "build_sam.py", "tiny.yaml", tmp_path, "cpu"
        )
        for message in (
            "cannot import name '_C' from 'sam2' (/x/sam2/__init__.py)" + skipping,
            "/x/sam2/_C.so: undefined symbol: _ZN3c10" + skipping,
            "libcudart.so.12: cannot open shared object file: No such file" + skipping,
            "Falling back to the Python connected-components implementation because",
            failure,
        ):
            warnings.warn(message, UserWarning, stacklevel=1)
    assert [str(w.message) for w in caught] == [failure]


def test_sam2_config_resolution(tmp_path):
    repo = tmp_path / "sam2-checkout"
    (repo / "sam2" / "configs" / "sam2.1").mkdir(parents=True)
    (repo / "sam2" / "build_sam.py").touch()
    config = repo / "sam2" / "configs" / "sam2.1" / "tiny.yaml"
    config.touch()
    assert sam2_module._resolve_config(config, None) == (
        repo,
        "configs/sam2.1/tiny.yaml",
    )
    assert sam2_module._resolve_config(Path("configs/sam2.1/tiny.yaml"), repo) == (
        repo,
        "configs/sam2.1/tiny.yaml",
    )
    outside = tmp_path / "other.yaml"
    outside.touch()
    with pytest.raises(ValueError, match="inside"):
        sam2_module._resolve_config(outside, repo)
    with pytest.raises(ValueError, match="repo_dir"):
        sam2_module._resolve_config(outside, None)
    with pytest.raises(FileNotFoundError):
        sam2_module._resolve_config(Path("configs/missing.yaml"), repo)


@pytest.mark.model
def test_sam2_real_checkpoint_tracks_boxes():
    pytest.importorskip("hydra", reason="SAM2 needs hydra-core")
    checkpoint = SAM2_REPO / "checkpoints" / "sam2.1_hiera_tiny.pt"
    if not checkpoint.is_file():
        pytest.skip("SAM2 checkout/checkpoint not available")
    from tactifoot_vision.data import VideoReader

    tracker = SAM2Tracker(
        checkpoint, SAM2_REPO / "sam2" / "configs" / "sam2.1" / "sam2.1_hiera_t.yaml"
    )
    reader = VideoReader(ROOT / "data" / "videos" / "broadcast_60s.mp4")
    frame = reader.read(0)
    # two players from frame 0 (1080p)
    boxes = [[356, 564, 382, 618], [925, 446, 949, 494]]
    with warnings.catch_warnings(record=True) as caught:
        tracked = tracker.update(_detections(boxes, ["player", "player"]), frame)
        assert set(tracked.tracker_id) <= {1, 2}
        for _, frame in reader.frames(start=1, end=6):
            tracked = tracker.update(_detections(boxes, ["player", "player"]), frame)
    # neither the missing extension nor a failed post-processing step
    repo = SAM2_REPO.resolve()
    assert not [w for w in caught if Path(w.filename).is_relative_to(repo)]
    assert len(tracked) >= 1
    assert tracked.mask is not None and tracked.mask.any(axis=(1, 2)).all()


def test_sam2_without_its_checkout_says_which_extra_to_install(tmp_path, monkeypatch):
    from tactifoot_vision.tracking import sam2 as sam2_module

    monkeypatch.setitem(sys.modules, "hydra", None)
    repo = tmp_path / "segment-anything-2-real-time"
    (repo / "sam2" / "configs").mkdir(parents=True)
    (repo / "sam2" / "build_sam.py").touch()
    (repo / "sam2" / "configs" / "tiny.yaml").write_text("")
    (tmp_path / "ckpt.pt").write_bytes(b"")
    with pytest.raises(
        ImportError, match=r"hydra is not installed.*tactifoot-vision\[sam2\]"
    ):
        sam2_module._build_predictor(
            tmp_path / "ckpt.pt", "configs/tiny.yaml", repo, "cpu"
        )
