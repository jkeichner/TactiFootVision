from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv

from tactifoot_vision.data import (
    Dataset,
    LabelledClip,
    LabelledFrame,
    Task,
    Truth,
    broadcast_homographies,
    load_dataset,
    load_labelled_clip,
    render_line_targets,
    synthetic_pitch_clip,
)
from tactifoot_vision.enums import PitchMarking, PitchView
from tactifoot_vision.pitch import frame_to_pitch
from tactifoot_vision.pitch.markings import INDEX, MARKINGS, marking_distance

CLASSES = ["player", "goalkeeper", "referee", "ball"]
SEQINFO = """[Sequence]
name={name}
imDir=img1
frameRate=25
seqLength={length}
imWidth=96
imHeight=54
imExt=.jpg
"""
GAMEINFO = """[Sequence]
trackletID_1= player team left;7
trackletID_2= goalkeepers team right;1
trackletID_3= referee;main
trackletID_4= ball;1
trackletID_5= other;1
"""
# Frame 2 has no box; track 5 is an "other" tracklet, left out of the clip.
GT = """1,1,10,12,8,16,1,-1,-1,-1
1,4,50,30,3,3,1,-1,-1,-1
1,5,0,0,4,4,1,-1,-1,-1
3,2,60,10,9,18,1,-1,-1,-1
3,3,30,20,7,15,1,-1,-1,-1
3,1,11,13,8,16,1,-1,-1,-1
"""


def _clip(root, name, length=3, gt=GT):
    """A SoccerNet Tracking sequence folder with its images, loaded as a labelled clip."""
    folder = root / name
    (folder / "gt").mkdir(parents=True)
    (folder / "img1").mkdir()
    (folder / "seqinfo.ini").write_text(SEQINFO.format(name=name, length=length))
    (folder / "gameinfo.ini").write_text(GAMEINFO)
    (folder / "gt" / "gt.txt").write_text(gt)
    for n in range(1, length + 1):
        cv2.imwrite(str(folder / "img1" / f"{n:06d}.jpg"), np.full((54, 96, 3), n))
    return load_labelled_clip(folder)


def _clip_of(sample, clips):
    return next(c for c in clips if sample.image_path.parent == c.video_path.parent)


def _files(root):
    return sorted(p for p in Path(root).rglob("*") if not p.is_dir())


def test_a_clip_becomes_detection_samples_of_its_frames_in_place(tmp_path):
    clip = _clip(tmp_path, "SNMOT-001")

    dataset = Dataset.from_clips(clip, train=1, valid=0)

    assert dataset.task is Task.DETECT
    assert dataset.class_names == CLASSES
    first, last = dataset["train"]
    images = tmp_path / "SNMOT-001" / "img1"
    assert (first.image_path, last.image_path) == (
        images / "000001.jpg",
        images / "000003.jpg",
    )
    assert (first.width, first.height) == (96, 54)
    np.testing.assert_allclose(
        first.annotations.boxes, [[10, 12, 18, 28], [50, 30, 53, 33]]
    )
    assert [CLASSES[i] for i in first.annotations.class_ids] == ["player", "ball"]
    assert [CLASSES[i] for i in last.annotations.class_ids] == [
        "goalkeeper",
        "referee",
        "player",
    ]


def test_a_frame_without_boxes_is_left_out(tmp_path):
    # A clip cannot tell an empty frame from an unlabelled one.
    clip = _clip(tmp_path, "SNMOT-001")

    dataset = Dataset.from_clips([clip], train=1, valid=0)

    assert [s.image_path.name for s in dataset] == ["000001.jpg", "000003.jpg"]


def test_every_frame_of_a_clip_lands_in_one_split(tmp_path):
    clips = [_clip(tmp_path, f"SNMOT-{i:03d}", length=4) for i in range(10)]
    for clip in clips[:5]:  # the first five also have a box in frames 2 and 4
        (clip.video_path.parent.parent / "gt" / "gt.txt").write_text(
            GT + "2,1,10,12,8,16,1,-1,-1,-1\n4,1,10,12,8,16,1,-1,-1,-1\n"
        )
    clips = [load_labelled_clip(c.video_path.parent.parent) for c in clips]

    for seed in range(5):
        dataset = Dataset.from_clips(clips, train=0.6, valid=0.3, test=0.1, seed=seed)

        split_of = {}
        for split in dataset.split_names:
            for sample in dataset[split]:
                split_of.setdefault(_clip_of(sample, clips).name, set()).add(split)
        assert all(len(splits) == 1 for splits in split_of.values())
        # Fractions count clips, not frames: 6, 3 and 1 of the 10 clips.
        clips_per_split = {
            split: {_clip_of(s, clips).name for s in dataset[split]}
            for split in dataset.split_names
        }
        assert {s: len(c) for s, c in clips_per_split.items()} == {
            "train": 6,
            "valid": 3,
            "test": 1,
        }
        frames = {s: len(dataset[s]) for s in dataset.split_names}
        assert sum(frames.values()) == 5 * 4 + 5 * 2


def test_the_split_of_the_clips_follows_the_seed(tmp_path):
    clips = [_clip(tmp_path, f"SNMOT-{i:03d}") for i in range(6)]

    def valid_clips(seed):
        dataset = Dataset.from_clips(clips, train=0.5, valid=0.5, seed=seed)
        return {_clip_of(s, clips).name for s in dataset["valid"]}

    assert valid_clips(0) == valid_clips(0)
    assert len({frozenset(valid_clips(seed)) for seed in range(10)}) > 1


def test_a_zero_fraction_leaves_its_split_empty(tmp_path):
    clips = [_clip(tmp_path, f"SNMOT-{i:03d}") for i in range(3)]

    dataset = Dataset.from_clips(clips, train=0.5, valid=0.5, test=0)

    assert dataset.split_names == ["train", "valid"]


@pytest.mark.parametrize(
    "fractions", [{"train": 0.5, "valid": 0.2}, {"train": 1.2, "valid": -0.2}]
)
def test_fractions_must_be_valid(tmp_path, fractions):
    with pytest.raises(ValueError, match="fractions"):
        Dataset.from_clips(_clip(tmp_path, "SNMOT-001"), **fractions)


@pytest.mark.parametrize("fmt", ["yolo", "coco"])
def test_the_export_round_trips(tmp_path, fmt):
    clips = [_clip(tmp_path / "clips", f"SNMOT-{i:03d}") for i in range(4)]
    dataset = Dataset.from_clips(clips, train=0.5, valid=0.25, test=0.25)

    exported = getattr(dataset, f"to_{fmt}")(tmp_path / "out")
    again = load_dataset(exported)

    assert again.class_names == CLASSES
    assert again.split_names == dataset.split_names
    for split in dataset.split_names:
        before = sorted(dataset[split], key=lambda s: s.image_path.resolve())
        after = sorted(again[split], key=lambda s: s.image_path.resolve())
        assert [s.image_path.resolve() for s in after] == [s.image_path for s in before]
        for a, b in zip(before, after, strict=True):
            assert (b.width, b.height) == (a.width, a.height)
            np.testing.assert_allclose(
                b.annotations.boxes, a.annotations.boxes, atol=1e-3
            )
            np.testing.assert_array_equal(
                b.annotations.class_ids, a.annotations.class_ids
            )


def test_building_the_dataset_copies_and_writes_no_frame(tmp_path):
    clips = [_clip(tmp_path, f"SNMOT-{i:03d}") for i in range(2)]
    before = [(p, p.stat().st_mtime_ns) for p in _files(tmp_path)]

    dataset = Dataset.from_clips(clips)

    assert [(p, p.stat().st_mtime_ns) for p in _files(tmp_path)] == before
    assert all(
        s.image_path.parent == tmp_path / s.image_path.parts[-3] / "img1"
        for s in dataset
    )


@pytest.mark.parametrize("fmt", ["yolo", "coco"])
@pytest.mark.parametrize("link", ["symlink", "hardlink", "copy"])
def test_only_the_copy_link_mode_copies_frames(tmp_path, fmt, link):
    clip = _clip(tmp_path / "clips", "SNMOT-001")
    dataset = Dataset.from_clips(clip, train=1, valid=0)

    root = Path(getattr(dataset, f"to_{fmt}")(tmp_path / "out", link=link)).parent
    images = [p for p in _files(tmp_path / "out") if p.suffix == ".jpg"]

    assert root.is_dir() and len(images) == 2
    sources = {s.image_path.stat().st_ino for s in dataset}
    for image in images:
        assert image.is_symlink() == (link == "symlink")
        assert (image.stat().st_ino in sources) == (link != "copy")


def test_the_classes_are_the_package_vocabulary_whatever_a_clip_holds(tmp_path):
    clip = _clip(tmp_path, "SNMOT-001")
    referee_only = _clip(tmp_path, "SNMOT-002", gt="1,3,30,20,7,15,1,-1,-1,-1\n")

    dataset = Dataset.from_clips([clip, referee_only], train=1, valid=0)

    assert dataset.class_names == CLASSES
    assert dataset.summary().loc["train"].to_dict() == {
        "images": 3,
        "objects": 6,
        "player": 2,
        "goalkeeper": 1,
        "referee": 2,
        "ball": 1,
    }


def _people(names):
    return sv.Detections(
        xyxy=np.tile([1.0, 2.0, 5.0, 9.0], (len(names), 1)),
        tracker_id=np.arange(len(names)),
        data={"class_name": np.array(names)},
    )


def test_a_clip_without_box_truth_is_refused(tmp_path):
    clip = LabelledClip(
        name="calibration-only",
        video_path=tmp_path / "img1" / "%06d.jpg",
        fps=25,
        width=96,
        height=54,
        frames=(LabelledFrame(0, sv.Detections.empty(), sv.Detections.empty()),),
        truth=frozenset({Truth.CALIBRATION}),
    )

    with pytest.raises(ValueError, match="calibration-only.*boxes"):
        Dataset.from_clips(clip)


def test_a_clip_read_from_a_video_file_is_refused(tmp_path):
    # Its frames have no image file to reference in place.
    video = tmp_path / "match.mp4"
    video.write_bytes(b"")
    clip = LabelledClip(
        name="match",
        video_path=video,
        fps=25,
        width=96,
        height=54,
        frames=(LabelledFrame(0, _people(["player"]), sv.Detections.empty()),),
        truth=frozenset({Truth.BOXES}),
    )

    with pytest.raises(ValueError, match=r"match\.mp4.*image sequence"):
        Dataset.from_clips(clip)


@pytest.mark.parametrize(
    "change",
    [
        "remove 000001.jpg",  # would move every label one frame back
        "remove 000002.jpg",  # a gap: VideoReader stops before it
        "remove 000003.jpg",
        "add 000000.jpg",  # would move every label one frame on
        "add 000004.jpg",
    ],
)
def test_images_that_are_not_one_per_frame_are_refused(tmp_path, change):
    clip = _clip(tmp_path, "SNMOT-001")
    action, name = change.split()
    image = tmp_path / "SNMOT-001" / "img1" / name
    if action == "remove":
        image.unlink()
    else:
        cv2.imwrite(str(image), np.zeros((54, 96, 3)))

    with pytest.raises(ValueError, match=r"SNMOT-001 has 3 frames .* \d images"):
        Dataset.from_clips(clip)


def test_boxes_are_clipped_to_the_image_and_round_trip_alike(tmp_path):
    gt = (
        "1,1,-4,40,10,20,1,-1,-1,-1\n"  # crosses the left and bottom edges
        "1,3,100,10,5,5,1,-1,-1,-1\n"  # wholly outside: dropped
        "2,3,200,10,5,5,1,-1,-1,-1\n"  # the frame's only box, outside: no sample
    )
    clip = _clip(tmp_path / "clips", "SNMOT-001", gt=gt)

    dataset = Dataset.from_clips(clip, train=1, valid=0)

    (sample,) = dataset["train"]
    np.testing.assert_allclose(sample.annotations.boxes, [[0, 40, 6, 54]])
    for fmt in ("yolo", "coco"):
        again = load_dataset(getattr(dataset, f"to_{fmt}")(tmp_path / fmt))
        (reloaded,) = again["train"]
        np.testing.assert_allclose(
            reloaded.annotations.boxes, [[0, 40, 6, 54]], atol=1e-3
        )


@pytest.mark.parametrize("class_name", ["other", None])
def test_a_box_outside_the_class_vocabulary_names_its_clip_and_frame(
    tmp_path, class_name
):
    cv2.imwrite(str(tmp_path / "000001.jpg"), np.zeros((54, 96, 3)))
    people = _people(["player"])
    if class_name is None:
        del people.data["class_name"]
    else:
        people.data["class_name"] = np.array([class_name])
    clip = LabelledClip(
        name="odd",
        video_path=tmp_path / "%06d.jpg",
        fps=25,
        width=96,
        height=54,
        frames=(LabelledFrame(0, people, sv.Detections.empty()),),
        truth=frozenset({Truth.BOXES}),
    )

    with pytest.raises(
        ValueError, match=f"Frame 0 of clip odd has class '{class_name or ''}'"
    ):
        Dataset.from_clips(clip)


def test_the_same_clip_twice_is_refused(tmp_path):
    # Its frames could land in two splits.
    clip = _clip(tmp_path, "SNMOT-001")

    with pytest.raises(ValueError, match="SNMOT-001.*twice"):
        Dataset.from_clips([clip, clip])


def test_the_lowest_numbered_image_of_the_sequence_is_frame_0(tmp_path):
    # As VideoReader and the pipeline read it; SoccerNet folders start at 1.
    for n in range(2):
        cv2.imwrite(str(tmp_path / f"frame{n:04d}.png"), np.zeros((54, 96, 3)))
    clip = LabelledClip(
        name="from-zero",
        video_path=tmp_path / "frame%04d.png",
        fps=25,
        width=96,
        height=54,
        frames=tuple(
            LabelledFrame(i, _people(["player"]), sv.Detections.empty())
            for i in range(2)
        ),
        truth=frozenset({Truth.BOXES}),
    )

    dataset = Dataset.from_clips(clip, train=1, valid=0)

    assert [s.image_path.name for s in dataset] == ["frame0000.png", "frame0001.png"]


def test_the_same_clip_reached_by_another_path_is_refused(tmp_path):
    clip = _clip(tmp_path, "SNMOT-001")
    (tmp_path / "link").symlink_to(tmp_path / "SNMOT-001")

    with pytest.raises(ValueError, match="twice"):
        Dataset.from_clips([clip, load_labelled_clip(tmp_path / "link")])


def test_a_sequence_opencv_cannot_open_is_refused(tmp_path):
    # OpenCV only finds a first image numbered 0 to 4.
    for n in range(10, 12):
        cv2.imwrite(str(tmp_path / f"{n:06d}.jpg"), np.zeros((54, 96, 3)))
    clip = LabelledClip(
        name="late",
        video_path=tmp_path / "%06d.jpg",
        fps=25,
        width=96,
        height=54,
        frames=tuple(
            LabelledFrame(i, _people(["player"]), sv.Detections.empty())
            for i in range(2)
        ),
        truth=frozenset({Truth.BOXES}),
    )

    with pytest.raises(ValueError, match=r"late.*000010\.jpg.*0 to 4"):
        Dataset.from_clips(clip)


def test_no_clip_is_refused():
    with pytest.raises(ValueError, match="at least one clip"):
        Dataset.from_clips([])


def test_a_clip_without_a_boxed_frame_warns_and_keeps_its_split_slot(tmp_path, caplog):
    clips = [_clip(tmp_path, "SNMOT-001"), _clip(tmp_path, "SNMOT-002", gt="")]

    with caplog.at_level("WARNING"):
        dataset = Dataset.from_clips(clips, train=0.5, valid=0.5)

    assert "SNMOT-002 has no frame with a box" in caplog.text
    # The empty clip took the other split's one slot, which stays empty.
    assert len(dataset.split_names) == 1
    assert len(dataset) == 2


# --------------------------------------------------- pitch lines (Task.LINES)
FRAME = (320, 180)


def _calibrated(root, name, homographies):
    """A synthetic clip of these frame -> pitch homographies, as an image sequence."""
    return synthetic_pitch_clip(root / name / "%06d.png", homographies, FRAME)


def _wide_view():
    """Frame -> pitch homography of the centre: the far touchline on row 15, the near one on the bottom row."""
    src = np.float32([[27.5, 68], [77.5, 68], [87.5, 0], [17.5, 0]])
    dst = np.float32([[0, 180], [320, 180], [290, 15], [30, 15]])
    return cv2.getPerspectiveTransform(dst, src)


def test_a_calibrated_clip_becomes_pitch_line_samples(tmp_path):
    homographies = broadcast_homographies(4, FRAME, seed=0)
    clip = _calibrated(tmp_path, "views", homographies)

    dataset = Dataset.from_clips(clip, train=1, valid=0, task=Task.LINES)

    assert dataset.task is Task.LINES
    assert dataset.class_names == [m.value for m in MARKINGS]
    samples = dataset["train"]
    assert [s.image_path for s in samples] == [
        tmp_path / "views" / f"{n:06d}.png" for n in range(4)
    ]
    for sample, homography in zip(samples, homographies, strict=True):
        annotations = sample.annotations
        assert (sample.width, sample.height) == FRAME
        assert len(annotations) == 0
        assert annotations.weight == 1.0
        assert annotations.view is PitchView.MAIN
        assert annotations.lines and set(annotations.lines) <= set(dataset.class_names)
        for name, pts in annotations.lines.items():
            assert pts.dtype == np.float32 and pts.ndim == 2 and pts.shape[1] == 2
            assert len(pts) >= 2
            finite = pts[np.isfinite(pts).all(axis=1)]
            assert len(finite) >= 2
            assert (
                (finite >= -1e-4) & (finite <= (FRAME[0] + 1e-4, FRAME[1] + 1e-4))
            ).all()
            pitch_xy = frame_to_pitch(finite, homography)
            idx = np.full(len(finite), INDEX[PitchMarking(name)], dtype=int)
            assert marking_distance(idx, pitch_xy).max() < 0.05
        targets = render_line_targets(annotations.lines, (80, 45), stride=4)
        assert targets.shape == (20, 45, 80) and targets.max() > 0.5


def test_a_split_circle_keeps_every_visible_arc_for_target_rendering(tmp_path):
    from tactifoot_vision.data.pitch_lines import _polyline_runs
    from tactifoot_vision.viz import draw_annotations

    # Three cases where the centre circle leaves the frame and re-enters it:
    # a broadcast view from the notebook recipe, a close-up, and a narrow strip
    # where the unseen parts lie far beyond 4*height outside the frame.
    broadcast = broadcast_homographies(40, (640, 360), seed=1)[32]
    closeup = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [320, 0], [320, 180], [0, 180]]),
        np.float32([[42.5, 28.5], [62.5, 28.5], [62.5, 39.5], [42.5, 39.5]]),
    )
    narrow_strip = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [640, 0], [640, 360], [0, 360]]),
        np.float32([[42.5, 33.1], [62.5, 33.1], [62.5, 34.9], [42.5, 34.9]]),
    )
    for tag, homography, size in (
        ("broadcast", broadcast, (640, 360)),
        ("closeup", closeup, (320, 180)),
        ("narrow_strip", narrow_strip, (640, 360)),
    ):
        clip = synthetic_pitch_clip(tmp_path / tag / "%06d.png", [homography], size)
        (sample,) = Dataset.from_clips(clip, train=1, valid=0, task=Task.LINES)["train"]
        pts = sample.annotations.lines[PitchMarking.CIRCLE_CENTRAL.value]
        runs = _polyline_runs(pts)
        assert len(runs) >= 2, tag
        for run in runs:
            assert ((run >= -1e-4) & (run <= (size[0] + 1e-4, size[1] + 1e-4))).all()
        grid = (size[0] // 4, size[1] // 4)
        channel = render_line_targets(sample.annotations.lines, grid, stride=4)[
            INDEX[PitchMarking.CIRCLE_CENTRAL]
        ]
        for run in runs:
            mid = run[len(run) // 2]
            gx, gy = int(round(mid[0] / 4)), int(round(mid[1] / 4))
            patch = channel[max(0, gy - 1) : gy + 2, max(0, gx - 1) : gx + 2]
            assert patch.max() > 0.9, (tag, mid)
        if tag == "narrow_strip":
            # Check both expected circle crossings (52.5 +- 9.15 m -> x = 27.2 and 612.8 px)
            # independently of the returned points, with no chord across the middle.
            from tactifoot_vision.data import Annotations

            assert channel[:, 5:9].max() > 0.9
            assert channel[:, 151:156].max() > 0.9
            assert channel[:, 40:120].max() == 0.0
            circle_only = Annotations(
                [], [], lines={PitchMarking.CIRCLE_CENTRAL.value: pts}
            )
            drawn = draw_annotations(
                np.zeros((size[1], size[0], 3), np.uint8), circle_only
            )
            assert drawn[:, :40].any() and drawn[:, -40:].any()
            assert not drawn[:, 160:480].any()


def test_line_net_samples_leave_letterbox_padding_empty(tmp_path):
    """640x360 frames padded to 640x368 for the line network keep zero targets in the gray bottom margin."""
    from tactifoot_vision.models._line_net import NetSpec, _Samples

    size = (640, 360)
    homography = broadcast_homographies(40, size, seed=8)[30]
    clip = synthetic_pitch_clip(tmp_path / "pad" / "%06d.png", [homography], size)
    dataset = Dataset.from_clips(clip, train=1, valid=0, task=Task.LINES)
    spec = NetSpec()
    _, target, _ = _Samples(dataset["train"], spec, augment=False, seed=0)[0]
    img_rows = size[1] // spec.stride
    assert target.shape == (len(MARKINGS), spec.out_size[1], spec.out_size[0])
    assert spec.out_size[1] > img_rows
    assert float(target[:, img_rows:, :].max()) == 0.0
    assert float(target[INDEX[PitchMarking.CIRCLE_CENTRAL], :img_rows, :].max()) > 0.9


def test_subpixel_arc_slivers_are_dropped_while_longer_arcs_survive(tmp_path):
    """Arc runs shorter than 1 px are discarded (matching straight lines) while longer visible runs survive."""
    from tactifoot_vision.data.pitch_lines import _polyline_runs

    # At y = 26 and y = 42 the centre circle crosses x = 52.5 + sqrt(9.15^2 - 8^2).
    # Extending the right edge 2 cm past that point puts two ~0.45 px slivers in the
    # right corners while the left arc stays ~288 px long inside the frame.
    y_top, y_bot = 26.0, 42.0
    x_edge = 52.5 + float(np.sqrt(9.15**2 - (y_top - 34.0) ** 2))
    x_right = x_edge + 0.02
    dst = np.float32([[0, 0], [FRAME[0], 0], [*FRAME], [0, FRAME[1]]])
    mixed = cv2.getPerspectiveTransform(
        dst,
        np.float32([[42.0, y_top], [x_right, y_top], [x_right, y_bot], [42.0, y_bot]]),
    )
    # Same right corner at 10x tighter poke (~0.13 px) without the left arc in view.
    x_sliver = x_edge + 0.002
    sliver_only = cv2.getPerspectiveTransform(
        dst,
        np.float32(
            [[52.0, y_top], [x_sliver, y_top], [x_sliver, y_bot], [52.0, y_bot]]
        ),
    )

    clip = _calibrated(tmp_path, "sliver", [mixed, sliver_only])
    s_mixed, s_sliver = Dataset.from_clips(clip, train=1, valid=0, task=Task.LINES)[
        "train"
    ]

    pts = s_mixed.annotations.lines[PitchMarking.CIRCLE_CENTRAL.value]
    runs = _polyline_runs(pts)
    assert len(runs) == 1 and np.isfinite(pts).all()
    assert runs[0][:, 0].max() < FRAME[0] - 50  # only the long left arc remains
    assert PitchMarking.CIRCLE_CENTRAL.value not in s_sliver.annotations.lines


def test_a_wide_view_clips_straight_lines_and_keeps_the_centre_circle(tmp_path):
    clip = _calibrated(tmp_path, "wide", [_wide_view()])

    (sample,) = Dataset.from_clips(clip, train=1, valid=0, task="lines")["train"]
    lines = sample.annotations.lines
    assert {
        PitchMarking.SIDE_LINE_TOP.value,
        PitchMarking.SIDE_LINE_BOTTOM.value,
        PitchMarking.MIDDLE_LINE.value,
        PitchMarking.CIRCLE_CENTRAL.value,
    } <= set(lines)
    # The far touchline's endpoints lie outside the frame, yet the clipped segment
    # runs along row 15 inside the frame.
    top = lines[PitchMarking.SIDE_LINE_TOP.value]
    assert len(top) == 2
    np.testing.assert_allclose(top[:, 1], [15.0, 15.0], atol=1e-3)
    # The full centre circle is visible and closed.
    circle = lines[PitchMarking.CIRCLE_CENTRAL.value]
    np.testing.assert_allclose(circle[0], circle[-1], atol=1e-4)


def test_markings_beyond_the_horizon_are_clipped_out(tmp_path):
    # A camera standing at x = 50 on the pitch looks towards x = 105: the
    # left half lies behind it and must not appear mirrored into the frame.
    to_frame = np.array([[160, 100, -11400], [40, 0, -1700], [1, 0, -50.0]])
    clip = _calibrated(tmp_path, "horizon", [np.linalg.inv(to_frame)])

    (sample,) = Dataset.from_clips(clip, train=1, valid=0, task="lines")["train"]
    names = set(sample.annotations.lines)
    left_only = {
        m.value for m in MARKINGS if "left" in m.value
    }  # all lie at x <= 20.15 < 50
    assert not (names & left_only)
    assert PitchMarking.SIDE_LINE_RIGHT.value in names


def test_a_frame_without_calibration_is_left_out(tmp_path):
    clip = _calibrated(tmp_path, "gap", broadcast_homographies(3, FRAME, seed=0))
    frames = list(clip.frames)
    frames[1] = replace(frames[1], homography=None)
    clip = replace(clip, frames=tuple(frames))

    dataset = Dataset.from_clips(clip, train=1, valid=0, task="lines")

    assert [s.image_path.name for s in dataset] == ["000000.png", "000002.png"]


def test_every_frame_of_a_calibrated_clip_lands_in_one_split(tmp_path):
    clips = [
        _calibrated(tmp_path, f"views-{i}", broadcast_homographies(2, FRAME, seed=i))
        for i in range(5)
    ]

    dataset = Dataset.from_clips(clips, train=0.6, valid=0.2, test=0.2, task="lines")

    clips_per_split = {
        split: {_clip_of(s, clips).name for s in dataset[split]}
        for split in dataset.split_names
    }
    assert {s: len(c) for s, c in clips_per_split.items()} == {
        "train": 3,
        "valid": 1,
        "test": 1,
    }
    assert {s: len(dataset[s]) for s in dataset.split_names} == {
        "train": 6,
        "valid": 2,
        "test": 2,
    }


def test_a_clip_without_calibration_truth_is_refused_by_name(tmp_path):
    clip = _clip(tmp_path, "SNMOT-001")  # boxes, no calibration

    with pytest.raises(ValueError, match="SNMOT-001.*calibration"):
        Dataset.from_clips(clip, task="lines")


def test_lines_dataset_from_clips_cannot_export_to_yolo_or_coco(tmp_path):
    clip = _calibrated(tmp_path, "views", broadcast_homographies(2, FRAME, seed=0))
    dataset = Dataset.from_clips(clip, train=1, valid=0, task=Task.LINES)

    for layout in ("to_yolo", "to_coco"):
        with pytest.raises(ValueError, match="no (YOLO|COCO) layout"):
            getattr(dataset, layout)(tmp_path / layout)
