"""In-memory index of an annotated image dataset (detection, or pitch lines)."""

import logging
import numbers
import random
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from tactifoot_vision.data._files import clipped_box
from tactifoot_vision.data.annotations import Annotations, Task
from tactifoot_vision.data.labelled_clip import LabelledClip, Truth
from tactifoot_vision.data.split_leakage import (
    SplitLeakage,
    find_split_leakage,
    warn_leaked_test,
)
from tactifoot_vision.data.video import sequence_images
from tactifoot_vision.enums import (
    DetectionKey,
    LinkMode,
    ObjectKind,
    PitchMarking,
    PitchView,
    Role,
    Split,
)
from tactifoot_vision.pitch.markings import GEOMETRY, INDEX, MARKINGS, Marking

logger = logging.getLogger(__name__)

# The classes of a dataset built from labelled clips: the package vocabulary.
_CLIP_CLASSES = tuple(
    kind.value for kind in (Role.PLAYER, Role.GOALKEEPER, Role.REFEREE, ObjectKind.BALL)
)
# OpenCV's image-sequence reader only finds a first image numbered 0 to 4.
_LAST_FIRST_IMAGE = 4
# Pitch-arc sampling step in metres when projecting markings into a frame.
_ARC_STEP_M = 0.25


@dataclass(frozen=True)
class Sample:
    """One image on disk with its labels (pixel coordinates)."""

    image_path: Path
    width: int
    height: int
    annotations: Annotations

    def read_image(self) -> np.ndarray:
        """Load the image as a BGR ``uint8`` array (OpenCV convention)."""
        image = cv2.imread(str(self.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read image {self.image_path}")
        return image


@dataclass
class Dataset:
    """Annotated images grouped into ``train`` / ``valid`` / ``test`` splits.

    A ``Dataset`` is a lightweight index: images stay on disk, labels live in
    memory. All operations return new datasets, and ``to_yolo`` / ``to_coco``
    write whatever format a training backend needs.

    Load one with :func:`load_dataset` (YOLO ``data.yaml`` or COCO folder).
    """

    task: Task
    class_names: list[str]
    splits: dict[str, list[Sample]] = field(default_factory=dict)
    name: str = "dataset"

    def __post_init__(self) -> None:
        self.task = Task(self.task)
        self.splits = {Split.parse(k): list(v) for k, v in self.splits.items()}

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, path: str | Path) -> "Dataset":
        """Load a YOLO (``data.yaml`` or its folder) or COCO (split folders) dataset."""
        path = Path(path)
        if path.is_file() and path.suffix in {".yaml", ".yml"}:
            return cls.from_yolo(path)
        if path.is_dir():
            if (path / "data.yaml").is_file():
                return cls.from_yolo(path / "data.yaml")
            if any(
                (path / s / "_annotations.coco.json").is_file()
                for s in ("train", "valid", "val", "test")
            ):
                return cls.from_coco(path)
        raise FileNotFoundError(
            f"{path} is neither a YOLO data.yaml (or its folder) nor a COCO dataset folder"
        )

    @classmethod
    def from_yolo(cls, data_yaml: str | Path) -> "Dataset":
        from tactifoot_vision.data import yolo

        dataset = yolo.read_dataset(Path(data_yaml))
        warn_leaked_test(dataset.splits)
        return dataset

    @classmethod
    def from_coco(cls, root: str | Path) -> "Dataset":
        from tactifoot_vision.data import coco

        dataset = coco.read_dataset(Path(root))
        warn_leaked_test(dataset.splits)
        return dataset

    @classmethod
    def from_clips(
        cls,
        clips: LabelledClip | Iterable[LabelledClip],
        train: float = 0.8,
        valid: float = 0.2,
        test: float = 0.0,
        seed: int = 0,
        task: Task | str = Task.DETECT,
    ) -> "Dataset":
        """Detection or pitch-line dataset of the frames of labelled clips, split per clip.

        The fractions count clips, not frames, and are rounded as in
        :meth:`resplit`: every frame of a clip lands in the clip's split, so
        adjacent frames never sit on both sides of a split. Each labelled
        frame becomes a sample whose image is that frame's file of the
        clip's image sequence, referenced in place.

        ``task="detect"`` labels the clips' box truth. A frame without a box
        is left out, since a clip cannot tell an empty frame from an
        unlabelled one.

        ``task="lines"`` labels the clips' calibration truth: each calibrated
        frame's visible pitch markings (the 20 :class:`~tactifoot_vision.enums.PitchMarking`
        segments and arcs) are projected into frame pixels through the inverse
        of its frame -> pitch homography (in default 105 x 68 m pitch units),
        clipped to the visible side of the horizon and to the frame (disjoint
        visible arcs of a circle are separated by a ``[nan, nan]`` row), with
        ``weight=1.0`` and ``view="main"`` (assuming main-side camera views). A frame without
        calibration or without any visible marking is left out; a clip without
        calibration truth is refused.

        For both tasks the images must be one per frame, numbered without a gap, the
        lowest-numbered being frame 0 as :class:`VideoReader` reads them; its
        number must be 0 to 4, the first numbers OpenCV looks for. The
        SoccerNet readers number from 1 (image ``n`` is frame ``n - 1``), so
        a SoccerNet folder that also holds an image 0 is refused rather than
        read one frame off; :func:`synthetic_pitch_clip` writes such a
        sequence when given a pattern. Detection boxes are clipped to the
        image. A clip without a labelled frame still takes a clip's share of its
        split, with a warning. Detection classes are ``player``,
        ``goalkeeper``, ``referee`` and ``ball``; pitch-line classes are the
        20 :class:`~tactifoot_vision.enums.PitchMarking` names. A clip without
        the task's truth, one with another detection class, one read from a
        video file (its frames have no file of their own; extract them first),
        a missing or extra image and the same clip passed twice are
        ``ValueError``, as is no clip at all.
        """
        task = Task.parse(task, "task")
        clips = [clips] if isinstance(clips, LabelledClip) else list(clips)
        if not clips:
            raise ValueError("A dataset from clips needs at least one clip")
        seen: set[Path] = set()
        for clip in clips:
            # Resolved, so one sequence reached by two paths is caught too.
            images = clip.video_path.parent.resolve() / clip.video_path.name
            if images in seen:
                raise ValueError(
                    f"Clip {clip.name} ({clip.video_path}) is given twice; its "
                    "frames could land in two splits"
                )
            seen.add(images)
        make_samples = _clip_samples if task is Task.DETECT else _line_samples
        pairs = [(clip, make_samples(clip)) for clip in clips]
        for clip, samples in pairs:
            if not samples:
                logger.warning(
                    "Clip %s has no frame with %s; it makes no sample but "
                    "still counts as a clip in the split fractions",
                    clip.name,
                    "a box" if task is Task.DETECT else "visible pitch lines",
                )
        splits = {
            split: [sample for _, samples in members for sample in samples]
            for split, members in _split_by_fractions(
                pairs, train, valid, test, seed
            ).items()
        }
        if task is Task.DETECT:
            return cls(task=task, class_names=list(_CLIP_CLASSES), splits=splits)
        return cls(
            task=task,
            class_names=[m.value for m in MARKINGS],
            splits=splits,
        )

    # ------------------------------------------------------------------- access
    def __getitem__(self, split: Split | str) -> list[Sample]:
        """The samples of ``split`` (a new list; empty if the split is missing)."""
        return list(self.splits.get(Split.parse(split), []))

    def __len__(self) -> int:
        return sum(len(samples) for samples in self.splits.values())

    def __iter__(self) -> Iterator[Sample]:
        for split in self.split_names:
            yield from self.splits[split]

    @property
    def split_names(self) -> list[str]:
        return [s.value for s in Split if self.splits.get(s)]

    def read(self, split: Split | str, index: int) -> tuple[np.ndarray, Annotations]:
        """Return ``(image_bgr, annotations)`` of one sample."""
        sample = self.splits.get(Split.parse(split), [])[index]
        return sample.read_image(), sample.annotations.copy()

    def summary(self) -> pd.DataFrame:
        """Images, objects and per-class object counts for every split."""
        rows = []
        for split in self.split_names:
            samples = self.splits[split]
            if self.task == Task.LINES:  # images showing each marking
                shown = Counter(n for s in samples for n in s.annotations.lines or {})
                rows.append(
                    {"split": split, "images": len(samples)}
                    | {name: shown[name] for name in self.class_names}
                )
                continue
            class_ids = np.concatenate(
                [s.annotations.class_ids for s in samples] or [np.zeros(0, np.int64)]
            )
            counts = np.bincount(class_ids, minlength=len(self.class_names))
            rows.append(
                {"split": split, "images": len(samples), "objects": int(class_ids.size)}
                | {name: int(counts[i]) for i, name in enumerate(self.class_names)}
            )
        return pd.DataFrame(rows).set_index("split") if rows else pd.DataFrame()

    def split_leakage(self) -> SplitLeakage:
        """Source frames and clips that sit in more than one split, per split pair.

        They are told apart by file name, see
        :func:`~tactifoot_vision.data.source_frame` and
        :func:`~tactifoot_vision.data.source_clip`.
        """
        return find_split_leakage(self.splits)

    def __repr__(self) -> str:
        sizes = ", ".join(f"{s}={len(self.splits[s])}" for s in self.split_names)
        return (
            f"Dataset(name={self.name!r}, task={self.task.value}, "
            f"classes={self.class_names}, {sizes or 'empty'})"
        )

    # ------------------------------------------------------ derived datasets
    def with_split(self, split: Split | str, samples: list[Sample]) -> "Dataset":
        """Return a copy where ``split`` holds ``samples``."""
        return replace(self, splits={**self.splits, Split.parse(split): list(samples)})

    def subset(
        self, size: int | float | Mapping[Split | str, int | float], seed: int = 0
    ) -> "Dataset":
        """Randomly keep ``size`` images per split.

        ``size`` is an image count (an integer, NumPy integers included), a
        fraction (a float in ``[0, 1]``) or a mapping
        ``{split: count_or_fraction}``; splits missing from the mapping are
        kept whole.
        """
        rng = random.Random(seed)
        sizes = (
            {Split.parse(k): v for k, v in size.items()}
            if isinstance(size, Mapping)
            else {}
        )
        splits = {}
        for split, samples in self.splits.items():
            want = sizes.get(split) if isinstance(size, Mapping) else size
            if want is None:
                splits[split] = list(samples)
                continue
            count = _subset_count(want, len(samples))
            splits[split] = rng.sample(samples, min(count, len(samples)))
        return replace(self, splits=splits)

    def resplit(
        self,
        train: float = 0.8,
        valid: float = 0.2,
        test: float = 0.0,
        seed: int = 0,
        group_by: Callable[[Sample], Hashable] | None = None,
    ) -> "Dataset":
        """Pool every image and split again with the given fractions.

        Split boundaries are rounded cumulatively and the rounding remainder
        goes to the last split with a non-zero fraction, so a split asked to
        be empty (``test=0``) stays empty.

        With ``group_by``, all images with the same key stay in one split:
        ``group_by=source_clip`` keeps the frames of a clip together,
        ``group_by=source_frame`` only the augmented copies of a frame. The
        fractions still count images. Groups are placed largest first, each in
        the split that lacks most images, which leaves every split within one
        largest group's size of its fraction (with few groups a split can stay
        empty); ``seed`` orders the groups of equal size.

        A test split that shares source frames with another split is logged as
        a warning.
        """
        if group_by is None:
            splits = _split_by_fractions(list(self), train, valid, test, seed)
        else:
            splits = _split_groups(list(self), group_by, train, valid, test, seed)
        warn_leaked_test(splits)
        return replace(self, splits=splits)

    def merge(self, other: "Dataset") -> "Dataset":
        """Concatenate the splits of two datasets with identical task and classes."""
        if other.task != self.task or other.class_names != self.class_names:
            raise ValueError(
                "Can only merge datasets with the same task and class names"
            )
        splits = {s: self[s] + other[s] for s in Split if self[s] or other[s]}
        return replace(self, splits=splits)

    # ----------------------------------------------------------------- export
    def to_yolo(
        self, out_dir: str | Path, link: LinkMode | str = LinkMode.SYMLINK
    ) -> Path:
        """Write the dataset in Ultralytics YOLO layout and return its ``data.yaml``."""
        from tactifoot_vision.data import yolo

        self._check_exportable("YOLO")
        return yolo.write_dataset(self, Path(out_dir), link=link)

    def to_coco(
        self, out_dir: str | Path, link: LinkMode | str = LinkMode.SYMLINK
    ) -> Path:
        """Write the dataset in Roboflow/RF-DETR COCO layout and return its root folder.

        Layout: ``<out_dir>/<split>/_annotations.coco.json`` next to the images.
        """
        from tactifoot_vision.data import coco

        self._check_exportable("COCO")
        return coco.write_dataset(self, Path(out_dir), link=link)

    def _check_exportable(self, layout: str) -> None:
        if self.task == Task.LINES:
            raise ValueError(
                f"A {Task.LINES.value} dataset has no {layout} layout; the lines "
                "backend trains on it as it is (tv.train('lines', dataset))"
            )


def _clip_samples(clip: LabelledClip) -> list[Sample]:
    """One sample per frame of ``clip`` with a box, its image the frame's file in place.

    Boxes are clipped to the image, as both exporters write them, and a box
    with nothing left inside it is dropped.
    """
    if Truth.BOXES not in clip.truth:
        raise ValueError(
            f"Clip {clip.name} has no {Truth.BOXES.value} truth, so it makes no "
            "detection samples"
        )
    samples = []
    for frame, image in zip(clip.frames, _frame_images(clip), strict=True):
        objects = [d for d in (frame.detections, frame.ball) if len(d)]
        names = [
            str(n)
            for d in objects
            for n in d.data.get(DetectionKey.CLASS_NAME, [""] * len(d))
        ]
        unknown = sorted(set(names) - set(_CLIP_CLASSES))
        if unknown:
            raise ValueError(
                f"Frame {frame.index} of clip {clip.name} has class {unknown[0]!r}; "
                f"a detection dataset from clips has classes {_CLIP_CLASSES}"
            )
        boxes, class_ids = [], []
        for box, name in zip(
            (box for d in objects for box in d.xyxy), names, strict=True
        ):
            box = clipped_box(box, clip.width, clip.height)
            if box is not None:
                boxes.append(box)
                class_ids.append(_CLIP_CLASSES.index(name))
        if boxes:
            annotations = Annotations(np.array(boxes), class_ids)
            samples.append(Sample(image, clip.width, clip.height, annotations))
    return samples


def _line_samples(clip: LabelledClip) -> list[Sample]:
    """One ``lines`` sample per calibrated frame of ``clip`` showing at least one marking."""
    if Truth.CALIBRATION not in clip.truth:
        raise ValueError(
            f"Clip {clip.name} has no {Truth.CALIBRATION.value} truth, so it makes "
            "no pitch line samples"
        )
    frame_size = (clip.width, clip.height)
    samples = []
    for frame, image in zip(clip.frames, _frame_images(clip), strict=True):
        if frame.homography is None:
            continue
        lines = _frame_lines(frame.homography, frame_size)
        if not lines:
            continue
        annotations = Annotations(
            np.zeros((0, 4)), np.zeros(0), lines=lines, weight=1.0, view=PitchView.MAIN
        )
        samples.append(Sample(image, clip.width, clip.height, annotations))
    return samples


def _frame_lines(
    homography: np.ndarray, frame_size: tuple[int, int]
) -> dict[str, np.ndarray]:
    """Visible pitch markings in frame pixels for a frame -> standard-pitch ``homography``."""
    width, height = frame_size
    to_frame = np.linalg.inv(homography)
    centre = homography @ np.array([width / 2, height / 2, 1.0])
    if abs(centre[2]) < 1e-12 * np.abs(homography).max():
        return {}
    centre_pitch = centre[:2] / centre[2]
    # w of a pitch point in the frame, positive on the frame centre's side of the horizon.
    w = to_frame[2] * np.sign(to_frame[2] @ np.append(centre_pitch, 1.0))
    margin = 1e-6 * (w @ np.append(centre_pitch, 1.0))
    lines: dict[str, np.ndarray] = {}
    for marking in GEOMETRY:
        if marking.kind == "line":
            clipped = _clip_segment(
                marking.start, marking.end, w[0], w[1], w[2] - margin
            )
            if clipped is None:
                continue
            pts = np.vstack(clipped)
            proj = np.column_stack([pts, np.ones(2)]) @ to_frame.T
            q = proj[:, :2] / proj[:, 2:]
            seg = _clip_to_frame(q[0], q[1], width, height)
            if seg is not None and np.hypot(*(seg[1] - seg[0])) >= 1.0:
                lines[marking.name.value] = np.vstack(seg).astype(np.float32)
        else:
            arc = _visible_arc(marking, to_frame, w, margin, width, height)
            if arc is not None:
                lines[marking.name.value] = arc
    return lines


def _clip_segment(
    a: np.ndarray, b: np.ndarray, nx: float, ny: float, c: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Clip the segment ``a -> b`` to the half-plane ``nx*x + ny*y + c >= 0``."""
    va = float(nx * a[0] + ny * a[1] + c)
    vb = float(nx * b[0] + ny * b[1] + c)
    if va < 0 and vb < 0:
        return None
    if va < 0:
        a = a + (va / (va - vb)) * (b - a)
    elif vb < 0:
        b = a + (va / (va - vb)) * (b - a)
    return a, b


def _arc_points(marking: Marking) -> np.ndarray:
    """Ordered points every ``_ARC_STEP_M`` along a pitch circle or penalty arc."""
    if marking.name is PitchMarking.CIRCLE_CENTRAL:
        n = max(16, int(round(2 * np.pi * marking.radius / _ARC_STEP_M)))
        angles = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    else:
        # Penalty arc: the part of the circle outside its penalty box edge.
        box_marking = (
            PitchMarking.BIG_RECT_LEFT_MAIN
            if marking.name is PitchMarking.CIRCLE_LEFT
            else PitchMarking.BIG_RECT_RIGHT_MAIN
        )
        box_x = float(GEOMETRY[INDEX[box_marking]].start[0])
        half = float(np.arccos(abs(box_x - float(marking.centre[0])) / marking.radius))
        n = max(8, int(round(2 * half * marking.radius / _ARC_STEP_M)) + 1)
        if marking.name is PitchMarking.CIRCLE_LEFT:
            angles = np.linspace(-half, half, n)
        else:
            angles = np.linspace(np.pi - half, np.pi + half, n)
    return marking.centre + marking.radius * np.column_stack(
        [np.cos(angles), np.sin(angles)]
    )


def _clip_to_frame(
    a: np.ndarray, b: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Clip a 2D pixel segment ``a -> b`` to ``[0, width] x [0, height]``."""
    seg: tuple[np.ndarray, np.ndarray] | None = (a, b)
    for nx, ny, c in (
        (1.0, 0.0, 0.0),
        (-1.0, 0.0, float(width)),
        (0.0, 1.0, 0.0),
        (0.0, -1.0, float(height)),
    ):
        seg = _clip_segment(seg[0], seg[1], nx, ny, c)
        if seg is None:
            return None
    return seg


def _visible_arc(
    marking: Marking,
    to_frame: np.ndarray,
    w: np.ndarray,
    margin: float,
    width: int,
    height: int,
) -> np.ndarray | None:
    """Projected polyline of a circle or penalty arc clipped strictly to ``[0, width] x [0, height]``.

    Each sampled step is clipped to the visible side of the horizon, projected
    and clipped to the frame rectangle. Disjoint visible pieces of at least
    1 px total length are kept and separated by a ``[nan, nan]`` row so
    rasterizers draw each arc independently without chords or points outside
    the frame.
    """
    pts = _arc_points(marking)
    closed = marking.name is PitchMarking.CIRCLE_CENTRAL
    count = len(pts) if closed else len(pts) - 1
    runs: list[list[np.ndarray]] = []
    for i in range(count):
        clipped_pitch = _clip_segment(
            pts[i], pts[(i + 1) % len(pts)], w[0], w[1], w[2] - margin
        )
        if clipped_pitch is None:
            continue
        pair = np.vstack(clipped_pitch)
        proj = np.column_stack([pair, np.ones(2)]) @ to_frame.T
        q = proj[:, :2] / proj[:, 2:]
        seg = _clip_to_frame(q[0], q[1], width, height)
        if seg is None or np.hypot(*(seg[1] - seg[0])) < 1e-4:
            continue
        if runs and np.hypot(*(runs[-1][-1] - seg[0])) < 1e-3:
            runs[-1].append(seg[1])
        else:
            runs.append([seg[0], seg[1]])
    if closed and len(runs) >= 2 and np.hypot(*(runs[-1][-1] - runs[0][0])) < 1e-3:
        runs[0] = runs[-1][:-1] + runs[0]
        runs.pop()
    arrays: list[np.ndarray] = []
    for run in runs:
        arr = np.asarray(run, dtype=np.float32)
        if float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum()) >= 1.0:
            arrays.append(arr)
    if not arrays:
        return None
    if len(arrays) == 1:
        return arrays[0]
    sep = np.full((1, 2), np.nan, dtype=np.float32)
    parts = [arrays[0]]
    for arr in arrays[1:]:
        parts.extend([sep, arr])
    return np.vstack(parts)


def _frame_images(clip: LabelledClip) -> list[Path]:
    """The image file of each frame of ``clip``, as :class:`VideoReader` reads them.

    The lowest-numbered image is frame 0, and OpenCV only opens a sequence
    whose first image is numbered 0 to 4. The images must be exactly one
    per frame, numbered without a gap: a missing or extra image would move
    the labels onto other frames.
    """
    pattern = clip.video_path
    try:
        images = sequence_images(pattern)
    except ValueError:
        raise ValueError(
            f"Clip {clip.name} is read from {pattern}, not an image sequence, so "
            "its frames cannot be referenced in place; extract them first"
        ) from None
    numbers = [number for number, _ in images]
    first = numbers[0] if numbers else 0
    if first > _LAST_FIRST_IMAGE:
        raise ValueError(
            f"Clip {clip.name}: the first image matching {pattern} is "
            f"{images[0][1].name}, numbered {first}; OpenCV (VideoReader, the "
            f"pipeline) only opens a sequence starting at 0 to {_LAST_FIRST_IMAGE}"
        )
    if numbers != list(range(first, first + len(clip.frames))):
        found = f" ({images[0][1].name} to {images[-1][1].name})" if images else ""
        raise ValueError(
            f"Clip {clip.name} has {len(clip.frames)} frames but {pattern.parent} "
            f"holds {len(images)} images matching {pattern.name}{found}; it needs "
            "one image per frame, numbered without a gap"
        )
    return [path for _, path in images]


def _split_by_fractions[T](
    items: list[T], train: float, valid: float, test: float, seed: int
) -> dict[str, list[T]]:
    """Shuffle ``items`` and cut them into the non-empty splits of these fractions.

    Boundaries are rounded cumulatively and the remainder goes to the last
    split with a non-zero fraction, so a zero fraction stays empty.
    """
    fractions = _checked_fractions(train, valid, test)
    pool = list(items)
    random.Random(seed).shuffle(pool)
    last = max(i for i, f in enumerate(fractions.values()) if f > 0)
    splits, begin, cumulative = {}, 0, 0.0
    for position, (name, fraction) in enumerate(fractions.items()):
        cumulative += fraction
        end = len(pool) if position >= last else round(len(pool) * cumulative)
        splits[name] = pool[begin:end]
        begin = end
    return {k: v for k, v in splits.items() if v}


def _split_groups(
    samples: list[Sample],
    group_by: Callable[[Sample], Hashable],
    train: float,
    valid: float,
    test: float,
    seed: int,
) -> dict[str, list[Sample]]:
    """The non-empty splits of these fractions, never dividing a ``group_by`` group."""
    fractions = _checked_fractions(train, valid, test)
    by_key: dict[Hashable, list[Sample]] = {}
    for sample in samples:
        by_key.setdefault(group_by(sample), []).append(sample)
    groups = list(by_key.values())
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    share = len(samples) / sum(fractions.values())  # they sum to 1 only roughly
    lacking = {name: share * f for name, f in fractions.items() if f > 0}
    splits: dict[str, list[Sample]] = {name: [] for name in lacking}
    for group in groups:
        name = max(lacking, key=lacking.__getitem__)
        splits[name] += group
        lacking[name] -= len(group)
    return {k: v for k, v in splits.items() if v}


def _checked_fractions(train: float, valid: float, test: float) -> dict[str, float]:
    fractions = {Split.TRAIN: train, Split.VALID: valid, Split.TEST: test}
    if any(f < 0 for f in fractions.values()):
        raise ValueError(f"Split fractions must not be negative, got {fractions}")
    total = train + valid + test
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split fractions must sum to 1, got {total}")
    return fractions


def _subset_count(want: object, available: int) -> int:
    """Images to keep for a ``subset`` size: an integer count or a fraction in ``[0, 1]``."""
    if isinstance(want, numbers.Integral) and not isinstance(want, bool):
        if want < 0:
            raise ValueError(f"A subset count must be >= 0, got {want}")
        return int(want)
    if isinstance(want, numbers.Real) and not isinstance(want, bool):
        if not 0 <= want <= 1:
            raise ValueError(
                f"A subset fraction must be in [0, 1], got {want}; pass an int for a count"
            )
        return round(available * float(want))
    raise ValueError(f"A subset size must be a number, got {want!r}")


def load_dataset(path: str | Path) -> Dataset:
    """Load a YOLO (``data.yaml`` or its folder) or COCO dataset. See :class:`Dataset`."""
    return Dataset.load(path)
