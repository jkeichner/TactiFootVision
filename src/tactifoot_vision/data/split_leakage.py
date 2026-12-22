"""Split leakage: which source frames and clips sit in several splits of a dataset."""

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import combinations
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

import pandas as pd

from tactifoot_vision.enums import SPLIT_ALIASES, Split

if TYPE_CHECKING:
    from tactifoot_vision.data.dataset import Sample

logger = logging.getLogger(__name__)

_ROBOFLOW_COPY = re.compile(r"\.rf\.[^.]+$")
_ROBOFLOW_SUFFIX = re.compile(r"_(?:jpe?g|png|bmp|webp)$", re.IGNORECASE)
_SPLIT_FOLDERS = {*Split, *SPLIT_ALIASES}


def source_frame(sample: "Sample") -> str:
    """The video frame or photo ``sample`` comes from, the same for its Roboflow copies.

    For a Roboflow export this is the file name before ``.rf.<hash>``. Any
    other image is known by its path (symlinks resolved) without the suffix and
    the split folder of the YOLO and COCO layouts, so ``valid/images/7.jpg``
    and ``test/images/7.jpg`` are one frame while image 7 of two clip folders
    is two. Images numbered anew in every split therefore look shared, and
    their ``_aug<k>`` copies by :func:`~tactifoot_vision.augment.augment_dataset`
    look like frames of their own: resplit before augmenting.
    """
    stem = sample.image_path.stem
    if _ROBOFLOW_COPY.search(stem):
        return _ROBOFLOW_COPY.sub("", stem)
    path = PurePosixPath(sample.image_path.resolve().as_posix())
    folders = path.parent.parts
    kept = [
        part
        for i, part in enumerate(folders)
        # the split of <split>/images/..., images/<split>/... and <split>/<image>
        if part not in _SPLIT_FOLDERS
        or not (i == len(folders) - 1 or "images" in (folders[i - 1], folders[i + 1]))
    ]
    return str(PurePosixPath(*kept) / path.stem)


def source_clip(sample: "Sample") -> str:
    """The clip ``sample`` comes from: its :func:`source_frame` without the frame number.

    The frame number is the last number of the name: ``<clip>_mp4-0012_jpg``,
    ``<match>_<clip>_12_png`` and ``<clip>12`` belong to ``<clip>_mp4``,
    ``<match>_<clip>`` and ``<clip>``. A name of one or two numbers only
    (``1000``, ``45_12``) names no clip, so all such images of a folder count
    as one clip. A name without a final number is a clip of its own.
    """
    folder, slash, name = source_frame(sample).rpartition("/")
    name = _ROBOFLOW_SUFFIX.sub("", name)
    if re.fullmatch(r"\d+(_\d+)?", name):
        clip = re.sub(r"\d+", "#", name)
    else:
        clip = re.sub(r"[-_]?\d+$", "", name)
    return folder + slash + clip


@dataclass(frozen=True)
class SplitLeakage:
    """Source frames and clips shared by each pair of splits, sorted.

    Every pair of non-empty splits is a key, with an empty list when it
    shares nothing.
    """

    frames: dict[tuple[str, str], list[str]]
    clips: dict[tuple[str, str], list[str]]

    def summary(self) -> pd.DataFrame:
        """Shared frames and clips per split pair: their counts and one example of each."""
        rows = [
            {
                "splits": f"{first}/{second}",
                "shared_frames": len(frames),
                "shared_clips": len(self.clips[first, second]),
                "example_frame": next(iter(frames), ""),
                "example_clip": next(iter(self.clips[first, second]), ""),
            }
            for (first, second), frames in self.frames.items()
        ]
        return pd.DataFrame(rows).set_index("splits") if rows else pd.DataFrame()


def find_split_leakage(splits: Mapping[str, list["Sample"]]) -> SplitLeakage:
    """The :class:`SplitLeakage` of ``splits``."""
    return SplitLeakage(
        frames=_shared(splits, source_frame), clips=_shared(splits, source_clip)
    )


def warn_leaked_test(splits: Mapping[str, list["Sample"]]) -> None:
    """Log a warning for each split that shares source frames with the test split."""
    if not splits.get(Split.TEST):
        return
    for (first, second), frames in _shared(splits, source_frame).items():
        if second == Split.TEST and frames:
            logger.warning(
                "By file name, the test split shares %d source frame(s) with %s "
                "(e.g. %s), so it is not an independent test; see Dataset.split_leakage() and "
                "Dataset.resplit(group_by=source_clip)",
                len(frames),
                first,
                frames[0],
            )


def _shared(
    splits: Mapping[str, list["Sample"]], key: Callable[["Sample"], str]
) -> dict[tuple[str, str], list[str]]:
    keys = {s.value: {key(x) for x in splits[s]} for s in Split if splits.get(s)}
    return {(a, b): sorted(keys[a] & keys[b]) for a, b in combinations(keys, 2)}
