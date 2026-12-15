"""The method interface: what a candidate implements and how the harness calls it.

A method is a class with a ``name`` and a frozen ``config``, registered with
:func:`register`. Per clip the harness calls ``start(info)`` once,
``step(frame, boxes, index)`` for every frame in order (causal: only frames
up to ``index`` have been seen), then ``finish(steps)`` for the ``final``
track. ``frame`` is the decoded BGR frame when the method sets
``needs_frame`` (else ``None``, so a scoring run skips decoding); ``boxes``
are the package detector's people boxes (xyxy, ``conf=0.3``). The two
networks are read through ``info.inputs``: cached outputs in a scoring run,
the real networks in the cost run.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hbench import networks


@dataclass
class Step:
    """One frame's output: ``matrix`` (frame -> pitch, 105 x 68 m corner origin) or None.

    ``fresh``: the matrix comes from this frame's evidence, not a held one.
    ``confidence``: the method's own trust in it, or None.
    """

    matrix: np.ndarray | None
    fresh: bool
    confidence: float | None = None


class Inputs:
    """The networks' outputs for a clip's frames: cached, or computed on the frame."""

    def __init__(self, cached=None, nets: "networks.Networks | None" = None) -> None:
        if (cached is None) == (nets is None):
            raise ValueError("give either cached outputs or the networks")
        self._cached = cached
        self._nets = nets
        self._offset = 0

    def with_offset(self, offset: int) -> "Inputs":
        """The same inputs with frame ``index`` read at ``index + offset`` (one SN-Calib image of a split)."""
        inputs = Inputs(self._cached, self._nets)
        inputs._offset = offset
        return inputs

    def keypoints(self, index: int, frame: np.ndarray | None) -> networks.Keypoints:
        """The keypoint model's first instance on frame ``index`` (32 xy and confidences)."""
        if self._cached is not None:
            return self._cached.keypoints(index + self._offset)
        if frame is None:
            raise ValueError("the live keypoint model needs the frame: set needs_frame")
        return self._nets.keypoints(frame)

    @property
    def live(self) -> bool:
        return self._nets is not None


@dataclass
class ClipInfo:
    split: str
    name: str
    n_frames: int
    width: int
    height: int
    fps: float
    inputs: Inputs


class Method:
    """Base class of a candidate: takes its frozen ``config``; subclasses override ``step``.

    ``name`` is the name it was registered under.
    """

    needs_frame: bool = False

    def __init__(self, config: Any) -> None:
        self.config = config
        self.name = ""
        self.info: ClipInfo | None = None

    def start(self, info: ClipInfo) -> None:
        self.info = info

    def step(self, frame: np.ndarray | None, boxes: np.ndarray, index: int) -> Step:
        raise NotImplementedError

    def finish(self, steps: list[Step]) -> list[np.ndarray | None] | None:
        """The ``final`` track; ``None`` = the causal matrices."""
        return None


@dataclass
class Registered:
    name: str
    factory: Callable[[], Method]
    config: Any = field(default=None)


METHODS: dict[str, Registered] = {}


def register(name: str, cls: type[Method], config: Any) -> None:
    """Make ``cls(config)`` runnable as ``--method name``."""
    if name in METHODS:
        raise ValueError(f"method {name} is already registered")
    METHODS[name] = Registered(name, lambda: cls(config), config)


def get(name: str) -> Method:
    import hbench.methods  # noqa: F401  (registers the methods)

    if name not in METHODS:
        raise SystemExit(f"unknown method {name}; known: {', '.join(sorted(METHODS))}")
    method = METHODS[name].factory()
    method.name = name
    return method
