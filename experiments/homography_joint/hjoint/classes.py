"""The pitch markings the line network predicts and the solver fits: SoccerNet's 17 straight line classes and 3 circles.

Geometry from ``tv.pitch.SoccerPitch`` (105 x 68 m, corner origin), as the
benchmark's ``hbench.lines`` uses it: a straight class is the infinite line
through its segment, a circle class its full circle (the penalty arcs are
the part outside the box; their points lie on the circle all the same).
"""

from dataclasses import dataclass

import numpy as np
from tactifoot_vision.pitch import SoccerPitch

PITCH = SoccerPitch()
_V = PITCH.vertices.astype(float)
RADIUS = 9.15

# SoccerNet class -> (first, last) SoccerPitch vertex of its segment.
_SEGMENTS = {
    "Side line top": (0, 24),
    "Side line bottom": (5, 29),
    "Side line left": (0, 5),
    "Side line right": (24, 29),
    "Middle line": (13, 16),
    "Big rect. left top": (1, 9),
    "Big rect. left main": (9, 12),
    "Big rect. left bottom": (4, 12),
    "Big rect. right top": (25, 17),
    "Big rect. right main": (17, 20),
    "Big rect. right bottom": (28, 20),
    "Small rect. left top": (2, 6),
    "Small rect. left main": (6, 7),
    "Small rect. left bottom": (3, 7),
    "Small rect. right top": (26, 22),
    "Small rect. right main": (22, 23),
    "Small rect. right bottom": (27, 23),
}
_CIRCLES = {
    "Circle central": (PITCH.length / 2, PITCH.width / 2),
    "Circle left": tuple(_V[8]),
    "Circle right": tuple(_V[21]),
}
NAMES: tuple[str, ...] = tuple(_SEGMENTS) + tuple(_CIRCLES)
INDEX = {name: i for i, name in enumerate(NAMES)}
NUM_CLASSES = len(NAMES)
STRAIGHT = tuple(range(len(_SEGMENTS)))
CIRCLES = tuple(range(len(_SEGMENTS), NUM_CLASSES))


def _flip_name(name: str) -> str:
    if "left" in name:
        return name.replace("left", "right")
    if "right" in name:
        return name.replace("right", "left")
    return name


def _flip_across(name: str) -> str:
    if name.endswith("top"):
        return name.removesuffix("top") + "bottom"
    if name.endswith("bottom"):
        return name.removesuffix("bottom") + "top"
    return name


# A horizontal image flip of a main view mirrors the pitch along its length
# (left <-> right); of a view along the pitch, across it (top <-> bottom).
FLIP = tuple(INDEX[_flip_name(n)] for n in NAMES)
FLIP_ACROSS = tuple(INDEX[_flip_across(n)] for n in NAMES)


@dataclass(frozen=True)
class Marking:
    name: str
    kind: str  # "line" or "circle"
    # line: the segment's ends; circle: centre and radius
    start: np.ndarray
    end: np.ndarray
    centre: np.ndarray
    radius: float

    @property
    def line(self) -> np.ndarray:
        """Homogeneous pitch line (a, b, c), a x + b y + c = 0 with (a, b) a unit normal."""
        a = np.array([*self.start, 1.0])
        b = np.array([*self.end, 1.0])
        line = np.cross(a, b)
        return line / np.hypot(line[0], line[1])

    @property
    def conic(self) -> np.ndarray:
        """The circle as a symmetric 3 x 3 conic, X^T C X = 0, scaled by 1 / radius."""
        cx, cy = self.centre
        r = self.radius
        c = np.array(
            [[1.0, 0, -cx], [0, 1.0, -cy], [-cx, -cy, cx * cx + cy * cy - r * r]]
        )
        return c / r


def markings() -> list[Marking]:
    out = []
    for name, (i, j) in _SEGMENTS.items():
        out.append(Marking(name, "line", _V[i], _V[j], np.zeros(2), 0.0))
    for name, centre in _CIRCLES.items():
        c = np.array(centre, float)
        out.append(Marking(name, "circle", c, c, c, RADIUS))
    return out


MARKINGS = markings()
# Direction of a straight class on the pitch: "x" along the length, "y" across.
DIRECTION = tuple(
    ("x" if n.endswith(("top", "bottom")) else "y") if k in STRAIGHT else "xy"
    for k, n in enumerate(NAMES)
)
