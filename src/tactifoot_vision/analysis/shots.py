"""Shot geometry: where a shot is taken from and who stands between it and the goal."""

import numpy as np
from numpy.typing import ArrayLike

from tactifoot_vision.pipeline.postprocess import metres_per_unit
from tactifoot_vision.pitch.pitch import SoccerPitch

_GOAL_WIDTH = 7.32  # metres between the posts
# Tolerance on the edges, in metres (square metres for the triangle's sides):
# pitch positions are float32, about 1e-5 m off, and more once scaled.
_EPS = 1e-3


def shot_geometry(
    shooter: ArrayLike,
    direction: int,
    *,
    opponents: ArrayLike,
    teammates: ArrayLike,
    goalkeeper: ArrayLike | None = None,
    pitch: SoccerPitch | None = None,
    radius: float = 3.0,
) -> dict[str, float]:
    """Geometry of one shot from the pitch positions at the moment it is taken.

    Take the positions from the contact frame or an earlier one: a later
    frame shows the goalkeeper's and the defenders' reaction, which a model
    of the chance must not see (post-contact leakage). Nothing here asks for
    the ball's flight or the outcome.

    Positions are in ``pitch`` units, as ``FrameResult.pitch_xy`` gives them;
    lengths come out in metres (pitch units scaled to a 105 x 68 m pitch), so
    any pitch gives the same numbers. The goal is 7.32 m wide on that pitch:
    on ``SoccerPitch(120, 80)`` its posts are at ``y`` = 35.7 and 44.3, where
    the homography puts them, not at StatsBomb's nominal 36 and 44.

    Args:
        shooter: ``(x, y)`` of the shooter.
        direction: the goal shot at: ``1`` for the one at ``x =
            pitch.length``, ``-1`` for the one at ``x = 0``, as
            :func:`~tactifoot_vision.analysis.attack_direction` gives for the
            shooter's team.
        opponents: ``(N, 2)`` outfield opponents, without the goalkeeper.
        teammates: ``(N, 2)`` teammates, without the shooter.
        goalkeeper: ``(x, y)`` of the opponents' goalkeeper, ``None`` when
            not seen.
        pitch: the positions' pitch (default 105 x 68 m).
        radius: reach of ``opponents_within_radius``, in metres.

    Returns:
        A row of features; people without a position (NaN) are left out:

        * ``distance``: shooter to the centre of the goal.
        * ``goal_angle``: angle between the posts seen from the shooter, in
          radians.
        * ``opponents_in_triangle``, ``teammates_in_triangle``: outfield
          opponents and teammates in the triangle of the shooter and the two
          posts, edges included.
        * ``nearest_opponent``: shooter to the nearest outfield opponent; NaN
          without one.
        * ``opponents_within_radius``: opponents, the goalkeeper included, at
          most ``radius`` from the shooter.
        * ``goalkeeper_distance``, ``goalkeeper_goal_distance``: goalkeeper to
          the shooter and to the centre of the goal.
        * ``goalkeeper_offset``: signed distance of the goalkeeper from the
          line through the shooter and the centre of the goal, positive on the
          shooter's left as they face the goal on the radar (``x`` to the
          right, ``y`` down). The goalkeeper's three are NaN without one.
    """
    if direction not in (1, -1):
        raise ValueError(f"direction must be 1 or -1, got {direction}")
    if not radius >= 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    pitch = pitch or SoccerPitch()
    scale = metres_per_unit(pitch)
    goal = np.array([pitch.length if direction == 1 else 0.0, pitch.width / 2]) * scale
    posts = goal + [[0, -_GOAL_WIDTH / 2], [0, _GOAL_WIDTH / 2]]
    origin = np.asarray(shooter, dtype=float)
    if origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError(f"shooter must be one (x, y) pitch position, got {shooter}")
    keeper = np.full(2, np.nan) if goalkeeper is None else np.asarray(goalkeeper, float)
    if keeper.shape != (2,):
        raise ValueError(f"goalkeeper must be one (x, y) position, got {goalkeeper}")
    if not np.isfinite(keeper).all():
        keeper = np.full(2, np.nan)

    # From here on, vectors from the shooter in metres.
    origin = origin * scale
    to_goal, to_posts = goal - origin, posts - origin
    to_keeper = keeper * scale - origin
    to_opponents = _positions(opponents, "opponents") * scale - origin
    to_teammates = _positions(teammates, "teammates") * scale - origin
    distance = np.hypot(*to_goal)
    keeper_distance = np.hypot(*to_keeper)
    opponent_distances = np.hypot(*to_opponents.T)
    return {
        "distance": float(distance),
        "goal_angle": float(
            np.arctan2(abs(_cross(*to_posts)), to_posts[0] @ to_posts[1])
        ),
        "opponents_in_triangle": _count_in_triangle(to_opponents, to_posts),
        "teammates_in_triangle": _count_in_triangle(to_teammates, to_posts),
        "nearest_opponent": float(min(opponent_distances, default=np.nan)),
        "opponents_within_radius": int(
            (np.append(opponent_distances, keeper_distance) <= radius + _EPS).sum()
        ),
        "goalkeeper_distance": float(keeper_distance),
        "goalkeeper_goal_distance": float(np.hypot(*(to_keeper - to_goal))),
        "goalkeeper_offset": float(_cross(to_keeper, to_goal) / distance)
        if distance > 0
        else np.nan,
    }


def _positions(people: ArrayLike, name: str) -> np.ndarray:
    """``people`` as an ``(N, 2)`` array without those that have no position."""
    xy = np.asarray(people, dtype=float)
    if xy.size == 0:
        return np.empty((0, 2))
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"{name} must be (N, 2) pitch positions, got shape {xy.shape}")
    return xy[np.isfinite(xy).all(axis=1)]


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _count_in_triangle(points: np.ndarray, posts: np.ndarray) -> int:
    """How many ``points`` lie in the triangle of the origin and the two ``posts``."""
    first, second = posts
    sides = np.stack([
        _cross(first, points),
        _cross(second - first, points - first),
        _cross(-second, points - second),
    ])  # fmt: skip
    inside = (sides >= -_EPS).all(axis=0) | (sides <= _EPS).all(axis=0)
    # From the goal line the triangle is a segment, and every point of that
    # line passes the test of its sides: the segment's ends bound it.
    corners = np.vstack([[0, 0], posts])
    inside &= (points >= corners.min(axis=0) - _EPS).all(axis=1)
    inside &= (points <= corners.max(axis=0) + _EPS).all(axis=1)
    return int(inside.sum())
