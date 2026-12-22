"""Shot geometry on hand-computed positions (``tv.analysis.shot_geometry``)."""

import numpy as np
import pytest

from tactifoot_vision.analysis import shot_geometry
from tactifoot_vision.pitch import SoccerPitch

METRES, STATSBOMB = SoccerPitch(), SoccerPitch(120, 80)

# A shot at x = 105 from 12 m out and 5 m off the centre: 13 m to the goal.
SHOOTER = (93.0, 39.0)
GOALKEEPER = (102.0, 34.0)
OPPONENTS = [
    (99.0, 36.5),  # on the shooter-to-goal line, in the triangle
    (93.0, 41.0),  # 2 m to the side
    (90.0, 35.0),  # 5 m behind
    (np.nan, np.nan),  # no position
]
TEAMMATES = [(101.0, 36.0), (101.0, 44.0)]  # in the triangle, wide of it


def _place(xy, pitch: SoccerPitch, direction: int) -> np.ndarray:
    """Metres towards x = 105, in ``pitch`` units towards either goal."""
    xy = np.asarray(xy, dtype=float)
    if direction == -1:  # the same play seen from the other end
        xy = [105, 68] - xy
    return xy * [pitch.length / 105, pitch.width / 68]


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("pitch", [METRES, STATSBOMB], ids=["metres", "statsbomb"])
def test_geometry_by_hand_at_both_goals_in_both_units(pitch, direction):
    shot = shot_geometry(
        _place(SHOOTER, pitch, direction),
        direction,
        opponents=_place(OPPONENTS, pitch, direction),
        teammates=_place(TEAMMATES, pitch, direction),
        goalkeeper=_place(GOALKEEPER, pitch, direction),
        pitch=pitch,
    )
    assert shot == pytest.approx({
        "distance": 13.0,
        # The posts are 12 m ahead and 5 -+ 3.66 m to the side.
        "goal_angle": np.arctan(8.66 / 12) - np.arctan(1.34 / 12),
        "opponents_in_triangle": 1,
        "teammates_in_triangle": 1,
        "nearest_opponent": 2.0,
        "opponents_within_radius": 1,
        "goalkeeper_distance": np.hypot(9, 5),
        "goalkeeper_goal_distance": 3.0,
        # The line falls 5 m in 13; the goalkeeper is 3 m along the goal's
        # axis from its end: 3 * 5 / 13, on the shooter's left.
        "goalkeeper_offset": 15 / 13,
    })  # fmt: skip


def test_statsbomb_positions_give_metres_with_the_default_scale_of_the_pitch():
    # 12 units before the goal at x = 120, central: 10.5 m.
    shot = shot_geometry((108, 40), 1, opponents=[], teammates=[], pitch=STATSBOMB)
    assert shot["distance"] == pytest.approx(10.5)
    assert shot["goal_angle"] == pytest.approx(2 * np.arctan(3.66 / 10.5))


def test_the_goalkeeper_counts_within_the_radius_only():
    shot = shot_geometry(
        (100, 34), 1, opponents=[(96, 34)], teammates=[], goalkeeper=(102, 34)
    )
    assert shot["opponents_within_radius"] == 1
    assert shot["opponents_in_triangle"] == 0
    assert shot["nearest_opponent"] == 4
    assert shot["goalkeeper_offset"] == 0
    wider = shot_geometry(
        (100, 34), 1, opponents=[(96, 34)], teammates=[], goalkeeper=(102, 34), radius=4
    )
    assert wider["opponents_within_radius"] == 2


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("pitch", [METRES, STATSBOMB], ids=["metres", "statsbomb"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])  # the pipeline's is 32
def test_people_on_and_past_the_edges(dtype, pitch, direction):
    def shot(shooter, opponent, **options):
        return shot_geometry(
            _place(shooter, pitch, direction).astype(dtype),
            direction,
            opponents=[_place(opponent, pitch, direction).astype(dtype)],
            teammates=[],
            pitch=pitch,
            **options,
        )

    # Halfway from the shooter to a post, then just outside that edge.
    assert shot((103, 34), (104, 32.17))["opponents_in_triangle"] == 1
    assert shot((103, 34), (104, 32.16))["opponents_in_triangle"] == 0
    assert shot((97, 34), (101, 32.17))["opponents_in_triangle"] == 1
    # Behind the goal line, between the lines through the posts.
    assert shot((93, 34), (106, 34))["opponents_in_triangle"] == 0
    # Exactly at the radius.
    assert shot((90, 34), (93, 34), radius=3)["opponents_within_radius"] == 1
    # From the goal line the triangle is the stretch to the far post.
    assert shot((105, 25), (105, 35))["opponents_in_triangle"] == 1
    assert shot((105, 25), (105, 60))["opponents_in_triangle"] == 0
    # The goalkeeper on the shooter's right.
    keeper = _place((102, 36), pitch, direction)
    offset = shot((95, 34), (90, 34), goalkeeper=keeper)["goalkeeper_offset"]
    assert offset == pytest.approx(-2)


@pytest.mark.parametrize("goalkeeper", [None, (np.nan, np.nan), (np.inf, 34)])
def test_nobody_around_the_shooter(goalkeeper):
    shot = shot_geometry((94, 34), 1, opponents=[], teammates=[], goalkeeper=goalkeeper)
    for name in ("opponents_in_triangle", "teammates_in_triangle", "opponents_within_radius"):  # fmt: skip
        assert shot[name] == 0
    for name in ("nearest_opponent", "goalkeeper_distance", "goalkeeper_goal_distance", "goalkeeper_offset"):  # fmt: skip
        assert np.isnan(shot[name])


@pytest.mark.parametrize(
    ("shooter", "direction", "options", "message"),
    [
        ((np.nan, np.nan), 1, {}, "shooter"),
        ([(90, 34)], 1, {}, "shooter"),
        ((90, 34), 0, {}, "direction"),
        ((90, 34), 1, {"radius": -1}, "radius"),
        ((90, 34), 1, {"opponents": (91, 34)}, "opponents"),
        ((90, 34), 1, {"goalkeeper": [(104, 34)]}, "goalkeeper"),
    ],
)
def test_bad_input_is_refused(shooter, direction, options, message):
    with pytest.raises(ValueError, match=message):
        shot_geometry(
            shooter, direction, **{"opponents": [], "teammates": [], **options}
        )
