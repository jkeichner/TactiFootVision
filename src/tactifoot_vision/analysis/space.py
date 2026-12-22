"""Space control: for each point of the pitch, which team would reach it first."""

import logging
from dataclasses import dataclass, fields
from functools import lru_cache

import numpy as np

from tactifoot_vision.analysis.velocity import _velocities_near
from tactifoot_vision.enums import SpaceModel
from tactifoot_vision.pipeline.postprocess import metres_per_unit
from tactifoot_vision.pipeline.result import PipelineResult
from tactifoot_vision.pitch.pitch import SoccerPitch

logger = logging.getLogger(__name__)

# Pitch control's integral over time
_START = -4  # intercept_sigmas before the cell's first arrival
_LIMIT = 20.0  # seconds
_LEFT = 1e-3  # share of a cell left free at which its integral may end
_UNCONTROLLED = 0.01  # share of a cell left free at the limit that is worth a warning
_SPACING = 0.55  # intercept_sigmas between nodes
_MIN_NODES = 12
_NEGLIGIBLE = 10  # logits: a player e^-10 as likely to be there is left out
_WINDOW = 40  # logits of time integrated together
_SURE = 17  # logits: a player this long there is there for certain, to float32
_BLOCK = 20  # cells a side: few enough to share their players and fit the cache

_leggauss = lru_cache(maxsize=8)(np.polynomial.legendre.leggauss)

Team = tuple[np.ndarray, np.ndarray]  # players' positions (m) and velocities (m/s)


@dataclass(frozen=True, eq=False)
class SpaceControl:
    """Control of team 0 against team 1 over a grid of cells covering the pitch.

    ``control[row, column]`` is in ``[0, 1]``: ``1`` when team 0 controls the
    cell, ``0`` when team 1 does, ``0.5`` when neither does. Rows run along
    ``y`` and columns along ``x``, in the order of :attr:`y` and :attr:`x`,
    so the array reads like the radar (``x`` to the right, ``y`` down).
    """

    control: np.ndarray  # (rows, columns) float
    pitch: SoccerPitch

    def __post_init__(self) -> None:
        control = self.control
        if not isinstance(control, np.ndarray):
            raise ValueError(
                f"control must be a NumPy array, got {type(control).__name__}; "
                "pass np.asarray(values)"
            )
        if control.ndim != 2 or not control.size:
            raise ValueError(
                f"control must be a non-empty (rows, columns) array, got shape "
                f"{control.shape}"
            )
        if not ((control >= 0) & (control <= 1)).all():
            raise ValueError("control values must be in [0, 1]")

    @property
    def x(self) -> np.ndarray:
        """Pitch ``x`` of each column's cell centres."""
        return _centres(self.control.shape[1], self.pitch.length)

    @property
    def y(self) -> np.ndarray:
        """Pitch ``y`` of each row's cell centres."""
        return _centres(self.control.shape[0], self.pitch.width)


def space_control(
    result: PipelineResult,
    frames: int | slice | None = None,
    cell_size: float = 1.0,
    *,
    model: SpaceModel | str = SpaceModel.NEAREST_PLAYER,
    **options: float,
) -> SpaceControl:
    """Space control of team 0 against team 1 by a model chosen by name.

    Every player with a team and a pitch position counts (players and
    goalkeepers alike); referees and people off the pitch plane do not.
    Distances are in metres and times in seconds whatever the pitch units.
    ``options`` are the chosen model's, each optional:

    ``model="nearest_player"``: the smoothed Voronoi partition. Each cell goes
    to the team whose nearest player is closer, softened across the frontier:
    the control is the sigmoid ``1 / (1 + exp(-(d1 - d0) / smoothing))`` of
    the gap between team 1's and team 0's nearest distances.

    * ``smoothing`` (1.2 m): width of the frontier between the teams;
      ``0`` gives the hard partition (``0.5`` on the frontier).

    ``model="pitch_control"``: Spearman's pitch control (Spearman et al.,
    2017, "Physics-Based Modeling of Pass Probabilities in Soccer"), without
    the ball. Each player keeps running with their velocity (from
    :func:`~tactifoot_vision.analysis.velocities`, read near the selected
    frames only; none counts as standing) for the reaction time, then runs
    straight to the cell at top speed: that is their time to intercept
    ``tti``. They reach the cell by time ``T`` with the probability
    ``1 / (1 + exp(-pi / sqrt(3) / intercept_sigma * (T - tti)))`` and, once
    there, take control at ``control_rate`` per second while the cell is
    free. The control is team 0's share of the cell once it is taken (or
    after 20 s, with one warning a call if over 1 % of a cell is still free). With no ball, every cell is
    contested as if the ball were there from the start, whatever the travel
    time of a pass; all players, goalkeepers too, share one reaction time,
    one top speed and one control rate, reach top speed at once and turn
    without slowing. The defaults are Spearman's and were not tuned on this
    package's data.

    * ``reaction_time`` (0.7 s): time a player keeps their velocity before
      changing course.
    * ``max_speed`` (5.0 m/s): speed of the straight run to the cell.
    * ``intercept_sigma`` (0.45 s): spread of the time to intercept, how
      uncertain an arrival is.
    * ``control_rate`` (4.3 per second): how fast a player who has arrived
      takes control (Spearman's lambda).
    * ``velocity_window`` (0.5 s): the ``window`` of
      :func:`~tactifoot_vision.analysis.velocities` (whose ``max_speed`` stays
      12 m/s).

    Args:
        frames: position in ``result.frames`` (as ``result[i]``, not the video
            frame index), a slice of them, or ``None`` for every frame. Over
            several frames the control is the mean of the frames' controls;
            frames without a positioned player in each team are left out.
        cell_size: side of a cell in metres (pitch units scaled to a
            105 x 68 m pitch). The cell counts along the length and the width
            are rounded so the cells tile the pitch exactly. Both models give
            the same grid.
        model: ``"nearest_player"`` or ``"pitch_control"``.

    Raises ``ValueError`` for an unknown model, an option the model does not
    take, and when no selected frame has a positioned player in each team.
    """
    if cell_size <= 0:
        raise ValueError(f"cell_size must be > 0, got {cell_size}")
    rule = _model(model, options)
    every = range(len(result.frames))
    selected = every[frames] if frames is not None else every
    selected = [selected] if isinstance(selected, int) else selected
    frame_velocities = (
        _velocities_near(result, selected, rule.velocity_window)
        if isinstance(rule, _PitchControl)
        else None
    )
    pitch = result.pitch
    scale = metres_per_unit(pitch)
    columns, rows = (
        max(1, round(metres / cell_size))
        for metres in scale * [pitch.length, pitch.width]
    )
    cells = (
        np.stack(
            np.meshgrid(_centres(columns, pitch.length), _centres(rows, pitch.width)),
            axis=-1,
        )
        * scale
    )  # metres
    total, counted, free = np.zeros((rows, columns)), 0, 0.0
    for position in selected:
        frame = result.frames[position]
        team_ids, xy = frame.team_ids, frame.pitch_xy * scale
        velocity = (
            np.nan_to_num(frame_velocities[position])
            if frame_velocities is not None
            else np.zeros_like(xy)
        )
        positioned = np.isfinite(xy).all(axis=1)
        teams = [positioned & (team_ids == team) for team in (0, 1)]
        if not all(team.any() for team in teams):
            continue
        control, unsettled = rule.control(
            cells, [(xy[team], velocity[team]) for team in teams]
        )
        total, counted, free = total + control, counted + 1, max(free, unsettled)
    if not counted:
        raise ValueError(
            "Space control needs positioned players of both teams 0 and 1 in a "
            f"frame; none in the {len(selected)} frame"
            f"{'' if len(selected) == 1 else 's'} selected. Select frames where "
            "both teams have pitch positions"
        )
    if free >= _UNCONTROLLED:
        logger.warning(
            "Pitch control stopped after %g s with up to %.0f%% of a cell free; "
            "the control is the teams' share of what was taken (control_rate=%g "
            "is low)",
            _LIMIT, 100 * free, options.get("control_rate"),
        )  # fmt: skip
    return SpaceControl(total / counted, pitch)


@dataclass(frozen=True)
class _NearestPlayer:
    """The nearest-player rule's options (see :func:`space_control`)."""

    smoothing: float = 1.2

    def __post_init__(self) -> None:
        if self.smoothing < 0:
            raise ValueError(f"smoothing must be >= 0, got {self.smoothing}")

    def control(self, cells: np.ndarray, teams: list[Team]) -> tuple[np.ndarray, float]:
        """Team 0's control of each cell (``cells``: (rows, columns, 2) metres).

        With the largest share of a cell left free: none.
        """
        nearest = [_nearest(cells, xy) for xy, _ in teams]
        return _control(nearest[1] - nearest[0], self.smoothing), 0.0


@dataclass(frozen=True)
class _PitchControl:
    """The pitch-control model's options (see :func:`space_control`)."""

    reaction_time: float = 0.7
    max_speed: float = 5.0
    intercept_sigma: float = 0.45
    control_rate: float = 4.3
    velocity_window: float = 0.5

    def __post_init__(self) -> None:
        for name in ("reaction_time", "intercept_sigma"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be a finite number >= 0, got {value}")
        for name in ("max_speed", "control_rate", "velocity_window"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a finite number > 0, got {value}")

    def control(self, cells: np.ndarray, teams: list[Team]) -> tuple[np.ndarray, float]:
        """Team 0's control of each cell (``cells``: (rows, columns, 2) metres).

        With the largest share of a cell left free when the integral stopped,
        at least ``_UNCONTROLLED`` only at ``_LIMIT``.

        A player there with probability ``p = sigmoid(slope * (t - arrival))``
        takes control at ``control_rate * p``. That integrates to a softplus,
        so the share still free at ``t`` is a product over the players,
        ``prod((1 + exp(slope * (t - arrival))) ** -(control_rate / slope))``,
        and each team's share is one Gauss-Legendre sum over ``t``.
        """
        # Arrivals sharper than the nodes can tell apart are widened to
        # `finest`, well below the time a player needs to take the cell.
        finest = np.clip(0.1 / self.control_rate, 1e-6, 0.02)
        sigma = max(self.intercept_sigma, finest)
        slope = float(np.pi / np.sqrt(3) / sigma)
        # Above 1e4 the cell is gone as soon as the integral starts.
        power = min(self.control_rate / slope, 1e4)

        # Time is in logits (slope * t) from the cell's first arrival. It starts
        # where that player could arrive: with no ball, earlier times add
        # nothing but the sigmoid's far tail. It ends where that player alone
        # leaves _LEFT of the cell, or at the limit.
        start = slope * _START * sigma
        taken = np.log1p(np.exp(start)) - np.log(_LEFT) / power
        end = min(
            taken + np.log(-np.expm1(-taken)),  # softplus(end) = taken
            start + slope * _LIMIT,
        )
        spacing = slope * max(_SPACING * sigma, 2 * finest)
        nodes, weights = _leggauss(
            max(_MIN_NODES, int(np.ceil((end - start) / spacing)))
        )
        # The start and the end only measure the free share: no weight.
        times = np.r_[start, start + (end - start) * (nodes + 1) / 2, end]
        weights = np.r_[0, weights, 0][:, None]
        windows = np.array_split(
            np.arange(len(times)), int(np.ceil((end - start) / _WINDOW))
        )

        arrivals = np.concatenate([
            self._intercept_times(cells.reshape(-1, 2), *team) for team in teams
        ])  # fmt: skip
        arrivals = (slope * (arrivals - arrivals.min(axis=0))).astype(np.float32)
        arrivals = arrivals.reshape(-1, *cells.shape[:2])
        control, left = np.empty(cells.shape[:2]), 0.0
        for row in range(0, control.shape[0], _BLOCK):
            for column in range(0, control.shape[1], _BLOCK):
                block = np.s_[row : row + _BLOCK, column : column + _BLOCK]
                arrival = arrivals[:, *block].reshape(len(arrivals), -1)
                earliest = arrival.min(axis=1)
                shares, at_start = np.zeros((2, arrival.shape[1])), None
                for window in windows:
                    time = times[window]
                    reach = min(time[-1] + _NEGLIGIBLE, end + _NEGLIGIBLE / 2)
                    near = earliest < max(reach, _NEGLIGIBLE)
                    split = np.count_nonzero(near[: len(teams[0][0])])
                    # Whoever arrived _SURE before the window is there for
                    # certain, which keeps the exponentials in range.
                    sure = np.float32(time[0] - _SURE)
                    late = np.maximum(arrival[near], sure)
                    odds = (
                        np.exp(time - sure).astype(np.float32)[:, None]
                        * np.exp(sure - late)[:, None]
                    )  # (players, times, cells)
                    total = 1 + odds
                    there = np.divide(odds, total, out=odds)
                    hazard = np.log(total, out=total).sum(axis=0)
                    hazard += (late - arrival[near]).sum(axis=0)
                    if at_start is None:
                        at_start = hazard[0]
                    free = np.exp(power * (at_start - hazard).astype(float))
                    share = free * weights[window]
                    for team, players in enumerate((there[:split], there[split:])):
                        shares[team] += (players.sum(axis=0) * share).sum(axis=0)
                    if free[-1].max() < _LEFT / 100:
                        break  # nothing to gain from later windows
                left = max(left, free[-1].max())
                control[block] = (shares[0] / shares.sum(axis=0)).reshape(
                    control[block].shape
                )
        return control, float(left)

    def _intercept_times(
        self, cells: np.ndarray, xy: np.ndarray, velocity: np.ndarray
    ) -> np.ndarray:
        """Each player's time to intercept at each of ``cells`` (N, 2) metres.

        A (players, N) array of seconds.
        """
        cells = cells.astype(np.float32)
        turn = (xy + velocity * self.reaction_time).astype(np.float32)
        distance = np.sqrt(  # several times faster than np.hypot
            (cells[:, 0] - turn[:, 0, None]) ** 2
            + (cells[:, 1] - turn[:, 1, None]) ** 2
        )
        return self.reaction_time + distance / self.max_speed


_MODELS: dict[SpaceModel, type[_NearestPlayer] | type[_PitchControl]] = {
    SpaceModel.NEAREST_PLAYER: _NearestPlayer,
    SpaceModel.PITCH_CONTROL: _PitchControl,
}


def _model(
    name: SpaceModel | str, options: dict[str, float]
) -> _NearestPlayer | _PitchControl:
    """The named model with ``options``."""
    name = SpaceModel.parse(name, "model")
    model = _MODELS[name]
    valid = [field.name for field in fields(model)]
    unknown = sorted(set(options) - set(valid))
    if unknown:
        raise ValueError(
            f"Model {name!r} takes {', '.join(valid)}; got {', '.join(unknown)}"
        )
    return model(**options)


def _centres(n: int, size: float) -> np.ndarray:
    """Centres of ``n`` equal cells tiling ``[0, size]``."""
    return (np.arange(n) + 0.5) * size / n


def _nearest(cells: np.ndarray, players: np.ndarray) -> np.ndarray:
    """Distance from each cell to the nearest of ``players``, one player at a time."""
    nearest = np.full(cells.shape[:2], np.inf)
    for x, y in players:
        np.minimum(nearest, np.hypot(cells[..., 0] - x, cells[..., 1] - y), out=nearest)
    return nearest


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """The logistic sigmoid as tanh, which does not overflow."""
    return 0.5 * (1 + np.tanh(x / 2))


def _control(lead: np.ndarray, smoothing: float) -> np.ndarray:
    """Team 0's control from how much nearer it is (metres), in ``[0, 1]``."""
    if smoothing == 0:
        return 0.5 * (1 + np.sign(lead))
    return _sigmoid(lead / smoothing)
