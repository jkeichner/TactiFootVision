"""Evidence for the solver: from human line labels (the oracle) or from the line network."""

import numpy as np

from hjoint import classes as C
from hjoint.solver import Evidence


def add_labels(ev: Evidence, lines: dict[str, np.ndarray]) -> Evidence:
    """Human line labels ({class: (P, 2) fractions of the frame}) as line and circle points, one weight per point."""
    w, h = ev.size
    cls, pts = [], []
    for name, points in lines.items():
        if name not in C.INDEX or len(points) == 0:
            continue
        pts.append(np.asarray(points, float) * (w, h))
        cls.append(np.full(len(points), C.INDEX[name]))
    if pts:
        ev.pt_xy = np.vstack(pts)
        ev.pt_class = np.concatenate(cls)
        ev.pt_weight = np.ones(len(ev.pt_class))
    return ev


def add_points(
    ev: Evidence,
    cls: np.ndarray,
    xy: np.ndarray,
    prob: np.ndarray,
    *,
    min_prob: float = 0.3,
    per_class: int = 24,
) -> Evidence:
    """The line network's points of each class, weighted by their probability.

    At most ``per_class`` points per class, evenly spaced along the class's
    longer image axis, so a long line does not cost more than it informs.
    """
    keep = prob >= min_prob
    cls, xy, prob = (
        cls[keep],
        np.asarray(xy[keep], float),
        np.asarray(prob[keep], float),
    )
    take = []
    for c in np.unique(cls):
        idx = np.flatnonzero(cls == c)
        if len(idx) > per_class:
            spread = np.ptp(xy[idx], axis=0)
            order = idx[np.argsort(xy[idx, int(spread[1] > spread[0])])]
            idx = order[np.linspace(0, len(order) - 1, per_class).round().astype(int)]
        take.append(idx)
    take = np.concatenate(take) if take else np.zeros(0, int)
    ev.pt_class = cls[take].astype(int)
    ev.pt_xy = xy[take]
    ev.pt_weight = prob[take]
    return ev
