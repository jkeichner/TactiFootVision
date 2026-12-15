"""The package's homography estimator, called through the package API only: the P rows.

Per clip a ``tv.pitch.HomographyEstimator`` (the package defaults, with the
row's options) reset at the clip's frame rate; per processed frame
``estimator.update(model.predict(frame), frame_size)`` with the ``lines``
model ``tv.load_model("lines", weights)`` on the decoded frame (live, on
the GPU when one is visible; nothing cached). ``causal`` is what ``update``
returns, ``final`` is ``tv.pipeline.smooth_homographies`` with its defaults
(the filter's RTS pass) on a ``PipelineResult`` of the processed frames and
their ``homography_fit``. No code of ``experiments/`` takes part beyond this
adapter, so a run scores the package's code. ``confidence`` is
``exp(-uncertainty_m)`` of a fresh fit, as G's.

Rows of the freeze (``experiments/homography_joint/FREEZE.md``):

* ``P-final``: **the primary row**. The package defaults on the weights trained
  through ``tv.train`` with the declared recipe
  (``<joint>/package_runs/lines-r18s2w640/weights/final.pt``): what a user gets.
* ``P-final-gweights``: diagnostic, the same code on G's weights
  (``<joint>/weights/r18s2w640.pt``, trained by the research script).
* ``P-final-nofilter``: diagnostic, the filter off (``temporal_filter=None``;
  ``final`` = ``causal``).
* ``P-final-t1``: diagnostic, one camera template instead of three.

Development rows (valid only, not for the held-out run): ``P-final-s{2,5}``
process every 2nd / 5th frame as ``Pipeline(stride=k)`` does, with the filter
in physical time; ``-unscaled`` steps it once per processed frame instead.
A frame between two processed ones gets the last processed frame's matrix,
on both tracks.

The rows of the earlier records (``P-lines``, ``P-lines-raw``,
``P-lines-retrain``) are the code of their commits, kept as they are. So
are the frozen rows' records: they were made at ``2fd6084``, before the
guard became the package's behaviour (``GUARD_RULE.md``); run again now,
their ``causal`` track has the guard and their ``final`` track is
unchanged.
"""

from dataclasses import dataclass

import numpy as np

from hbench import paths
from hbench.method import Method, Step, register

JOINT = paths.STORAGE / "joint"
G_WEIGHTS = str(JOINT / "weights" / "r18s2w640.pt")
TV_WEIGHTS = str(JOINT / "package_runs" / "lines-r18s2w640" / "weights" / "final.pt")


@dataclass(frozen=True)
class PackageLinesConfig:
    weights: str
    temporal_filter: bool = (
        True  # False: HomographyEstimator(temporal_filter=None), no RTS
    )
    template_top: int | None = None  # None: the package default (3)
    stride: int = 1  # process every stride-th frame
    physical_time: bool = True  # False: the filter steps once per processed frame
    device: str | None = None  # the package default: the GPU when one is visible
    log_guard: bool = False  # diagnostic: per rejected frame, both matrices and their support (GUARD_LOG)
    log_ref: bool = False  # GUARD_RULE part 4: every processed frame's fit, rejection, prediction, supports (REF_LOG)


class PackageLines(Method):
    needs_frame = True

    def start(self, info) -> None:
        import tactifoot_vision as tv

        super().start(info)
        c = self.config
        self.model = _model(c.weights, c.device)
        options = {} if c.temporal_filter else {"temporal_filter": None}
        if c.template_top is not None:
            options["fit"] = {"template_top": c.template_top}
        self.estimator = tv.pitch.HomographyEstimator(**options)
        self.estimator.reset(
            frame_rate=info.fps / c.stride if c.physical_time else None
        )
        self.processed: list[tuple[int, object, object]] = []  # (index, matrix, fit)
        self.guard_log: list = []
        self.ref_log: list = []
        self.last: Step | None = None

    def step(self, frame, boxes, index) -> Step:
        if index % self.config.stride and self.last is not None:
            return Step(
                self.last.matrix, False, None if self.last.matrix is None else 0.0
            )
        from tactifoot_vision.pipeline.homographies import frame_homography

        k = self.estimator._filter
        rejects = 0 if k is None else k.rejects
        points, matrix = frame_homography(self.model, self.estimator, frame)
        fit = self.estimator.fit
        if self.config.log_guard:
            self._log_guard(index, points, frame, rejects)
        if self.config.log_ref:
            self._log_ref(index, points, frame, rejects)
        self.processed.append((index, matrix, fit))
        if fit.fresh:
            self.last = Step(matrix, True, float(np.exp(-fit.uncertainty_m)))
        else:
            self.last = Step(matrix, False, None if matrix is None else 0.0)
        return self.last

    def _log_guard(self, index, points, frame, rejects_before) -> None:
        """On a frame the filter rejected without a reset: the prediction and the fit, and the share of the frame's points each explains."""
        from tactifoot_vision.pitch import fit as F

        e, k = self.estimator, self.estimator._filter
        if k is None or k.x is None or k.rejects <= rejects_before:
            return  # not a frame the filter rejected without a reset
        size = (frame.shape[1], frame.shape[0])
        ev = F.select_points(points if points is not None else F.LinePoints.empty(), size,
                             min_prob=e.min_prob, per_class=e.per_class)  # fmt: skip
        prediction = k.matrix(k.x)
        own = e.fit.matrix  # standard-pitch metres: the default pitch
        self.guard_log.append((index, _inlier_share(ev, e.fit_config, prediction),
                               _inlier_share(ev, e.fit_config, own), len(ev.pt_class), prediction, own))  # fmt: skip

    def _log_ref(self, index, points, frame, rejects_before) -> None:
        """Every processed frame: the fresh fit (NaN without one), whether the filter rejected it without a reset, and then the prediction and both supports."""
        from tactifoot_vision.pitch import fit as F

        e, k = self.estimator, self.estimator._filter
        nan = np.full((3, 3), np.nan)
        fit = (
            e.fit.matrix if e.fit.fresh else nan
        )  # standard-pitch metres: the default pitch
        rejected = bool(
            e.fit.fresh
            and k is not None
            and k.x is not None
            and k.rejects > rejects_before
        )
        prediction, sp, sf = nan, np.nan, np.nan
        if rejected:
            size = (frame.shape[1], frame.shape[0])
            ev = F.select_points(points if points is not None else F.LinePoints.empty(), size,
                                 min_prob=e.min_prob, per_class=e.per_class)  # fmt: skip
            prediction = k.matrix(k.x)
            sp, sf = (
                _inlier_share(ev, e.fit_config, prediction),
                _inlier_share(ev, e.fit_config, e.fit.matrix),
            )
        self.ref_log.append((index, fit, rejected, prediction, sp, sf))

    def finish(self, steps):
        if self.config.log_guard:
            _write_guard_log(self.name, self.info, self.guard_log)
        if self.config.log_ref:
            out = REF_LOG / self.name / self.info.split
            out.mkdir(parents=True, exist_ok=True)
            log = self.ref_log
            np.savez_compressed(out / f"{self.info.name.replace('/', '__')}.npz",
                                index=np.array([r[0] for r in log], int), fit=np.array([r[1] for r in log]).reshape(-1, 3, 3),
                                rejected=np.array([r[2] for r in log], bool), prediction=np.array([r[3] for r in log]).reshape(-1, 3, 3),
                                share_prediction=np.array([r[4] for r in log]), share_fit=np.array([r[5] for r in log]))  # fmt: skip
        if not self.config.temporal_filter:
            return None
        import supervision as sv

        import tactifoot_vision as tv
        from tactifoot_vision.pipeline.result import FrameResult, PipelineResult

        info, c = self.info, self.config
        empty = sv.Detections.empty()
        frames = []
        for k, (index, matrix, fit) in enumerate(self.processed):
            # without physical time the pass, too, steps once per processed frame
            at = index if c.physical_time else k
            frames.append(FrameResult(index=at, timestamp=at / info.fps, detections=empty, ball=empty,
                                      ball_candidates=empty, homography=matrix, homography_fit=fit))  # fmt: skip
        result = PipelineResult(
            frames=frames,
            fps=info.fps,
            frame_size=(info.width, info.height),
            class_names=[],
        )
        smoothed = [
            f.homography for f in tv.pipeline.smooth_homographies(result).frames
        ]
        out, k = [], -1
        for index in range(len(steps)):
            if k + 1 < len(self.processed) and self.processed[k + 1][0] == index:
                k += 1
            out.append(smoothed[k])
        return out


GUARD_LOG = JOINT / "guard_log"
REF_LOG = JOINT / "ref_log"


def _inlier_share(ev, config, matrix) -> float:
    """Share of the evidence points within ``config.inlier_px`` of their markings under ``matrix`` (as ``fit.inlier_share`` was)."""
    from tactifoot_vision.pitch import fit as F

    if ev.empty():
        return 0.0
    prob = F._Problem(ev, config)
    return float(
        np.mean(prob.distances(F.to_normalised(matrix, prob.t_img)) < config.inlier_px)
    )


def _write_guard_log(row, info, log) -> None:
    out = GUARD_LOG / row / info.split
    out.mkdir(parents=True, exist_ok=True)
    arrays = {
        "index": np.array([r[0] for r in log], int),
        "share_prediction": np.array([r[1] for r in log]),
        "share_fit": np.array([r[2] for r in log]),
        "points": np.array([r[3] for r in log], int),
        "prediction": np.array([r[4] for r in log]).reshape(-1, 3, 3),
        "fit": np.array([r[5] for r in log]).reshape(-1, 3, 3),
    }
    np.savez(out / f"{info.name.replace('/', '__')}.npz", **arrays)


_MODELS: dict = {}


def _model(weights: str, device: str | None):
    import tactifoot_vision as tv

    key = (weights, device)
    if key not in _MODELS:
        _MODELS[key] = tv.load_model("lines", weights, device=device)
    return _MODELS[key]


register("P-final", PackageLines, PackageLinesConfig(TV_WEIGHTS))
register("P-final-gweights", PackageLines, PackageLinesConfig(G_WEIGHTS))
register(
    "P-final-nofilter",
    PackageLines,
    PackageLinesConfig(TV_WEIGHTS, temporal_filter=False),
)
register("P-final-t1", PackageLines, PackageLinesConfig(TV_WEIGHTS, template_top=1))
# The frozen rows again, under their own names: after each change to ``src`` their runs on valid and
# calib-valid must equal the frozen records frame for frame (compare_runs.py ROW ROW-recheck)
for _name, _config in [
    ("P-final", PackageLinesConfig(TV_WEIGHTS)),
    ("P-final-gweights", PackageLinesConfig(G_WEIGHTS)),
    ("P-final-nofilter", PackageLinesConfig(TV_WEIGHTS, temporal_filter=False)),
    ("P-final-t1", PackageLinesConfig(TV_WEIGHTS, template_top=1)),
]:
    register(f"{_name}-recheck", PackageLines, _config)
    register(
        f"{_name}-merge", PackageLines, _config
    )  # the same, after the merge of master
    register(f"{_name}-strict", PackageLines, _config)  # after a tie went to the fit
    register(
        f"{_name}-f6", PackageLines, _config
    )  # after the sixth review's src changes
# The guard rows: their records were made with the guard as a harness subclass (REPORT 13.3); the
# guard is now the package's own behaviour (GUARD_RULE.md), so they equal their plain rows
register("P-final-guard", PackageLines, PackageLinesConfig(TV_WEIGHTS))
register("P-final-gweights-guard", PackageLines, PackageLinesConfig(G_WEIGHTS))
# Rows of the corrected guard's records (GUARD_RULE.md part 2); with the guard removed they equal the plain rows
for _seed in (1, 2):
    register(
        f"P-final-seed{_seed}-g2",
        PackageLines,
        PackageLinesConfig(
            str(
                JOINT
                / "package_runs"
                / f"lines-r18s2w640-seed{_seed}"
                / "weights"
                / "final.pt"
            )
        ),
    )
register("P-final-g2", PackageLines, PackageLinesConfig(TV_WEIGHTS))
register("P-final-gweights-g2", PackageLines, PackageLinesConfig(G_WEIGHTS))
# Diagnostics of the guard (REPORT 15); the guard is not the package's any more (GUARD_RULE.md part 3):
# P-gdiag-* log every frame the filter rejects; P-noguard-* now equal the plain rows
for _tag, _w in (("seed0", TV_WEIGHTS), ("gweights", G_WEIGHTS)):
    register(f"P-gdiag-{_tag}", PackageLines, PackageLinesConfig(_w, log_guard=True))
    register(f"P-noguard-{_tag}", PackageLines, PackageLinesConfig(_w))


# GUARD_RULE part 4: the six sets of weights with every frame logged (the guard reconstructed offline)
def _seed_weights(seed: int) -> str:
    return str(
        JOINT / "package_runs" / f"lines-r18s2w640-seed{seed}" / "weights" / "final.pt"
    )


for _tag, _w in [("seed0", TV_WEIGHTS), ("gweights", G_WEIGHTS)] + [
    (f"seed{_s}", _seed_weights(_s)) for _s in (1, 2, 3, 4)
]:
    register(f"P-ref-{_tag}", PackageLines, PackageLinesConfig(_w, log_ref=True))
for _s in (3, 4):
    register(f"P-final-seed{_s}", PackageLines, PackageLinesConfig(_seed_weights(_s)))
# Development rows, valid only: the declared recipe trained again with seeds 1 and 2 (the training run's variance)
for _seed in (1, 2):
    _weights = str(
        JOINT / "package_runs" / f"lines-r18s2w640-seed{_seed}" / "weights" / "final.pt"
    )
    register(f"P-final-seed{_seed}", PackageLines, PackageLinesConfig(_weights))
    register(f"P-final-seed{_seed}-guard", PackageLines, PackageLinesConfig(_weights))
    register(
        f"P-gdiag-seed{_seed}",
        PackageLines,
        PackageLinesConfig(_weights, log_guard=True),
    )
    register(
        f"P-noguard-seed{_seed}",
        PackageLines,
        PackageLinesConfig(_weights),
    )
    register(f"P-final-seed{_seed}-strict", PackageLines, PackageLinesConfig(_weights))
for _k in (2, 5):
    register(f"P-final-s{_k}", PackageLines, PackageLinesConfig(TV_WEIGHTS, stride=_k))
    register(
        f"P-final-s{_k}-unscaled",
        PackageLines,
        PackageLinesConfig(TV_WEIGHTS, stride=_k, physical_time=False),
    )
