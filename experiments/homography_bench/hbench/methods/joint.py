"""Approach C (``experiments/homography_joint``): line points from a network and one joint fit, B0's smoother on ``final``.

Per frame: the line points (the line network's, cached in scoring runs and
computed on the frame in a live run; or the human labels for the oracle row)
go to ``hjoint.solver.solve`` with the previous matrix as a start. A frame
without a valid fit holds the last matrix for up to ``max_age`` frames (as
B0), flagged not fresh. After the template search ran and found nothing it
is skipped for 1, 2, 4, ... up to ``backoff_max`` frames. Each step runs BLAS
on one thread (the solver's systems are 8 x 8), the limit lifted on return.

Earlier configurations (J-, L-, D-, E-, F-) were scored with the code of
their commits (``REPORT_round*.md``); their result files stay, their
registrations are gone with the parts G removed.
"""

import sys
from dataclasses import dataclass, field, replace

import numpy as np

from hbench import data, paths
from hbench.method import Method, Step, register
from hbench.smooth import smooth

sys.path.insert(0, str(paths.BENCH.parent / "homography_joint"))

from hjoint import evidence as E  # noqa: E402
from hjoint.solver import Evidence, SolverConfig, solve  # noqa: E402


@dataclass(frozen=True)
class JointConfig:
    lines: str = "net"  # "net" (the line network) or "oracle" (human labels)
    net_tag: str = "r18s2w640"  # cached points <joint>/cache/<tag>, weights <joint>/weights/<tag>.pt
    min_prob: float = 0.3  # line points kept from the network
    per_class: int = 24  # at most this many points of a class, spread along it
    max_age: int | None = 50
    backoff_max: int = (
        32  # the template search skipped for up to this many frames after it failed
    )
    solver: SolverConfig = field(default_factory=SolverConfig)
    smooth_final: bool = True
    # the package's temporal filter (tactifoot_vision.pitch.FilterConfig): causal = filtered,
    # final = its RTS pass (instead of the baseline smoother); None = off
    kalman: object = None
    # a frame refused with the previous matrix as a start is solved again without it
    retry_without_previous: bool = False
    retry_max_uncertainty_m: float | None = None  # None: any fit the solver accepts


class Joint(Method):
    def __init__(self, config: JointConfig) -> None:
        super().__init__(config)
        # a live run (outside the cached scoring runs) needs the frame for the line network
        self.needs_frame = config.lines == "net"
        from threadpoolctl import ThreadpoolController

        self._blas = ThreadpoolController()

    def start(self, info) -> None:
        super().start(info)
        self.last = None
        self.age = 0
        self.score = 0.0
        self.skip_until, self.wait = -1, 1
        self.labels = None
        self.kf, self.raw = None, []
        if self.config.kalman is not None:
            from tactifoot_vision.pitch import HomographyFilter

            self.kf = HomographyFilter((info.width, info.height), self.config.kalman)
        if self.config.lines == "oracle":
            if info.split in paths.GSR_SPLITS:
                if (
                    "+" in info.name
                ):  # a C5 cut: the first clip's tail, then the second clip
                    from hbench import frozen

                    first, second = info.name.split("+")
                    a = data.read_gsr(info.split, first).lines[-frozen.CUT_TAIL :]
                    self.labels = a + data.read_gsr(info.split, second).lines
                else:
                    self.labels = data.read_gsr(info.split, info.name).lines
            else:
                self.labels = [_calib_labels(info.split)[info.name]]
        elif not info.inputs.live:
            self.cached = _cached_points(self.config.net_tag, info)

    def evidence(self, frame, index) -> Evidence:
        info, c = self.info, self.config
        ev = Evidence((info.width, info.height))
        if c.lines == "oracle":
            return E.add_labels(ev, self.labels[index])
        pts = (
            _line_model(c.net_tag).points([frame])[0]
            if info.inputs.live
            else self.cached(index)
        )
        return E.add_points(
            ev, pts.cls, pts.xy, pts.prob, min_prob=c.min_prob, per_class=c.per_class
        )

    def step(self, frame, boxes, index) -> Step:
        with self._blas.limit(limits=1, user_api="blas"):
            s = self._step(frame, index)
        if self.kf is None:
            return s
        self.raw.append(s.matrix)
        out = self.kf.step(s.matrix if s.fresh else None)
        if out is None:  # the filter has no state: the frame's own (held) matrix
            return s
        return Step(out, s.fresh, s.confidence)

    def _step(self, frame, index) -> Step:
        c = self.config
        templates = c.backoff_max == 0 or index >= self.skip_until
        ev = self.evidence(frame, index)
        fit = solve(ev, c.solver, previous=self.last, templates=templates)
        if c.retry_without_previous and fit.matrix is None and self.last is not None:
            # refused with the previous matrix as a start (a cut): solve the frame on its own,
            # and take that fit only when it is well determined
            alone = solve(ev, c.solver, previous=None, templates=templates)
            if c.retry_max_uncertainty_m is None or (
                alone.matrix is not None
                and alone.uncertainty_m <= c.retry_max_uncertainty_m
            ):
                fit = alone
            elif alone.tried_templates:
                fit.tried_templates = True
        if fit.matrix is not None:
            self.last, self.age, self.wait = fit.matrix, 0, 1
            self.score = float(
                np.exp(-fit.uncertainty_m)
            )  # a score, not a calibrated probability
            return Step(fit.matrix.copy(), True, self.score)
        if c.backoff_max and fit.tried_templates:
            self.skip_until = index + self.wait
            self.wait = min(2 * self.wait, c.backoff_max)
        if self.last is not None:
            self.age += 1
            if c.max_age is not None and self.age > c.max_age:
                self.last = None
        return Step(
            None if self.last is None else self.last.copy(),
            False,
            0.0 if self.last is not None else None,
        )

    def finish(self, steps):
        if self.kf is not None:
            if len(self.raw) == 1:
                return [self.raw[0]]
            smoothed = self.kf.smoothed()
            return [
                m if m is not None else r
                for m, r in zip(smoothed, self.raw, strict=True)
            ]
        if not self.config.smooth_final:
            return None
        info = self.info
        return smooth([s.matrix for s in steps], info.fps, (info.width, info.height))


_CALIB: dict[str, dict] = {}
_MODELS: dict = {}
_POINTS: dict = {}


def _calib_position(split: str) -> dict[str, int]:
    key = ("position", split)
    if key not in _CALIB:
        _CALIB[key] = {n: i for i, n in enumerate(data.calib_names(split))}
    return _CALIB[key]


def _line_model(tag: str):
    """The line network, loaded once per process (on the GPU when there is one)."""
    if tag not in _MODELS:
        import torch
        from hjoint.infer import LineModel
        from hjoint.paths import WEIGHTS

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _MODELS[tag] = LineModel(WEIGHTS / f"{tag}.pt", device)
    return _MODELS[tag]


def _check_manifest(tag: str, folder) -> None:
    """The cached points must be what the live run gives (once per process).

    The weights' hash, the decoding (threshold, bin, decoder version), batch 1
    and float32 probabilities, as ``LineModel`` decodes live. Caches written
    before the manifest held ``bin`` and ``decoder_version`` (r34a, the round-2
    networks) were written by decoder version 1 with the default bin: an
    absent field is read as that.
    """
    import json

    from hjoint.paths import WEIGHTS

    from hbench.cache import sha256

    key = ("manifest", str(folder))
    if key in _POINTS:
        return
    from hjoint.infer import DECODER_VERSION, THRESHOLD, default_bin

    record = json.loads((folder / "manifest.json").read_text())
    if record["sha256"] != sha256(WEIGHTS / f"{tag}.pt"):
        raise SystemExit(f"{folder} was cached from other weights than {tag}.pt")
    import torch

    spec = torch.load(
        WEIGHTS / f"{tag}.pt", map_location="cpu", weights_only=False
    ).get("spec", {})
    expected = {"threshold": THRESHOLD, "bin": default_bin(spec.get("stride", 2)), "decoder_version": DECODER_VERSION,
                "batch": 1, "prob_dtype": "float32"}  # fmt: skip
    found = {"bin": default_bin(spec.get("stride", 2)), "decoder_version": 1} | record
    wrong = {k: (found.get(k), v) for k, v in expected.items() if found.get(k) != v}
    if wrong:
        raise SystemExit(
            f"{folder} was cached with other settings than the live run: {wrong}"
        )
    _POINTS[key] = True


def _cached_points(tag: str, info):
    """``index -> LinePoints`` from the cache of ``tag`` (a C5 cut: the first clip's tail, then the second clip)."""
    from hjoint.paths import JOINT
    from hjoint.points import LinePoints

    folder = JOINT / "cache" / tag / info.split
    _check_manifest(tag, folder)

    def read(unit):
        key = (str(folder), unit)
        if (
            key not in _POINTS
        ):  # once per process: SN-Calib reads one file for all its images
            with np.load(folder / f"{unit}.npz") as f:
                _POINTS[key] = {k: f[k] for k in f.files}
        return _POINTS[key]

    if info.split in paths.GSR_SPLITS:
        if "+" in info.name:
            from hbench import frozen

            first, second = info.name.split("+")
            a, b = read(first), read(second)
            n_a = len(a["offsets"]) - 1
            start = a["offsets"][n_a - frozen.CUT_TAIL]
            parts = [
                (
                    a["offsets"][n_a - frozen.CUT_TAIL :] - start,
                    {k: a[k][start:] for k in ("cls", "xy", "prob")},
                ),
                (b["offsets"], b),
            ]
            offsets = np.concatenate([parts[0][0][:-1], parts[1][0] + parts[0][0][-1]])
            arrays = {
                k: np.concatenate([parts[0][1][k], b[k]]) for k in ("cls", "xy", "prob")
            }
        else:
            d = read(info.name)
            offsets, arrays = d["offsets"], d
        base = 0
    else:
        d = read("images")
        offsets, arrays = d["offsets"], d
        base = _calib_position(info.split)[info.name]

    def get(index):
        lo, hi = offsets[base + index], offsets[base + index + 1]
        return LinePoints(arrays["cls"][lo:hi].astype(np.int64), arrays["xy"][lo:hi].astype(float),
                          arrays["prob"][lo:hi].astype(float))  # fmt: skip

    return get


def _calib_labels(split: str) -> dict:
    if split not in _CALIB:
        _CALIB[split] = {im.name: im.lines for im in data.read_calib(split)}
    return _CALIB[split]


# The oracle: the human line labels as the evidence (the idea's ceiling).
register("J-oracle-lines", Joint, JointConfig(lines="oracle"))

# G: F-r18s2w640 without the parts the valid data showed to do nothing (the symmetric fit, the turn,
# its hint and vote, and with them the keypoint and numeric-Jacobian paths): it must reproduce
# F-r18s2w640-nosym. G-t1 is the diagnostic row of the held-out run (one template, not three).
G_R18S2W640 = JointConfig(
    lines="net", net_tag="r18s2w640", solver=SolverConfig(template_top=3)
)
register("G-r18s2w640", Joint, G_R18S2W640)
register(
    "G-r18s2w640-t1", Joint, replace(G_R18S2W640, solver=SolverConfig(template_top=1))
)


# The temporal filter on G (KF_RULE.md): the control's grid, chosen by the rule on all 58 clips.
def _kalman(accel_m: float, meas_m: float):
    from tactifoot_vision.pitch import FilterConfig

    return replace(G_R18S2W640, kalman=FilterConfig(accel_m=accel_m, meas_m=meas_m))


for _q in (0.02, 0.05, 0.15):
    for _r in (0.3, 1.0):
        register(f"G-kf-q{_q:g}-r{_r:g}", Joint, _kalman(_q, _r))


# The cut rule (the first second after a cut): refused with the previous matrix, solve without it.
register("G-retry", Joint, replace(G_R18S2W640, retry_without_previous=True))
register(
    "G-kf-q0.15-r0.3-retry",
    Joint,
    replace(_kalman(0.15, 0.3), retry_without_previous=True),
)
# the same, the fit on its own taken only when well determined (uncertainty at most 1 m, half the limit)
register(
    "G-retry1",
    Joint,
    replace(G_R18S2W640, retry_without_previous=True, retry_max_uncertainty_m=1.0),
)
register(
    "G-kf-q0.15-r0.3-retry1",
    Joint,
    replace(
        _kalman(0.15, 0.3), retry_without_previous=True, retry_max_uncertainty_m=1.0
    ),
)

# The declared configuration (ADR 0005): G, the cut restart (G-retry1) and the temporal filter at the
# setting KF_RULE.md chose on all 58 clips (accel 0.15 m/frame², measurement 0.3 m); causal = the
# filter, final = its RTS pass. The package's defaults are this; P-lines runs them live.
GK_R18S2W640 = replace(
    _kalman(0.15, 0.3), retry_without_previous=True, retry_max_uncertainty_m=1.0
)
register("GK-r18s2w640", Joint, GK_R18S2W640)
