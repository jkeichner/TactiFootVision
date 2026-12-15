"""The P rows' adapter (hbench.methods.package): stride emulation, the filter's time step, the final track's length."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "experiments" / "homography_bench"), str(ROOT / "tests")]

from line_points import line_points  # noqa: E402
from tactifoot_vision.pitch import fit as S  # noqa: E402

SIZE = (1920, 1080)
TRUTH = [
    S._camera(target=(30.0 + 0.3 * k, 34.0, 0.0), focal_px=1600) for k in range(12)
]


class _Perfect:
    def predict(self, frame):
        return line_points(TRUTH[int(frame[0, 0, 0])], SIZE)


def _run(name, monkeypatch):
    from hbench.method import ClipInfo, get
    from hbench.methods import package

    monkeypatch.setattr(package, "_model", lambda weights, device: _Perfect())
    method = get(name)
    method.start(ClipInfo("valid", "synthetic", len(TRUTH), *SIZE, 25.0, inputs=None))
    frames = [np.full((SIZE[1], SIZE[0], 3), k, np.uint8) for k in range(len(TRUTH))]
    steps = [method.step(f, None, k) for k, f in enumerate(frames)]
    return method, steps, method.finish(steps)


def test_every_frame_is_fitted_at_stride_one(monkeypatch):
    method, steps, final = _run("P-final", monkeypatch)
    assert all(s.fresh for s in steps) and len(final) == len(TRUTH)
    assert method.estimator._dt == 1.0


def test_a_stride_holds_the_last_processed_frame_and_scales_time(monkeypatch):
    method, steps, final = _run("P-final-s5", monkeypatch)
    assert [s.fresh for s in steps] == [k % 5 == 0 for k in range(len(TRUTH))]
    assert method.estimator._dt == 5.0
    assert np.array_equal(steps[3].matrix, steps[0].matrix) and final[3] is final[0]
    unscaled, _, _ = _run("P-final-s5-unscaled", monkeypatch)
    assert unscaled.estimator._dt == 1.0


def test_the_nofilter_row_has_no_final_pass(monkeypatch):
    _, _, final = _run("P-final-nofilter", monkeypatch)
    assert final is None


def test_the_guard_rows_are_the_package_default_now():
    """The guard is the package's behaviour (GUARD_RULE.md): the guard rows equal their plain rows."""
    from hbench.methods import package  # noqa: F401  (registers the rows)
    from hbench.runner import get

    for plain in ("P-final", "P-final-gweights", "P-final-seed1", "P-final-seed2"):
        assert get(f"{plain}-guard").config == get(plain).config
