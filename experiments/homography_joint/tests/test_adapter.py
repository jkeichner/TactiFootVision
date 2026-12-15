"""The benchmark adapter's per-clip state: hold, back-off, BLAS limit, cache manifest."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2] / "homography_bench"),
]

from hjoint import solver as S  # noqa: E402
from hjoint import synthetic as syn  # noqa: E402


def _method(**kw):
    from hbench.method import ClipInfo
    from hbench.methods.joint import Joint, JointConfig

    class Live:  # a live run: no cache is read at the clip's start
        live = True

    method = Joint(JointConfig(lines="net", **kw))
    method.start(ClipInfo("valid", "synthetic", 100, 1920, 1080, 25.0, inputs=Live()))
    method.evidence = lambda frame, index: S.Evidence((1920, 1080))
    return method


def test_blas_runs_on_one_thread_inside_a_step_only(monkeypatch):
    from threadpoolctl import threadpool_info

    from hbench.methods import joint

    seen = []

    def fake(*a, **k):
        seen.append(
            [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]
        )
        return S.Fit(None)

    monkeypatch.setattr(joint, "solve", fake)
    before = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]
    _method().step(None, np.zeros((0, 4)), 0)
    assert seen and all(n == 1 for n in seen[0])
    assert [
        p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"
    ] == before


def test_backoff_skips_the_template_search_after_it_failed(monkeypatch):
    from hbench.methods import joint

    calls = []

    def fake(ev, config, previous=None, templates=True):
        calls.append(templates)
        return S.Fit(None, tried_templates=templates)

    monkeypatch.setattr(joint, "solve", fake)
    method = _method(backoff_max=4)
    for i in range(12):
        method.step(None, np.zeros((0, 4)), i)
    # tried at 0, then after waits of 1, 2, 4, 4 frames: 0, 1, 3, 7, 11
    assert [i for i, t in enumerate(calls) if t] == [0, 1, 3, 7, 11]


def test_matrix_is_held_for_max_age_frames_then_dropped(monkeypatch):
    from hbench.methods import joint

    monkeypatch.setattr(joint, "solve", lambda *a, **k: S.Fit(None))
    method = _method(max_age=2)
    method.last = syn.camera()
    steps = [method.step(None, np.zeros((0, 4)), i) for i in range(4)]
    assert [s.matrix is not None for s in steps] == [True, True, False, False]
    assert not any(s.fresh for s in steps)


def test_cache_manifest_must_match_the_live_decoding(tmp_path, monkeypatch):
    import json

    import torch

    import hjoint.paths
    from hbench.cache import sha256
    from hbench.methods import joint

    torch.save(
        {"spec": {"backbone": "resnet18", "stride": 2, "width": 640}},
        tmp_path / "net.pt",
    )
    monkeypatch.setattr(hjoint.paths, "WEIGHTS", tmp_path)
    good = {
        "sha256": sha256(tmp_path / "net.pt"),
        "threshold": 0.2,
        "batch": 1,
        "prob_dtype": "float32",
    }
    for name, record, ok in (
        (
            "old",
            good,
            True,
        ),  # written before bin and decoder_version were recorded: read as version 1
        ("full", good | {"bin": 3, "decoder_version": 1}, True),
        ("batch8", good | {"batch": 8}, False),
        ("bin2", good | {"bin": 2}, False),
        ("v2", good | {"decoder_version": 2}, False),
    ):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "manifest.json").write_text(json.dumps(record))
        if ok:
            joint._check_manifest("net", folder)
        else:
            with pytest.raises(SystemExit):
                joint._check_manifest("net", folder)
