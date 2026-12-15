"""The cost runs' thread protocol (hbench.threads) survives Ultralytics resetting the pools (no data, no network)."""

import os

import cv2
import pytest

from hbench import costrecord, threads


@pytest.fixture
def pools():
    import torch

    before = (
        torch.get_num_threads(),
        cv2.getNumThreads(),
        os.environ.get("OMP_WAIT_POLICY"),
    )
    yield
    torch.set_num_threads(before[0])
    cv2.setNumThreads(before[1])
    if before[2] is None:
        os.environ.pop("OMP_WAIT_POLICY", None)
    else:
        os.environ["OMP_WAIT_POLICY"] = before[2]


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_apply_undoes_ultralytics_on_both_devices(pools, monkeypatch, device):
    import torch

    monkeypatch.setenv("OMP_WAIT_POLICY", "PASSIVE")
    torch.set_num_threads(8)  # what Ultralytics' select_device does on cpu
    cv2.setNumThreads(0)  # what importing Ultralytics does
    record = threads.apply(device)
    assert record["protocol"] == f"{device}-v2"
    assert (record["torch_intra_op"], record["opencv"]) == (
        threads.THREADS,
        threads.THREADS,
    )
    assert all(
        p["threads"] == 1
        for p in record["pools"]
        if p["api"] in ("openblas", "mkl", "blis")
    )
    assert record["protocol"] in costrecord.PROTOCOLS


def test_check_reports_a_drifted_pool(pools, monkeypatch):
    import torch

    monkeypatch.setenv("OMP_WAIT_POLICY", "PASSIVE")
    threads.apply("gpu")
    if torch.get_num_interop_threads() != 1:
        pytest.skip(
            "torch's inter-op pool was started before this test (set once per process)"
        )
    threads.check("gpu")
    torch.set_num_threads(8)
    with pytest.raises(SystemExit, match="torch_intra_op 8"):
        threads.check("gpu")


def test_drift_names_a_missing_environment():
    state = {"torch_intra_op": 4, "torch_inter_op": 1, "opencv": 4, "omp_wait_policy": None,
             "pools": [{"api": "openblas", "threads": 16, "library": "libopenblas.so"}]}  # fmt: skip
    problems = threads.drift("gpu", state)
    assert any("prepare_env" in p for p in problems)
    assert any("libopenblas.so at 16" in p for p in problems)


def test_prepare_env_sets_the_pools_environment(monkeypatch):
    for var in (
        "CUDA_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_WAIT_POLICY",
    ):
        monkeypatch.delenv(var, raising=False)
    threads.prepare_env("gpu")
    assert (
        os.environ["OMP_NUM_THREADS"] == "4"
        and os.environ["OPENBLAS_NUM_THREADS"] == "1"
    )
    assert (
        os.environ["OMP_WAIT_POLICY"] == "PASSIVE"
        and "CUDA_VISIBLE_DEVICES" not in os.environ
    )
    threads.prepare_env("cpu")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_cpu_seconds_counts_this_process():
    start = threads.cpu_seconds()
    sum(i * i for i in range(300_000))
    assert threads.cpu_seconds() > start
