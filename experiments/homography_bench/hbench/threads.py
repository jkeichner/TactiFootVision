"""The thread protocol of a cost run: the CPU pools capped so that at most 4 threads are at work.

``cpu-v2`` and ``gpu-v2`` cap the CPU pools the same way: torch intra-op 4
and inter-op 1, OpenCV 4, every BLAS pool 1, OpenMP threads that sleep when
idle. ``gpu-v2`` differs only in that the networks run on the GPU. The caps
have to be set again after the first network call, because Ultralytics
resets them (its first CPU predict sets torch to min(8, cores - 1) threads,
its import sets OpenCV to 1).

A cost script, ``cost.py`` or a candidate's wrapper, calls:

1. ``prepare_env(device)`` before numpy, scipy, cv2 or torch are imported;
2. ``apply(device)`` after the warm-up and before every measured run: it
   sets the caps and returns the record's ``threads`` field;
3. ``check(device)`` after every run: it raises if a pool drifted;
4. ``cpu_seconds()`` around each run, for the run's own CPU use.

This module imports nothing heavy at load time, so step 1 can run first.
"""

import os

THREADS = 4
PROTOCOL = {"cpu": "cpu-v2", "gpu": "gpu-v2"}


def prepare_env(device: str) -> None:
    """Environment the pools read when they load: call before numpy, scipy, cv2 and torch are imported."""
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"


def apply(device: str) -> dict:
    """Set the caps of ``device``'s protocol; returns the record's ``threads`` field (protocol and pools)."""
    import cv2
    import torch
    from threadpoolctl import threadpool_limits

    if device not in PROTOCOL:
        raise ValueError(f"device must be one of {sorted(PROTOCOL)}, got {device!r}")
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except (
            RuntimeError
        ):  # only possible before any inter-op work; check() reports it
            pass
    torch.set_num_threads(THREADS)
    cv2.setNumThreads(THREADS)
    threadpool_limits(limits=1, user_api="blas")
    return {"protocol": PROTOCOL[device], **state()}


def state() -> dict:
    """The pools as they are: torch intra- and inter-op, OpenCV, OpenMP's wait policy, threadpoolctl's pools."""
    from pathlib import Path

    import cv2
    import torch
    from threadpoolctl import threadpool_info

    return {
        "torch_intra_op": torch.get_num_threads(),
        "torch_inter_op": torch.get_num_interop_threads(),
        "opencv": cv2.getNumThreads(),
        "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY"),
        "pools": [
            {
                "api": p["internal_api"],
                "threads": p["num_threads"],
                "library": Path(p["filepath"]).name,
            }
            for p in threadpool_info()
        ],
    }


def drift(device: str, current: dict | None = None) -> list[str]:
    """How the pools differ from ``device``'s protocol (empty when they match)."""
    s = current or state()
    problems = []
    for key, want in (
        ("torch_intra_op", THREADS),
        ("torch_inter_op", 1),
        ("opencv", THREADS),
    ):
        if s[key] != want:
            problems.append(f"{key} {s[key]} (protocol {want})")
    if s["omp_wait_policy"] != "PASSIVE":
        problems.append(
            "OMP_WAIT_POLICY not PASSIVE (prepare_env was not called before the imports)"
        )
    problems += [
        f"{p['api']} pool {p['library']} at {p['threads']} threads (protocol 1)"
        for p in s["pools"]
        if p["api"] in ("openblas", "mkl", "blis") and p["threads"] != 1
    ]
    return problems


def check(device: str) -> dict:
    """The current pools; raises when they drifted from ``device``'s protocol during a run."""
    current = state()
    problems = drift(device, current)
    if problems:
        raise SystemExit(
            f"the {PROTOCOL[device]} thread caps drifted: {'; '.join(problems)}"
        )
    return current


def cpu_seconds() -> float:
    """CPU time of this process and its children so far."""
    import resource

    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime
