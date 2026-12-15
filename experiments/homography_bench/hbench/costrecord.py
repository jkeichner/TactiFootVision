"""What makes a cost record acceptable: the thread protocol it was measured under, its load check, a manual acceptance.

Shared by ``cost.py`` (writes), ``accept_cost.py`` (accepts by hand) and
``compare.py`` (reads).
"""

from datetime import UTC, datetime

MAX_LOAD = (
    3.0  # background 1-minute load average above which a cost run is not accepted
)

# The thread settings a cost run uses, by name; records without a ``threads``
# field were measured by the first cost.py (``<device>-v1``).
PROTOCOLS = {
    "gpu-v1": (
        "the first gpu protocol: no CPU pool capped, so a method's CPU work may use every core "
        "(a flow record shows torch 8, OpenCV 16, BLAS 16, about 16 cores busy); superseded by gpu-v2"
    ),
    "gpu-v2": (
        "the networks on the GPU, every CPU pool capped as in cpu-v2 (torch 4 and inter-op 1, OpenCV 4, "
        "BLAS 1, passive OpenMP; set again after the warm-up and before each run, checked after each run)"
    ),
    "cpu-v1": (
        "the first cost.py: env OMP/MKL/OpenBLAS 4, torch 4 and OpenCV 4 set before the network loads, "
        "then reset by Ultralytics (torch intra-op 8 = min(8, cores - 1) at its first CPU predict, "
        "OpenCV 1 at its import); BLAS pools 4, torch inter-op 16, OpenMP spinning when idle. "
        "About 7 cores busy, not 4"
    ),
    "cpu-v2": (
        "torch intra-op 4 and inter-op 1, OpenCV 4, every BLAS pool 1, OMP_WAIT_POLICY=PASSIVE; "
        "set again after the warm-up and before each run, checked after each run"
    ),
}


CURRENT = {"cpu-v2", "gpu-v2"}  # what cost.py measures now; the rest is history


def protocol(record: dict) -> str:
    threads = record.get("threads")
    if isinstance(threads, dict) and threads.get("protocol"):
        return threads["protocol"]
    return f"{record.get('device', 'cpu')}-v1"


def acceptance(record: dict) -> dict | None:
    """The record's manual acceptance, when complete: who accepted it, why and when."""
    a = record.get("acceptance")
    if isinstance(a, dict) and all(
        str(a.get(k, "")).strip() for k in ("by", "reason", "at")
    ):
        return a
    return None


def accept(record: dict, by: str, reason: str) -> dict:
    """``record`` with a manual acceptance (the load check is then not applied)."""
    if not by.strip() or not reason.strip():
        raise ValueError("a manual acceptance needs who accepted it and why")
    return record | {
        "acceptance": {
            "by": by,
            "reason": reason,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    }


def load_problem(record: dict) -> str | None:
    """Why the record's load check fails, or None when it passes.

    The background load is the 1-minute load average before the run, and in
    each run minus the CPU the run itself used (process CPU time over wall
    time, children included: ``own_cpu_threads``). A record of an older
    cost.py subtracted a nominal thread count instead (4 on cpu, 1 on gpu),
    which is smaller than what the cpu path really keeps busy, so its check
    can only fail too often, never pass wrongly: it is used as it is.
    """
    summary = record["summary"]
    load = summary.get("max_background_load_1min")
    if load is None:
        return "load average not recorded (re-run cost.py)"
    if load <= MAX_LOAD:
        return None
    if "own_threads_source" not in summary:
        return (
            f"background load {load:.1f} > {MAX_LOAD:g} by the nominal own_threads of an older cost.py "
            "(it undercounts the run's own threads); re-run cost.py, or accept by hand with "
            "accept_cost.py when the machine was idle"
        )
    return f"measured at a background load of {load:.1f} > {MAX_LOAD:g} (not accepted; re-run on a quiet machine)"


def status(record: dict | None) -> tuple[dict | None, str | None]:
    """``(summary, None)`` for an accepted cost run, ``(None, why)`` otherwise."""
    if record is None:
        return None, "not measured (run cost.py)"
    if acceptance(record):
        return record["summary"], None
    problem = load_problem(record)
    return (None, problem) if problem else (record["summary"], None)


def same_protocol(base: dict | None, cand: dict | None) -> str | None:
    """Why two cost records cannot be compared, or None."""
    if base is None or cand is None:
        return None
    pb, pc = protocol(base), protocol(cand)
    if pb == pc:
        return None
    # remeasure whichever side is on a superseded protocol
    redo = (
        f"measure the baseline under {pc}"
        if pc in CURRENT
        else f"remeasure the candidate under {pb}"
    )
    return (
        f"incomparable: the candidate was measured under {pc}, the baseline under {pb}; "
        f"{redo} (a manual acceptance does not bridge protocols)"
    )
