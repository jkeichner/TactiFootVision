"""The shared GPU lock (``agent-state gpu``) and the yield file of the homography hill climb."""

import json
import subprocess
import time

from hjoint.paths import GPU_YIELD

ME = "homography-joint"
CANDIDATES = (
    "homography-joint",
    "homography-ptz",
    "homography-flow",
    "ptz",
    "flow",
    "joint",
)


def state() -> dict:
    out = subprocess.run(
        ["agent-state", "gpu"], capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out)


def foreign_reservation(s: dict | None = None) -> bool:
    """Reserved (or held) by someone other than the three candidates: the owner."""
    s = s or state()
    if s.get("status") == "free":
        return False
    by = str(s.get("by") or "")
    return s.get("status") == "reserved" and not any(c in by for c in CANDIDATES)


def must_yield() -> bool:
    return GPU_YIELD.exists() or foreign_reservation()


def acquire(note: str, poll_s: float = 30.0) -> None:
    """Wait until the yield file is gone and the lock is free, then take it."""
    while True:
        s = state()
        if not GPU_YIELD.exists() and s.get("status") == "free":
            subprocess.run(
                ["agent-state", "gpu", "busy", f"joint: {note}", "--by", ME], check=True
            )
            if state().get("by") == ME:
                return
        time.sleep(poll_s)


def release() -> None:
    s = state()
    if s.get("by") == ME:
        subprocess.run(["agent-state", "gpu", "free"], check=True)
