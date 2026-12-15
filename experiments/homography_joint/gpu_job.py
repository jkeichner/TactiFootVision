"""Run a GPU command under the shared lock, yielding when asked: ``gpu_job.py NOTE -- CMD ...``.

Takes the lock (waiting for it and for ``GPU_YIELD`` to clear), runs the
command, frees the lock when it ends (also on failure). Exit code 3 from the
command means "yielded at a checkpoint": wait and run it again (it resumes).
Every run's wall time goes to ``<joint>/gpu_ledger.jsonl``.
"""

import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hjoint import gpu  # noqa: E402
from hjoint.paths import JOINT  # noqa: E402


def main() -> None:
    note = sys.argv[1]
    cmd = sys.argv[sys.argv.index("--") + 1 :]
    while True:
        gpu.acquire(note)
        started = time.time()
        try:
            code = subprocess.run(cmd).returncode
        finally:
            gpu.release()
            with open(JOINT / "gpu_ledger.jsonl", "a") as f:
                f.write(json.dumps({"note": note, "cmd": cmd, "start": datetime.fromtimestamp(started, UTC).isoformat(timespec="seconds"),
                                    "wall_s": round(time.time() - started, 1)}) + "\n")  # fmt: skip
        if code != 3:
            sys.exit(code)
        time.sleep(60)


if __name__ == "__main__":
    main()
