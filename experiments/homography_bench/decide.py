"""The choices METRICS.md leaves to the baseline, computed from B0's valid scores: ``results/DECISIONS.json``.

* p90 minimum effect: 10% of B0's A3 p90 (``final``, GSR valid).
* Jitter headline: D1b replaces D1 when GSR's own camera D1b (p95) is at
  least half of B0's D1 (p95, ``final``).
* Fixed guardrail limits B0 misses (C3 at most 0.5%; cost ``gpu`` at most
  40 ms per frame and 6 GB) become "not worse than B0".
Run once, after B0 is scored on GSR valid and its cost measured; the file is
then frozen for every candidate.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hbench import compare, paths, scoring  # noqa: E402


def main() -> None:
    if compare.DECISIONS.exists():
        raise SystemExit(f"{compare.DECISIONS} exists: the decisions are frozen")
    b0 = json.loads((scoring.score_dir("B0", "valid") / "metrics.json").read_text())
    agg = b0["tracks"]["final"]["aggregate"]
    camera_d1b = b0["gsr_camera_D1b"]["p95"]
    b0_d1 = agg["D1_p95"]["value"]
    decisions = {
        "p90_min_effect_m": 0.1 * agg["A3_p90"]["value"],
        "jitter_headline": "D1b" if camera_d1b >= 0.5 * b0_d1 else "D1",
        "jitter_rule": {
            "gsr_camera_D1b_p95": camera_d1b,
            "B0_D1_p95": b0_d1,
            "B0_D1b_p95": agg["D1b_p95"]["value"],
        },
        "C3_limit": "at most 0.5%"
        if agg["C3_beyond_horizon"]["value"] <= 0.005
        else "not worse than B0",
        "C3_B0": agg["C3_beyond_horizon"]["value"],
    }
    cost = paths.TABLES / "B0" / "cost_gpu.json"
    if cost.exists():
        s = json.loads(cost.read_text())["summary"]
        decisions["gpu_ms_limit"] = 40.0 if s["p50"] <= 40.0 else s["p50"]
        decisions["vram_gb_limit"] = 6.0 if s["vram_gb"] <= 6.0 else s["vram_gb"]
        decisions["B0_cost_gpu"] = {"p50": s["p50"], "vram_gb": s["vram_gb"]}
    compare.DECISIONS.write_text(json.dumps(decisions, indent=1) + "\n")
    print(json.dumps(decisions, indent=1))


if __name__ == "__main__":
    main()
