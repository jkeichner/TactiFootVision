"""Side-by-side numbers of approach C's rows: ``ablation.py METHOD ...`` prints a markdown table (final track).

GSR valid: AUC5, p90 (failed = 10 m), line accuracy@5 on key frames, D1b
p95, valid share, gross errors. SN-Calib valid: line accuracy@5 (mean of
views and per view), worst view @10, availability.
"""

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "homography_bench" / "results"
GSR = (("A2_auc5", "AUC5"), ("A3_p90", "p90 m"), ("B1_acc@5", "GSR acc@5"), ("D1b_p95", "D1b p95 m"),
       ("C1c_valid", "valid"), ("C2_gross", "gross"))  # fmt: skip


def row(method: str) -> list[str]:
    out = [method]
    g = RESULTS / method / "valid" / "metrics.json"
    if g.exists():
        agg = json.loads(g.read_text())["tracks"]["final"]["aggregate"]
        out += [f"{agg[k]['value']:.3f}" for k, _ in GSR]
    else:
        out += ["–"] * len(GSR)
    c = RESULTS / method / "calib-valid" / "metrics.json"
    if c.exists():
        t = json.loads(c.read_text())["tracks"]["final"]
        h5, h10 = t["H1_B1"]["5"], t["H1_B1"]["10"]
        out += [f"{h5['mean']['value']:.3f}"] + [
            f"{h5['views'][v]['value']:.3f}" for v in ("4", "5-6", "7+")
        ]
        out += [f"{h10['worst']['value']:.3f}", f"{t['C1_availability']:.3f}"]
    else:
        out += ["–"] * 6
    return out


def main() -> None:
    head = [
        "method",
        *(n for _, n in GSR),
        "SN acc@5",
        "view 4",
        "view 5-6",
        "view 7+",
        "worst @10",
        "SN avail.",
    ]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for m in sys.argv[1:]:
        print("| " + " | ".join(row(m)) + " |")


if __name__ == "__main__":
    main()
