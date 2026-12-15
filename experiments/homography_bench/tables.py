"""Side-by-side table of several methods' scores: ``tables.py --methods B0 B0-kp B0-default A8 [--held-out]``.

Writes ``results/table_valid.md`` (or ``table_heldout.md``): the headline
numbers and every guardrail metric, ``final`` and ``causal``, on GSR and
SN-Calib.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hbench import paths, scoring  # noqa: E402
from hbench.report import cell, fmt  # noqa: E402

GSR_ROWS = (
    ("A2_auc5", "1 AUC5 (A2) ↑"),
    ("A3_p90", "2 p90, failed = 10 m (A3), m ↓"),
    ("B1_acc@5", "3a Line acc@5, GSR key frames (B1) ↑"),
    ("D1_p95", "4 Jitter p95 vs camera (D1), m ↓"),
    ("D1b_p95", "4b Truth-free jitter p95 (D1b), m ↓"),
    ("C1_availability", "C1 availability"),
    ("C1b_fresh", "C1b fresh share"),
    ("C1c_valid", "C1c valid share"),
    ("C2_gross", "C2 gross > 10 m"),
    ("C3_beyond_horizon", "C3 beyond horizon"),
    ("D1_coverage", "D1 coverage"),
    ("D3_motion_p90", "D3 motion lag p90, m"),
    ("A6_penalty_p90", "A6 penalty areas p90, m"),
    ("A6_far_p90", "A6 far third p90, m"),
    ("A9_iou", "A9 visible area IoU"),
    ("F1_speed_mae", "F1 speed MAE, m/s"),
    ("F1b_coverage", "F1b speed coverage"),
    ("F3_implausible_speed", "F3 speed > 12 m/s"),
    ("A1_success@1", "A1 success@1 m"),
    ("A1_success@2", "A1 success@2 m"),
    ("A3b_feet_median", "A3b feet median (cond.), m"),
    ("A3b_feet_p90", "A3b feet p90 (cond.), m"),
    ("A3b_grid_median", "A3b grid median (cond.), m"),
    ("A4_capped_mean", "A4 capped mean, m"),
    ("A5_point_tail", "A5 point tail, m"),
    ("B2_median_px", "B2 line distance, px"),
    ("C4_longest_outage_s", "C4 longest outage, s"),
    ("D1b_median", "D1b median, m"),
    ("F2_distance_rel_error", "F2 distance rel. error"),
)


def load(method: str, split: str) -> dict | None:
    path = scoring.score_dir(method, split) / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods", nargs="+", default=["B0", "B0-kp", "B0-default", "A8"]
    )
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--tracks", nargs="+", default=["final", "causal"])
    args = parser.parse_args()
    gsr, calib = ("test", "calib-test") if args.held_out else ("valid", "calib-valid")
    cols = [(m, t) for m in args.methods for t in args.tracks]
    g = {m: load(m, gsr) for m in args.methods}
    c = {m: load(m, calib) for m in args.methods}
    out = [f"# GSR {gsr} and SN-Calib {calib.removeprefix('calib-')}", "",
           "Means over clips (SN-Calib: mean of the three views) with 95% bootstrap intervals.", "",
           "| Metric | " + " | ".join(f"{m} {t}" for m, t in cols) + " |", "|---|" + "---|" * len(cols)]  # fmt: skip

    def gsr_cell(m, t, key, interval):
        if not g[m]:
            return "–"
        return cell(g[m]["tracks"][t]["aggregate"].get(key), interval=interval)

    def calib_entry(m, t, th, kind):
        if not c[m]:
            return None
        return c[m]["tracks"][t]["H1_B1"][th][kind]

    for key, label in GSR_ROWS:
        interval = key in ("A2_auc5", "A3_p90", "B1_acc@5", "D1_p95", "D1b_p95")
        out.append(
            f"| {label} | "
            + " | ".join(gsr_cell(m, t, key, interval) for m, t in cols)
            + " |"
        )
        if key == "B1_acc@5":
            out.append(
                "| 3b Line acc@5, SN-Calib (H1 mean of views) ↑ | "
                + " | ".join(cell(calib_entry(m, t, "5", "mean")) for m, t in cols)
                + " |"
            )
            row = []
            for m, t in cols:
                a, b = gsr_cell(m, t, key, False), calib_entry(m, t, "5", "mean")
                row.append(fmt((float(a) + b["value"]) / 2) if a != "–" and b else "–")
            out.append(
                "| 3 Line acc@5, mean of GSR and SN-Calib ↑ | " + " | ".join(row) + " |"
            )
    out.append(
        "| H1 worst view, line acc@10 | "
        + " | ".join(
            cell(calib_entry(m, t, "10", "worst"), interval=False) for m, t in cols
        )
        + " |"
    )
    out.append(
        "| SN-Calib line acc@5, summed | "
        + " | ".join(
            cell(calib_entry(m, t, "5", "summed"), interval=False) for m, t in cols
        )
        + " |"
    )
    out.append(
        "| C6 emission without a pitch | "
        + " | ".join(
            fmt(c[m]["tracks"][t]["C6_emission_without_pitch"]["value"])
            if c[m]
            else "–"
            for m, t in cols
        )
        + " |"
    )
    for k in ("recovery_median_s", "recovery_worst_s", "first10_p90_median_m"):
        out.append(
            f"| C5 {k} | "
            + " | ".join(
                fmt((g[m]["tracks"][t].get("C5") or {}).get(k)) if g[m] else "–"
                for m, t in cols
            )
            + " |"
        )
    out.append(
        "| E AUROC (pooled) | "
        + " | ".join(
            fmt(g[m]["tracks"][t]["E"].get("E_auroc")) if g[m] else "–" for m, t in cols
        )
        + " |"
    )
    name = "table_heldout.md" if args.held_out else "table_valid.md"
    (paths.TABLES / name).write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
