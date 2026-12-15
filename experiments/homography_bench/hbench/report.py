"""Markdown tables of scores."""

import numpy as np

GSR_ROWS = (
    ("A2_auc5", "AUC5 (A2, feet) ↑"),
    ("A3_p90", "p90, failed = 10 m (A3, feet) ↓"),
    ("B1_acc@5", "Line accuracy@5, GSR key frames (B1) ↑"),
    ("D1_p95", "Jitter p95 vs camera (D1), m ↓"),
    ("D1b_p95", "Truth-free jitter p95 (D1b), m ↓"),
    ("A1_success@0.5", "Success@0.5 m (A1)"),
    ("A1_success@1", "Success@1 m (A1)"),
    ("A1_success@2", "Success@2 m (A1)"),
    ("A1_success@5", "Success@5 m (A1)"),
    ("A3b_feet_median", "Conditional median, feet (A3b), m"),
    ("A3b_feet_p90", "Conditional p90, feet (A3b), m"),
    ("A3b_grid_median", "Conditional median, grid (A3b), m"),
    ("A3b_grid_p90", "Conditional p90, grid (A3b), m"),
    ("A4_capped_mean", "Capped mean (A4), m"),
    ("A5_point_tail", "Point tail p95 (A5), m"),
    ("A6_penalty_p90", "Regions: penalty areas p90 (A6), m"),
    ("A6_far_p90", "Regions: far third p90 (A6), m"),
    ("A7_bias_x", "Bias x (A7), m"),
    ("A7_bias_y", "Bias y (A7), m"),
    ("A9_iou", "Visible area IoU (A9)"),
    ("B1_acc@10", "Line accuracy@10 (B1)"),
    ("B1_acc@20", "Line accuracy@20 (B1)"),
    ("B1_summed@5", "Line accuracy@5 summed (B1)"),
    ("B2_median_px", "Line distance median (B2), px"),
    ("C1_availability", "Availability (C1)"),
    ("C1b_fresh", "Fresh share (C1b, causal)"),
    ("C1c_valid", "Valid share (C1c)"),
    ("C2_gross", "Gross errors > 10 m (C2)"),
    ("C3_beyond_horizon", "Beyond horizon (C3)"),
    ("C4_longest_outage_s", "Longest outage (C4), s"),
    ("D1_median", "Jitter median (D1), m"),
    ("D1_coverage", "Jitter coverage (D1)"),
    ("D1b_median", "Truth-free jitter median (D1b), m"),
    ("D3_motion_p90", "Motion lag p90 (D3), m"),
    ("F1_speed_mae", "Speed MAE (F1), m/s"),
    ("F1b_coverage", "Speed coverage (F1b)"),
    ("F2_distance_rel_error", "Distance rel. error (F2)"),
    ("F3_implausible_speed", "Implausible speed > 12 m/s (F3)"),
)


def fmt(x, digits=3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{digits}f}"


def cell(entry: dict | None, digits=3, interval=True) -> str:
    if not entry:
        return "–"
    s = fmt(entry.get("value"), digits)
    if (
        interval
        and entry.get("low") is not None
        and np.isfinite(entry.get("low", np.nan))
    ):
        s += f" [{fmt(entry['low'], digits)}, {fmt(entry['high'], digits)}]"
    return s


def markdown(report: dict) -> str:
    out = [f"# {report['method']} on {report['split']}", ""]
    tracks = list(report["tracks"])
    if "clips" in report:
        out += [
            f"{report['clips']} clips; means over clips, 95% bootstrap intervals over clips.",
            "",
        ]
        out += [
            "| Metric | " + " | ".join(tracks) + " |",
            "|---|" + "---|" * len(tracks),
        ]
        for key, label in GSR_ROWS:
            row = [cell(report["tracks"][t]["aggregate"].get(key)) for t in tracks]
            out.append(f"| {label} | " + " | ".join(row) + " |")
        for key in ("E_auroc", "E_aurc"):
            out.append(
                f"| {key} (E, pooled) | "
                + " | ".join(fmt(report["tracks"][t]["E"].get(key)) for t in tracks)
                + " |"
            )
        for key in ("recovery_median_s", "recovery_worst_s", "first10_p90_median_m"):
            out.append(
                f"| C5 {key} | "
                + " | ".join(fmt(report["tracks"][t]["C5"].get(key)) for t in tracks)
                + " |"
            )
        if "gsr_camera_D1b" in report:
            out += ["", f"GSR's camera D1b: {report['gsr_camera_D1b']}"]
        out += [
            "",
            "## Per game (final)",
            "",
            "| Game | clips | "
            + " | ".join(
                k
                for k in report["tracks"]["final"]["per_game"][
                    next(iter(report["tracks"]["final"]["per_game"]))
                ]
                if k != "clips"
            )
            + " |",
        ]
        games = report["tracks"]["final"]["per_game"]
        keys = [k for k in next(iter(games.values())) if k != "clips"]
        out.append("|---|---|" + "---|" * len(keys))
        for g, row in games.items():
            out.append(
                f"| {g} | {row['clips']} | "
                + " | ".join(fmt(row[k]) for k in keys)
                + " |"
            )
    else:
        out += [
            f"{report['images']} images; B1 per image, mean per view, then the mean of the views (H1).",
            "",
        ]
        out += [
            "| Metric | " + " | ".join(tracks) + " |",
            "|---|" + "---|" * len(tracks),
        ]
        for th in ("5", "10", "20"):
            out.append(
                f"| Line accuracy@{th}, mean of views | "
                + " | ".join(
                    cell(report["tracks"][t]["H1_B1"][th]["mean"]) for t in tracks
                )
                + " |"
            )
            out.append(
                f"| Line accuracy@{th}, worst view | "
                + " | ".join(
                    cell(report["tracks"][t]["H1_B1"][th]["worst"]) for t in tracks
                )
                + " |"
            )
            out.append(
                f"| Line accuracy@{th}, summed | "
                + " | ".join(
                    cell(report["tracks"][t]["H1_B1"][th]["summed"]) for t in tracks
                )
                + " |"
            )
            for view in ("4", "5-6", "7+"):
                out.append(
                    f"| Line accuracy@{th}, view {view} | "
                    + " | ".join(
                        cell(report["tracks"][t]["H1_B1"][th]["views"].get(view))
                        for t in tracks
                    )
                    + " |"
                )
        out.append(
            "| B2 median px, mean of views | "
            + " | ".join(
                cell(report["tracks"][t]["B2_median_px"]["mean"]) for t in tracks
            )
            + " |"
        )
        out.append(
            "| C1 availability | "
            + " | ".join(fmt(report["tracks"][t]["C1_availability"]) for t in tracks)
            + " |"
        )
        out.append(
            "| C6 emission without pitch | "
            + " | ".join(
                fmt(report["tracks"][t]["C6_emission_without_pitch"]["value"])
                for t in tracks
            )
            + " |"
        )
    return "\n".join(out) + "\n"
