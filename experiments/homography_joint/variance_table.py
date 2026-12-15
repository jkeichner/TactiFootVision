"""Training-run variance on valid: ``variance_table.py [--out NAME] [ROW ...]`` (development rows only).

``--out`` names the records (default ``variance_table``). The five-seed
table of ``GUARD_RULE.md`` part 4 is ``--out variance_table_five P-final
P-final-seed1 P-final-seed2 P-final-seed3 P-final-seed4 P-final-gweights``.

For each row (default: the four sets of weights, seed 0 = ``P-final``, seeds 1
and 2, G's weights, then the guard proposal's rows), from its scored records on
GSR valid and SN-Calib valid, both tracks:

- the headline numbers: AUC5, p90, GSR line accuracy@5 (key frames), jitter
  D1b p95, gross errors, SN-Calib line accuracy@5 (mean of views), its worst
  view at 10 px and its availability;
- the worst clip by causal D1b p95 and the second worst.

Then the spread (largest minus smallest) over the three ``tv.train`` seeds
and over all four sets of weights. Writes ``results/variance_table.{md,json}``.
Reads no test or calib-test record.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "homography_bench"))

from hbench import paths  # noqa: E402

WEIGHTS = {
    "P-final": "seed 0 (frozen primary)",
    "P-final-seed1": "seed 1",
    "P-final-seed2": "seed 2",
    "P-final-gweights": "G's weights",
}
PROPOSAL = {
    "P-final-guard": "proposal, seed 0",
    "P-final-seed1-guard": "proposal, seed 1",
    "P-final-seed2-guard": "proposal, seed 2",
    "P-final-gweights-guard": "proposal, G's weights",
}
PROPOSAL_SEEDS = ("P-final-guard", "P-final-seed1-guard", "P-final-seed2-guard")
SEEDS = ("P-final", "P-final-seed1", "P-final-seed2")
COLUMNS = (
    "auc5",
    "p90",
    "gsr_lines5",
    "d1b_p95",
    "gross",
    "sn_lines5",
    "sn_worst10",
    "sn_avail",
)


def _load(method: str, split: str) -> dict:
    return json.loads((paths.TABLES / method / split / "metrics.json").read_text())


def _row(method: str) -> dict:
    g, c = _load(method, "valid"), _load(method, "calib-valid")
    out = {}
    for track in ("causal", "final"):
        a, h = g["tracks"][track]["aggregate"], c["tracks"][track]
        v = {k: (x["value"] if isinstance(x, dict) else x) for k, x in a.items()}
        out[track] = {
            "auc5": v["A2_auc5"], "p90": v["A3_p90"], "gsr_lines5": v["B1_acc@5"],
            "d1b_p95": v["D1b_p95"], "gross": v["C2_gross"],
            "sn_lines5": h["H1_B1"]["5"]["mean"]["value"],
            "sn_worst10": h["H1_B1"]["10"]["worst"]["value"]
            if isinstance(h["H1_B1"]["10"]["worst"], dict) else h["H1_B1"]["10"]["worst"],
            "sn_avail": h["C1_availability"],
        }  # fmt: skip
    clips = g["tracks"]["causal"]["per_clip"]
    ranked = sorted(
        (
            (c, clips[c]["D1b_p95"])
            for c in clips
            if clips[c].get("D1b_p95") is not None
        ),
        key=lambda t: -t[1],
    )
    out["worst_causal_d1b"] = [{"clip": c, "d1b_p95": d} for c, d in ranked[:2]]
    return out


def _spread(rows: dict, names) -> dict:
    out = {}
    for track in ("causal", "final"):
        out[track] = {
            k: max(rows[n][track][k] for n in names)
            - min(rows[n][track][k] for n in names)
            for k in COLUMNS
        }
    out["worst_causal_d1b"] = max(
        rows[n]["worst_causal_d1b"][0]["d1b_p95"] for n in names
    ) - min(rows[n]["worst_causal_d1b"][0]["d1b_p95"] for n in names)
    return out


def main() -> None:
    args = sys.argv[1:]
    out = "variance_table"
    if (
        args[:1] == ["--out"]
    ):  # e.g. --out variance_table_five P-final P-final-seed1 ... (records written by hand-picked rows)
        out, args = args[1], args[2:]
    names = args or [*WEIGHTS, *PROPOSAL]
    labels = WEIGHTS | PROPOSAL
    rows = {n: _row(n) for n in names}
    record = {"rows": rows}
    if all(n in rows for n in SEEDS):
        record["spread_seeds"] = _spread(rows, SEEDS)
    if all(n in rows for n in WEIGHTS):
        record["spread_all_weights"] = _spread(rows, list(WEIGHTS))
    if all(n in rows for n in PROPOSAL):
        record["spread_proposal_seeds"] = _spread(rows, PROPOSAL_SEEDS)
        record["spread_proposal_all_weights"] = _spread(rows, list(PROPOSAL))
    head = "| Row | weights | track | AUC5 | p90 m | GSR lines@5 | D1b p95 m | gross | SN lines@5 | SN worst@10 | SN avail. | worst clip, causal D1b p95 m |"
    md = [head, "|" + "---|" * 12]
    for n in names:
        r = rows[n]
        worst = ", ".join(
            f"{w['clip']} {w['d1b_p95']:.3f}" for w in r["worst_causal_d1b"]
        )
        for track in ("causal", "final"):
            t = r[track]
            md.append(
                f"| {n} | {labels.get(n, '')} | {track} | {t['auc5']:.3f} | {t['p90']:.3f} | {t['gsr_lines5']:.3f} | "
                f"{t['d1b_p95']:.3f} | {100 * t['gross']:.2f} % | {t['sn_lines5']:.3f} | {t['sn_worst10']:.3f} | "
                f"{t['sn_avail']:.3f} | {worst if track == 'causal' else ''} |"
            )  # fmt: skip
    for key, title in (
        ("spread_seeds", "seeds 0-2"),
        ("spread_all_weights", "all four sets of weights"),
        ("spread_proposal_seeds", "proposal, seeds 0-2"),
        ("spread_proposal_all_weights", "proposal, all four sets of weights"),
    ):
        if key not in record:
            continue
        s = record[key]
        for track in ("causal", "final"):
            t = s[track]
            md.append(
                f"| spread, {title} | | {track} | {t['auc5']:.3f} | {t['p90']:.3f} | {t['gsr_lines5']:.3f} | "
                f"{t['d1b_p95']:.3f} | {100 * t['gross']:.2f} pt | {t['sn_lines5']:.3f} | {t['sn_worst10']:.3f} | "
                f"{t['sn_avail']:.3f} | {s['worst_causal_d1b']:.3f} (worst clip) |"
            )  # fmt: skip
    text = "\n".join(md) + "\n"
    print(text)
    (HERE / "results" / f"{out}.md").write_text(text)
    (HERE / "results" / f"{out}.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
