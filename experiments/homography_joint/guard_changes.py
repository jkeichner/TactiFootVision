"""Every causal frame the guard changes on GSR valid, with its error against the truth before and after: ``guard_changes.py``.

For seed 0's weights: the frozen row ``P-final`` against the part 1 guard
(``P-final-guard``) and against the corrected guard (``P-final-recheck``, at
``b575890``). Per changed frame (more than 1 um apart over the lower-frame
grid of ``compare_runs.py``): the error of each matrix against the truth (the
mean pitch distance of the grid points the truth puts in view), and whether
the change replaced a wrong matrix (error down) or hid a right one (error up).
A cut pair replays frames of its two clips, so each source frame is counted
once. A change of error below 0.243 m (the protocol's minimum effect on
p90) is marked within noise. Writes ``results/guard_changes.{json,md}``.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

GRID = np.array([[x, y, 1.0] for x in (200, 960, 1720) for y in (600, 800, 1000)])


def _proj(m: np.ndarray) -> np.ndarray:
    out = np.full((len(m), len(GRID), 2), np.nan)
    ok = np.isfinite(m).all((1, 2))
    p = np.einsum("nij,kj->nki", m[ok], GRID)
    out[ok] = p[..., :2] / p[..., 2:]
    return out


def changes(frozen: str, other: str) -> list[dict]:
    from guard_evidence import _grid_error, _gsr_truth
    from hbench import runner

    truths, size, _ = _gsr_truth()
    rows = []
    for f in sorted(runner.run_dir(frozen, "valid").glob("*.npz")):
        a = np.load(f)["causal"]
        b = np.load(runner.run_dir(other, "valid") / f.name)["causal"]
        with np.errstate(invalid="ignore"):
            d = np.nanmax(np.linalg.norm(_proj(a) - _proj(b), axis=-1), axis=1)
        for t in np.flatnonzero(d > 1e-6):
            truth = truths[f.stem][t]
            ea, eb = _grid_error(a[t], truth, size), _grid_error(b[t], truth, size)
            rows.append({"clip": f.stem, "frame": int(t), "moved_m": float(d[t]), "error_before_m": ea,
                         "error_after_m": eb, "verdict": "no truth" if not np.isfinite([ea, eb]).all()
                         else "wrong matrix replaced" if eb < ea else "right matrix hidden"})  # fmt: skip
    return rows


NOISE_M = 0.243  # the protocol's minimum effect on p90: a smaller change of error is within noise


def _distinct(rows: list[dict]) -> list[dict]:
    """One row per source frame: a cut pair's frames replay its two clips' frames (CUT_TAIL of the first, then the second)."""
    from hbench import data, frozen

    lengths = {}
    seen, out = set(), []
    for r in rows:
        clip, t = r["clip"], r["frame"]
        if "+" in clip:
            a, b = clip.split("+")
            if a not in lengths:
                lengths[a] = len(data.gsr_frame_paths("valid", a))
            clip, t = (
                (a, lengths[a] - frozen.CUT_TAIL + t)
                if t < frozen.CUT_TAIL
                else (b, t - frozen.CUT_TAIL)
            )
        if (clip, t) in seen:
            continue
        seen.add((clip, t))
        within = (
            np.isfinite([r["error_before_m"], r["error_after_m"]]).all()
            and abs(r["error_before_m"] - r["error_after_m"]) < NOISE_M
        )
        out.append(
            r | {"source_clip": clip, "source_frame": t, "within_noise": bool(within)}
        )
    return out


def main() -> None:
    record = {}
    md = []
    for name, other in (
        ("part 1 guard", "P-final-guard"),
        ("corrected guard", "P-final-recheck"),
        ("strict guard (a tie goes to the fit)", "P-final-strict"),
    ):
        rows = _distinct(changes("P-final", other))
        record[name] = rows
        kinds = {
            k: sum(r["verdict"] == k for r in rows)
            for k in ("wrong matrix replaced", "right matrix hidden", "no truth")
        } | {"within noise": sum(r["within_noise"] for r in rows)}
        md += [f"### {name} (`{other}` against `P-final`, causal, GSR valid): {len(rows)} distinct frames; {kinds}", "",
               "| clip | frame | moved (m) | error before (m) | error after (m) | verdict | within noise (< 0.243 m) |", "|---|---|---|---|---|---|---|"]  # fmt: skip
        md += [f"| {r['source_clip']} | {r['source_frame']} | {r['moved_m']:.2f} | {r['error_before_m']:.2f} | {r['error_after_m']:.2f} | {r['verdict']} | {r['within_noise']} |" for r in rows]  # fmt: skip
        md.append("")
    (HERE / "results" / "guard_changes.json").write_text(
        json.dumps(record, indent=1) + "\n"
    )
    (HERE / "results" / "guard_changes.md").write_text("\n".join(md) + "\n")
    print("\n".join(line for line in md if line.startswith("###")))


if __name__ == "__main__":
    main()
