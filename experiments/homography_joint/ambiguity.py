"""What emitting a voted 180-degree turn does on SN-Calib valid: ``ambiguity.py EMIT HOLD [--out NAME]``.

``EMIT`` and ``HOLD`` are the same configuration except that ``HOLD`` emits
no matrix when only the points' vote chose the turn; the images where
``EMIT`` has a matrix and ``HOLD`` has none are the ambiguous ones. For both,
and for ``EMIT`` without its ambiguous images: line accuracy@5 as the mean of
the three views (H1), summed over the images as SoccerNet reports it,
the share of images with a matrix, and the accuracy over the images that
have one; for the ambiguous images alone: their accuracy as emitted and
with the other turn. Writes ``results/ambiguity_NAME.{md,json}`` with
``--out``.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

from hbench import data, runner  # noqa: E402
from hbench import lines as L  # noqa: E402

TURN = np.array(
    [[-1.0, 0, 105.0], [0, -1, 68.0], [0, 0, 1]]
)  # the pitch turned by 180 degrees


def _view(lines: dict) -> str:
    n = sum(c in L.DIRECTION for c in lines)
    return "4" if n == 4 else "5-6" if n <= 6 else "7+"


def summary(images, tracks, keep) -> dict:
    """Mean of views, summed, availability and accuracy on emitted images, over the truth images in ``keep``."""
    per_view, tp, fp, fn, emitted, acc_emitted = {}, 0.0, 0.0, 0.0, 0, []
    for i, im in enumerate(images):
        if not keep[i]:
            continue
        m = tracks[i] if np.isfinite(tracks[i]).all() else None
        s = L.score_frame(m, im.lines, (960, 540))
        a = float(s.accuracy[0])
        per_view.setdefault(_view(im.lines), []).append(a)
        tp, fp, fn = tp + s.tp[0], fp + s.fp[0], fn + s.fn[0]
        if m is not None:
            emitted += 1
            acc_emitted.append(a)
    n = int(sum(len(v) for v in per_view.values()))
    return {
        "images": n,
        "mean_of_views": float(np.mean([np.mean(v) for v in per_view.values()])),
        "by_view": {k: float(np.mean(v)) for k, v in sorted(per_view.items())},
        "summed": float(tp / max(tp + fp + fn, 1)),
        "availability": emitted / max(n, 1),
        "accuracy_on_emitted": float(np.mean(acc_emitted)) if acc_emitted else 0.0,
    }


def main() -> None:
    args = sys.argv[1:]
    name = None
    if "--out" in args:
        i = args.index("--out")
        name, args = args[i + 1], args[:i] + args[i + 2 :]
    emit, hold = args
    images = data.read_calib("calib-valid")
    truth = np.array([L.determined(im.lines) for im in images])
    te = np.load(runner.run_dir(emit, "calib-valid") / "images.npz")["final"]
    th = np.load(runner.run_dir(hold, "calib-valid") / "images.npz")["final"]
    has_e, has_h = np.isfinite(te).all((1, 2)), np.isfinite(th).all((1, 2))
    ambiguous = has_e & ~has_h
    turned = te.copy()
    for i in np.flatnonzero(ambiguous):
        turned[i] = TURN @ te[i]
    record = {
        "emit": summary(images, te, truth),
        "hold": summary(images, th, truth),
        "emit_without_ambiguous_images": summary(images, te, truth & ~ambiguous),
        "ambiguous_images": {
            "count": int((truth & ambiguous).sum()),
            "as_emitted": summary(images, te, truth & ambiguous),
            "other_turn": summary(images, turned, truth & ambiguous),
        },
    }
    rows = [("emit (as E)", record["emit"]), ("hold (no matrix when only the vote chose the turn)", record["hold"]),
            ("emit, ambiguous images left out of the set", record["emit_without_ambiguous_images"]),
            ("ambiguous images only, as emitted", record["ambiguous_images"]["as_emitted"]),
            ("ambiguous images only, the other turn", record["ambiguous_images"]["other_turn"])]  # fmt: skip
    lines = [
        "| row | images | mean of views | summed | availability | accuracy on emitted |",
        "|---|---|---|---|---|---|",
    ]
    lines += [f"| {r} | {v['images']} | {v['mean_of_views']:.3f} | {v['summed']:.3f} | {v['availability']:.3f} | "
              f"{v['accuracy_on_emitted']:.3f} |" for r, v in rows]  # fmt: skip
    print("\n".join(lines))
    if name:
        out = HERE / "results" / f"ambiguity_{name}"
        out.with_suffix(".md").write_text("\n".join(lines) + "\n")
        out.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
