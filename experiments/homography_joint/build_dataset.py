"""Build the line network's training index: GSR train key frames and SN-Calib train images, with their line labels.

``build_dataset.py [--workers 6]`` writes ``<joint>/data/index.jsonl`` (one
image per line: path, source, group, the SoccerNet line labels as fractions
of the image) and ``<joint>/data/manifest.json`` (counts, file-list hash,
commit), and stores the GSR frames at 960 x 540 under ``<joint>/data/gsr``.

* GSR train: the frames on disk (every 5th: 1, 6, 11, ...) with at least
  one planar line class; main camera only. GSR's line labels are drawn on
  key frames and interpolated linearly in between (``DECISIONS.md``), so
  each row says whether it is a key frame (``hbench.data.key_frames``)
  and the training gives the others half weight. GSR train shares no game
  with GSR valid or test (pitch keypoints 01's exclusion check removed none).
* SN-Calib train: the images pitch-keypoints 01's label rule kept (a
  consistent line fit, a main-side view: SoccerNet names lines in pitch
  coordinates, so reverse-angle and along-the-pitch views carry labels the
  image cannot tell from a main view of the other half).

Nothing from GSR valid/test or SN-Calib valid/test is read.
"""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

from hbench import data, paths  # noqa: E402
from hjoint import classes as C  # noqa: E402
from hjoint.paths import DATA  # noqa: E402

PK_LABELLED = Path(
    "/home/kuba/projects/tactifoot_vision/.claude/worktrees/research-xg-detector/"
    "experiments/claude_fable/results/pk_dataset/labelled.csv"
)
PK_FITS = PK_LABELLED.with_name("fits.parquet")
# The two tables of pitch-keypoints 01's label rule that this builder reads, frozen here
# (only the SN-Calib train rows and the columns used), so that the index can be rebuilt
# without that worktree: ``--freeze-rule`` writes them once from the sources above.
RULE_DIR = DATA / "label_rule"
RULE_LABELLED = RULE_DIR / "calib_train_labelled.csv"
RULE_FITS = RULE_DIR / "calib_train_fits.csv"
SIZE = (960, 540)


def freeze_rule() -> dict:
    """Copy the SN-Calib train rows of the label rule's tables into ``RULE_DIR``, with their hashes."""
    RULE_DIR.mkdir(parents=True, exist_ok=True)
    labelled = pd.read_csv(PK_LABELLED)
    labelled = labelled[(labelled.source == "calib") & (labelled.split == "train")]
    labelled[["source", "split", "key", "group", "game", "exclusion"]].to_csv(
        RULE_LABELLED, index=False
    )
    fits = pd.read_parquet(PK_FITS)
    fits = fits[(fits.source == "calib") & (fits.split == "train")].copy()
    fits["box_present"] = fits.box.notna()
    cols = [
        "source",
        "split",
        "key",
        "group",
        "game",
        "fitted",
        "rms",
        "max_residual",
        "sd_max",
        "box_present",
        "view",
    ]
    fits[cols].to_csv(RULE_FITS, index=False)
    record = {
        "sources": {
            str(PK_LABELLED): _sha256(PK_LABELLED),
            str(PK_FITS): _sha256(PK_FITS),
        },
        "files": {
            RULE_LABELLED.name: _sha256(RULE_LABELLED),
            RULE_FITS.name: _sha256(RULE_FITS),
        },
        "rows": {RULE_LABELLED.name: len(labelled), RULE_FITS.name: len(fits)},
    }
    (RULE_DIR / "manifest.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_rule() -> dict:
    record = json.loads((RULE_DIR / "manifest.json").read_text())
    for name, digest in record["files"].items():
        if _sha256(RULE_DIR / name) != digest:
            raise SystemExit(f"{RULE_DIR / name} does not match its manifest")
    return record


def _gsr_clip(clip: str) -> list[dict]:
    gsr = data.read_gsr("train", clip)
    folder = DATA / "gsr" / clip
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in range(gsr.n):
        labels = {k: v for k, v in gsr.lines[t].items() if k in C.INDEX}
        if not labels or not gsr.frame_paths[t].exists():
            continue
        out = folder / f"{t + 1:06d}.jpg"
        if not out.exists():
            image = cv2.imread(str(gsr.frame_paths[t]))
            small = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"image": str(out), "source": "gsr", "group": clip, "frame": t + 1,
                     "key": bool(gsr.key_frames[t]), "lines": {k: v.round(6).tolist() for k, v in labels.items()}})  # fmt: skip
    return rows


def _calib_rows(views: str) -> tuple[list[dict], dict]:
    """SN-Calib train rows and the counts of each filter.

    ``views="main"``: the images pitch-keypoints 01's label rule kept (main
    side). ``"main+along"`` adds the views along the pitch (behind or above a
    goal) whose line fit passes the same residual rules (``fits.parquet``);
    their labels are physical, and the image tells the two goals apart only by
    context (benches, stands), which the network may learn. Reverse-angle
    views stay out: they look like a main view of the other half. Images of
    the xG study's held-out games (pitch-keypoints 01's ``exclusion``) are
    left out in both cases.
    """
    labelled = pd.read_csv(RULE_LABELLED)
    calib = labelled[(labelled.source == "calib") & (labelled.split == "train")]
    excluded = calib.exclusion.fillna("") != ""
    held_games = set(calib.game[excluded])
    main = calib[~excluded]
    keys = list(zip(main.key, main.group, ["main side"] * len(main), strict=True))
    counts = {"calib_main_kept_by_label_rule": len(calib),
              "calib_main_xg_held_out_removed": int(excluded.sum()), "calib_main": len(main)}  # fmt: skip
    if views == "main+along":
        fits = pd.read_csv(RULE_FITS)
        fits = fits[(fits.source == "calib") & (fits.split == "train")]
        ok = fits[fits.fitted & (fits.rms <= 4.0) & (fits.max_residual <= 16.0)
                  & (fits.sd_max <= 10.0) & fits.box_present & (fits.view == "along the pitch")]  # fmt: skip
        held = ok.game.isin(held_games)
        along = ok[~held]
        keys += list(
            zip(along.key, along.group, ["along the pitch"] * len(along), strict=True)
        )
        counts |= {"calib_along_passing_residual_rules": len(ok),
                   "calib_along_xg_held_out_removed": int(held.sum()), "calib_along": len(along)}  # fmt: skip
    root = paths.calib_root("calib-train")
    rows = []
    for key, group, view in keys:
        stem = key.rsplit("/", 1)[1]
        raw = json.loads((root / f"{stem}.json").read_text())
        labels = {
            k: [[p["x"], p["y"]] for p in v]
            for k, v in raw.items()
            if k in C.INDEX and len(v)
        }
        if labels:
            rows.append({"image": str(root / f"{stem}.jpg"), "source": "calib", "group": group,
                         "view": view, "lines": labels})  # fmt: skip
    return rows, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--views", choices=("main", "main+along"), default="main+along")
    parser.add_argument("--name", default="v2", help="index folder under <joint>/data")
    parser.add_argument(
        "--freeze-rule",
        action="store_true",
        help="copy the label rule's tables into <joint>/data/label_rule first",
    )
    args = parser.parse_args()
    rule = freeze_rule() if args.freeze_rule else _check_rule()
    out = DATA / args.name
    out.mkdir(parents=True, exist_ok=True)
    clips = sorted(p.name for p in (paths.DATA / "SoccerNetGS" / "train").iterdir()
                   if (p / "Labels-GameState.json").exists())  # fmt: skip
    with ProcessPoolExecutor(args.workers) as pool:
        gsr = [r for rows in pool.map(_gsr_clip, clips) for r in rows]
    calib, counts = _calib_rows(args.views)
    rows = gsr + calib
    with open(out / "index.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    digest = hashlib.sha256((out / "index.jsonl").read_bytes()).hexdigest()
    manifest = {
        "index": str(out / "index.jsonl"),
        "views": args.views,
        "index_sha256": digest,
        "images": len(rows),
        "gsr_train_frames": len(gsr),
        "gsr_train_key_frames": sum(r["key"] for r in gsr),
        "gsr_train_clips": len(clips),
        "calib_train_images": len(calib),
        **counts,
        "calib_label_rule": {"dir": str(RULE_DIR), **rule},
        "commit": paths.git_commit(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
