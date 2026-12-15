"""Audit record linking the frozen label rule to the v2 training index and the weights: ``provenance.py [--workers 4]``.

The v2 index (``<joint>/data/v2``) and the weights' manifests were written
when the label rule was still read from pitch-keypoints 01's tables in
another worktree. This rebuilds the index from the frozen copy of those
tables (``<joint>/data/label_rule``) into a scratch folder, checks that its
sha256 equals the recorded v2 hash, deletes the scratch folder, and writes
an audit record (``<joint>/data/v2/audit.json`` and
``results/provenance_v2.json``) with: the v2 index hash, the frozen tables'
hashes and their sources' hashes, the rebuild's hash and the weights whose
manifests name the v2 index. Nothing already written is changed.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "homography_bench")]

from hbench import paths  # noqa: E402
from hjoint.paths import DATA, WEIGHTS  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    v2 = json.loads((DATA / "v2" / "manifest.json").read_text())
    rule = json.loads((DATA / "label_rule" / "manifest.json").read_text())
    for name, digest in rule["files"].items():
        if sha256(DATA / "label_rule" / name) != digest:
            raise SystemExit(f"label_rule/{name} does not match its manifest")
    scratch = "v2-audit"
    subprocess.run([sys.executable, str(HERE / "build_dataset.py"), "--workers", str(args.workers), "--name", scratch],
                   check=True, capture_output=True)  # fmt: skip
    rebuilt = sha256(DATA / scratch / "index.jsonl")
    shutil.rmtree(DATA / scratch)
    weights = {}
    for manifest in sorted(WEIGHTS.glob("*.json")):
        record = json.loads(manifest.read_text())
        index = (record.get("training_index") or record.get("training_data") or {}).get(
            "index_sha256"
        )
        weights[manifest.stem] = {
            "index_sha256": index,
            "uses_v2": index == v2["index_sha256"],
        }
    audit = {
        "v2_index": {
            "path": v2["index"],
            "sha256": v2["index_sha256"],
            "written_at_commit": v2["commit"],
            "label_rule_then": v2.get("calib_source"),
        },  # fmt: skip
        "frozen_label_rule": {"dir": str(DATA / "label_rule"), **rule},
        "rebuild_from_frozen_rule": {
            "sha256": rebuilt,
            "equals_v2": rebuilt == v2["index_sha256"],
            "at_commit": paths.git_commit(),
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
        },  # fmt: skip
        "weights": weights,
        "note": "the v2 manifest and the weights' manifests are left as written; this record links them to the frozen tables",
    }
    text = json.dumps(audit, indent=1) + "\n"
    (DATA / "v2" / "audit.json").write_text(text)
    (HERE / "results" / "provenance_v2.json").write_text(text)
    print(
        json.dumps(
            {
                "equals_v2": audit["rebuild_from_frozen_rule"]["equals_v2"],
                "weights": weights,
            },
            indent=1,
        )
    )
    if rebuilt != v2["index_sha256"]:
        raise SystemExit("the index rebuilt from the frozen rule differs from v2")


if __name__ == "__main__":
    main()
