"""Write ``<joint>/weights/TAG.json`` for a trained line network: ``write_manifest.py TAG --commit SHA``.

Records the weights' hash, the network spec, the training index (path,
hash, counts), the run's arguments and per-epoch log, its GPU seconds from
``gpu_ledger.jsonl`` and the commit the training ran at.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hjoint.paths import DATA, JOINT, RUNS, WEIGHTS  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--commit", required=True)
    args = p.parse_args()
    run = RUNS / args.tag
    run_args = json.loads((run / "args.json").read_text())
    index = DATA / run_args.get("index", "")
    ledger = [json.loads(line) for line in open(JOINT / "gpu_ledger.jsonl")]
    seconds = sum(
        e["wall_s"]
        for e in ledger
        if e["note"].startswith(f"training line network {args.tag}")
    )
    import torch

    state = torch.load(
        WEIGHTS / f"{args.tag}.pt", map_location="cpu", weights_only=False
    )
    manifest = {
        "weights": {
            "file": str(WEIGHTS / f"{args.tag}.pt"),
            "sha256": sha256(WEIGHTS / f"{args.tag}.pt"),
            "source": str(run / "final.pt"),
        },  # fmt: skip
        "spec": state.get("spec"),
        "training_index": json.loads((index / "manifest.json").read_text()),
        "training_args": run_args,
        "epochs": [json.loads(line) for line in open(run / "log.jsonl")],
        "training_gpu_seconds": round(seconds, 1),
        "code_commit": args.commit,
        "excluded": "GSR valid/test and SN-Calib valid/test are not read by build_dataset.py; xG held-out games left out",
    }
    (WEIGHTS / f"{args.tag}.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(
        args.tag, manifest["weights"]["sha256"][:12], manifest["training_gpu_seconds"]
    )


if __name__ == "__main__":
    main()
