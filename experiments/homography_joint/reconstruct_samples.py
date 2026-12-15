"""Rebuild the sample list of the primary weights' training: ``reconstruct_samples.py``.

The primary weights (``package_runs/lines-r18s2w640``) were trained at
``7fc7c9a``, before the package wrote ``samples.jsonl``; their manifest holds
only the counts and the hashes of both splits. This script loads the same
data with the code of the freeze commit ``a6a0f1d`` (extracted with
``git archive`` into a temporary folder, so this checkout's ``src`` plays no
part), from the checkout the training ran in (``hjoint-pkg``: the hashes
include each image's absolute path), and checks both split hashes against
the manifest. On a match it writes ``samples.jsonl`` beside the weights and
``results/samples_primary.json`` with the hashes. CPU only.
"""

import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
COMMIT = "a6a0f1d"
TRAINED_IN = Path("/home/kuba/.t3/worktrees/tactifoot_vision/hjoint-pkg")
RUN = "lines-r18s2w640"


def main() -> None:
    sys.path.insert(0, str(HERE))
    from hjoint.paths import JOINT

    run_dir = JOINT / "package_runs" / RUN
    manifest = json.loads((run_dir / "manifest.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "src.tar"
        subprocess.run(
            ["git", "-C", str(REPO), "archive", "-o", str(archive), COMMIT, "src"],
            check=True,
        )
        with tarfile.open(archive) as t:
            t.extractall(tmp, filter="data")
        sys.path.insert(0, str(Path(tmp) / "src"))
        import tactifoot_vision as tv
        from tactifoot_vision.models import lines as ml

        assert Path(tv.__file__).is_relative_to(tmp), tv.__file__
        data = TRAINED_IN / "data"
        train = tv.load_pitch_lines(
            data / "SoccerNetCalibration", data / "SoccerNetGS", splits=("train",)
        )["train"]
        valid = tv.load_pitch_lines(data / "SoccerNetCalibration", splits=("valid",))[
            "valid"
        ]
        index = ml._sample_index({"train": train, "valid": valid})
        got = {
            "train": len(train),
            "valid": len(valid),
            "train_sha256": ml._samples_sha(train),
            "valid_sha256": ml._samples_sha(valid),
        }
    want = {k: manifest["data"][k] for k in got}
    record = {
        "run": RUN,
        "code": COMMIT,
        "data_root": str(data),
        "manifest": want,
        "reconstructed": got,
        "match": got == want,
        "samples_file": "samples.jsonl",
        "samples_sha256": hashlib.sha256(index.encode()).hexdigest(),
        "samples_lines": index.count("\n"),
    }
    print(json.dumps(record, indent=1))
    if not record["match"]:
        sys.exit("the reconstructed splits do not match the manifest: nothing written")
    (run_dir / "samples.jsonl").write_text(index)
    (HERE / "results" / "samples_primary.json").write_text(
        json.dumps(record, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
