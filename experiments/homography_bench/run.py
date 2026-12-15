"""Run a method on a split: ``run.py --method NAME --split valid|test|calib-valid|calib-test [--clips ...]``.

Writes the per-frame ``causal``, ``final`` and ``shared`` (causal + the
baseline's smoother) matrices, the fresh flag and the confidence, one file
per clip, under ``<storage>/runs/<method>/<split>/``.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hbench import paths, runner  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--split", required=True, choices=paths.SPLITS)
    parser.add_argument("--clips", nargs="*")
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    record = runner.run(args.method, args.split, args.clips, args.workers)
    print(
        f"{args.method} on {args.split}: {record['wall_seconds']} s -> {runner.run_dir(args.method, args.split)}"
    )


if __name__ == "__main__":
    main()
