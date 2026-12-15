"""Cache the networks' outputs for a split (GPU): ``build_cache.py --split valid|test|calib-valid|calib-test [--clips ...]``.

Take the GPU lock first (``agent-state gpu busy ...``).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hbench import cache, paths  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=paths.SPLITS, nargs="+")
    parser.add_argument("--clips", nargs="*")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    for split in args.split:
        cache.build(split, args.clips, args.device)


if __name__ == "__main__":
    main()
