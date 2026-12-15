"""Score a run: ``score.py --method NAME --split valid|test|calib-valid|calib-test``.

Writes ``metrics.json`` (per-clip values, aggregates with 95% bootstrap
intervals, the per-game table, C5, E) and ``metrics.md`` to
``results/<method>/<split>/``, and per-frame details to the storage folder.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hbench import paths, scoring  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--split", required=True, choices=paths.SPLITS)
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    started = time.perf_counter()
    if args.split in paths.GSR_SPLITS:
        report = scoring.score_gsr(args.method, args.split, args.workers)
    else:
        report = scoring.score_calib(args.method, args.split)
    report["score_seconds"] = round(time.perf_counter() - started, 1)
    print(
        f"{args.method} on {args.split}: scored in {report['score_seconds']} s -> {scoring.write(report)}"
    )


if __name__ == "__main__":
    main()
