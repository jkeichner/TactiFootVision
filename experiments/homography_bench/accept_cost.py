"""Accept a cost record by hand: ``accept_cost.py --method NAME --device gpu|cpu --by WHO --reason WHY``.

For a run whose load check fails for a reason that does not touch its
numbers (e.g. a record of an older cost.py, whose check subtracted fewer
threads than the run keeps busy, measured on an idle machine). Writes an
``acceptance`` field (who, why, when) into ``results/NAME/cost_DEVICE.json``;
compare.py then skips the load check for it, but still requires both sides
of a comparison to share a thread protocol. The numbers are not touched.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hbench import costrecord, paths  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--device", required=True, choices=("gpu", "cpu"))
    parser.add_argument("--by", required=True, help="who accepts it (person or thread)")
    parser.add_argument(
        "--reason", required=True, help="why its load check may be overruled"
    )
    args = parser.parse_args()
    path = paths.TABLES / args.method / f"cost_{args.device}.json"
    record = costrecord.accept(json.loads(path.read_text()), args.by, args.reason)
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(f"{path}: accepted by {args.by} ({costrecord.protocol(record)})")


if __name__ == "__main__":
    main()
