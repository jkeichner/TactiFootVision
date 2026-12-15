"""Compare a candidate with the baseline: ``compare.py BASE CAND [--held-out]``.

Reads both methods' scores on GSR valid and SN-Calib valid (``--held-out``:
test), writes the paired differences with intervals, the verdict per
headline number, the guardrail table and the final verdict to
``results/compare/CAND_vs_BASE[_heldout].{json,md}``.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hbench import compare, paths, scoring  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("candidate")
    parser.add_argument("--held-out", action="store_true")
    args = parser.parse_args()
    result = compare.compare(args.base, args.candidate, args.held_out)
    out = paths.TABLES / "compare"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.candidate}_vs_{args.base}" + ("_heldout" if args.held_out else "")
    (out / f"{stem}.json").write_text(
        json.dumps(scoring.strip_private(result), indent=1) + "\n"
    )
    text = compare.markdown(scoring.strip_private(result))
    (out / f"{stem}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
