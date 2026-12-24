#!/usr/bin/env bash
# One clip per split first, then every clip in two processes; exit 85 asks the queue to resume.
cd "$(dirname "$0")" || exit 1
run="uv run --python 3.12 --script features.py"
$run train valid v3 detected --limit 1 || exit $?
for i in 0 1; do $run train test valid v3 detected --shard $i 2 & done
code=0
for _ in 0 1; do
  wait -n; one=$?
  if [ $one -ne 0 ] && [ $one -ne 85 ]; then kill $(jobs -p) 2>/dev/null; wait; exit $one; fi
  [ $one -eq 85 ] && code=85
done
exit $code
