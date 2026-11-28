#!/usr/bin/env bash
# All bandit runs: Exp 1.1, Exp 1.2 and the alpha = 0.499 sanity check.
# Finished runs are skipped, so the script can be restarted safely.
# Usage: scripts/run_bandit.sh [parallel jobs, default: all cores]
set -euo pipefail
cd "$(dirname "$0")/.."

JOBS=${1:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
SEEDS=$(seq 0 19)
OUT=results/bandit

jobs() {
  # Exp 1.1: all four rules at alpha = 1/3
  for algo in greedy gp-ucb eps-uniform eps-uncertainty; do
    for s in $SEEDS; do echo "$algo 0.333 $s"; done
  done
  # Exp 1.2: the two epsilon-greedy rules over alpha (0.333 is covered above),
  # plus 0.499, which explores almost every round and should give slope ~1
  for algo in eps-uniform eps-uncertainty; do
    for a in 0.26 0.30 0.40 0.45 0.499; do
      for s in $SEEDS; do echo "$algo $a $s"; done
    done
  done
}

jobs | while read -r algo a s; do
  f=$(printf "%s/%s_a%.3f_s%d.npz" "$OUT" "$algo" "$a" "$s")
  [[ -f $f ]] || echo "$algo $a $s"
done | xargs -r -P "$JOBS" -L 1 sh -c 'python -m bandit.run --algo "$0" --alpha "$1" --seed "$2" --out '"$OUT"

echo "done: $(ls "$OUT"/*.npz | wc -l) result files in $OUT"
