#!/usr/bin/env bash
# Pendulum runs.
#   scripts/run_phase2.sh pilot     # choose K: SAC (2 seeds) and fixed bonus (1 seed), 50k steps
#   scripts/run_phase2.sh main K    # 5 seeds each of SAC, fixed 0.1, fixed 1.0 and auto, 100k steps
#   scripts/run_phase2.sh ensemble K  # auto with 2 and 10 ensemble members, 5 seeds each
# Runs go in parallel (JOBS, default: number of cores), spread over the GPUs if
# there are any. Finished runs are skipped, so the script can be restarted.
# Results go to results/phase2/<mode> unless OUT is set.
set -euo pipefail
cd "$(dirname "$0")/.."

USAGE="usage: $0 pilot | main K | ensemble K"
MODE=${1:?$USAGE}
case $MODE in
  pilot) ;;
  main | ensemble) K=${2:?$USAGE} ;;
  *) echo "$USAGE" >&2; exit 1 ;;
esac
JOBS=${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
GPUS=$(nvidia-smi -L 2>/dev/null | wc -l || true)
export OMP_NUM_THREADS=1  # one thread per run; parallel runs do the rest

jobs() {
  if [[ $MODE == pilot ]]; then
    for K in 0 0.05 0.1 0.2; do
      echo "--K $K --steps 50000 --bonus fixed --lam 1.0 --seed 0"
      for s in 0 1; do echo "--K $K --steps 50000 --bonus none --seed $s"; done
    done
  elif [[ $MODE == ensemble ]]; then
    # P = 5 is the auto run from the main batch
    for s in 0 1 2 3 4; do
      for P in 2 10; do echo "--K $K --bonus auto --P $P --seed $s"; done
    done
  else
    for s in 0 1 2 3 4; do
      echo "--K $K --bonus auto --seed $s"
      echo "--K $K --bonus fixed --lam 1.0 --seed $s"
      echo "--K $K --bonus fixed --lam 0.1 --seed $s"
      echo "--K $K --bonus none --seed $s"
    done
  fi
}

OUT=${OUT:-results/phase2/$MODE}
mkdir -p "$OUT/logs"
echo "running $(jobs | wc -l) runs, $JOBS at a time, on ${GPUS:-0} GPU(s); logs in $OUT/logs"

# number the jobs so they can be spread over the GPUs
jobs | nl -w1 -s' ' | xargs -r -P "$JOBS" -L 1 bash -c '
  i=$0
  if (( '"${GPUS:-0}"' > 0 )); then export CUDA_VISIBLE_DEVICES=$(( i % '"${GPUS:-0}"' )); fi
  log='"$OUT"'/logs/$(echo "$@" | tr -d "-" | tr " " "_").log
  if grep -q "^done" "$log" 2>/dev/null; then exit 0; fi
  python -m rl.train "$@" --out '"$OUT"' > "$log" 2>&1 && echo done >> "$log"
  echo "finished: $*"
'

python -m rl.summarize "$OUT"
