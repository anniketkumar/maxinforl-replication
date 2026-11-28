"""Print one line per run from the CSV logs in a results folder.

Example:
    python -m rl.summarize results/phase2/pilot
"""

import csv
import sys
from pathlib import Path


def summarize(folder: Path) -> None:
    print(f"{'run':28s} {'steps':>7s} {'final':>8s} {'best':>8s} "
          f"{'last3':>8s} {'upright':>8s} {'alpha2':>7s}")
    for path in sorted(folder.glob("*.csv")):
        rows = list(csv.DictReader(open(path)))
        if not rows:
            continue
        ret = [float(r["eval_return"]) for r in rows]
        last = rows[-1]
        print(f"{path.stem:28s} {int(last['step']):7d} {ret[-1]:8.1f} {max(ret):8.1f} "
              f"{sum(ret[-3:]) / len(ret[-3:]):8.1f} "
              f"{float(last['eval_upright_frac']):8.2f} {float(last['alpha2']):7.3f}")


if __name__ == "__main__":
    summarize(Path(sys.argv[1] if len(sys.argv) > 1 else "results/phase2"))
