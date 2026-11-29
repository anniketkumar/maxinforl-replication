"""Regret exponents and Figures 1-2 for the bandit runs.

Run after scripts/run_bandit.sh:
    python -m bandit.plot
"""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"greedy": "tab:gray", "gp-ucb": "tab:green",
          "eps-uniform": "tab:blue", "eps-uncertainty": "tab:red"}
WINDOW_STARTS = 2 ** np.arange(9, 15)  # t = 512, ..., 16384


def load(results: Path) -> dict:
    """{(algo, alpha): instantaneous regret, shape (seeds, T)}."""
    runs = defaultdict(list)
    for f in sorted(results.glob("*.npz")):
        algo, a, _ = f.stem.rsplit("_", 2)
        runs[algo, float(a[1:])].append(np.load(f)["regret"])
    return {k: np.stack(v) for k, v in runs.items()}


def window_slope(R: np.ndarray) -> float:
    """Exponent k of R_t ~ A + B t^k, from doubling windows W(t) = R_2t - R_t.

    The constant A cancels in W(t), so log W vs log t has slope exactly k.
    R[t - 1] is R_t. Returns nan if regret stopped growing (some W = 0).
    """
    W = R[2 * WINDOW_STARTS - 1] - R[WINDOW_STARTS - 1]
    if np.any(W <= 0):
        return np.nan
    return np.polyfit(np.log(WINDOW_STARTS), np.log(W), 1)[0]


def fit_exponent(regret: np.ndarray, n_boot: int = 1000, seed: int = 0):
    """Slope of the seed-mean cumulative regret, plus a bootstrap std over seeds."""
    R = np.cumsum(regret, axis=1)
    rng = np.random.default_rng(seed)
    boot = [window_slope(R[rng.integers(len(R), size=len(R))].mean(0))
            for _ in range(n_boot)]
    return window_slope(R.mean(0)), np.nanstd(boot)


def save(fig, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure1(runs: dict, out: Path, alpha: float = 0.333) -> None:
    """Cumulative regret vs t on log-log axes, mean +- SE over seeds."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    T = next(iter(runs.values())).shape[1]
    idx = np.unique(np.geomspace(1, T, 500).astype(int)) - 1  # log-spaced points keep the PDF small
    t = idx + 1
    for algo, color in COLORS.items():
        R = np.cumsum(runs[algo, alpha], axis=1)[:, idx]
        mean, se = R.mean(0), R.std(0, ddof=1) / np.sqrt(len(R))
        ax.plot(t, mean, color=color, label=algo)
        ax.fill_between(t, np.maximum(mean - se, 1e-3), mean + se,
                        color=color, alpha=0.2, lw=0)
    for k, name, ls in ((1 / 2, "1/2", ":"), (2 / 3, "2/3", "--")):
        ax.plot(t, 3 * t**k, color="k", ls=ls, lw=0.8, alpha=0.4,
                label=f"slope {name}")
    ax.set(xscale="log", yscale="log", xlabel="round t",
           ylabel="cumulative regret $R_t$", title=f"GP bandit, α = {alpha}")
    ax.legend(fontsize=8)
    save(fig, out, "fig1_bandit_regret")


def figure2(slopes: dict, out: Path) -> None:
    """Measured exponent vs alpha against the theorem's rates."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    a = np.linspace(0.25, 0.5, 100)
    ax.plot(a, np.maximum(2 * a, 1 - a), color="0.7", lw=3,
            label="max(2α, 1 − α)  (theorem)")
    ax.plot(a, 2 * a, "k--", lw=0.8, label="2α")
    for i, algo in enumerate(("eps-uniform", "eps-uncertainty")):
        pts = sorted((al, *s) for (al_g, al), s in slopes.items() if al_g == algo)
        al, k, err = np.array(pts).T
        ax.errorbar(al + (i - 0.5) * 0.004, k, yerr=err, fmt="o", ms=4,
                    capsize=2, color=COLORS[algo], label=algo)
    ax.set(xlabel="α", ylabel="measured regret exponent",
           title="Exponent from doubling windows")
    ax.legend(fontsize=8)
    save(fig, out, "fig2_bandit_exponents")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results/bandit"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs = load(args.results)
    slopes = {}
    print(f"{'algo':16s} {'alpha':>6s}  exponent")
    for (algo, alpha), regret in sorted(runs.items()):
        k, err = fit_exponent(regret)
        slopes[algo, alpha] = (k, err)
        shown = "no regret in late windows" if np.isnan(k) else f"{k:.3f} ± {err:.3f}"
        print(f"{algo:16s} {alpha:6.3f}  {shown}")

    figure1(runs, args.out)
    figure2({k: v for k, v in slopes.items() if k[0].startswith("eps")}, args.out)


if __name__ == "__main__":
    main()
