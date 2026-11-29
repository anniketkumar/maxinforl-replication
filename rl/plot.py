"""Figures 3-5 for the pendulum runs, plus a results table.

Run after scripts/run_phase2.sh main K:
    python -m rl.plot
"""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = {  # file prefix -> (label, colour)
    "sac": ("SAC", "tab:gray"),
    "fixed0.1": ("SAC + bonus, λ = 0.1", "tab:cyan"),
    "fixed1": ("SAC + bonus, λ = 1", "tab:blue"),
    "auto": ("MaxInfoSAC (auto α₂)", "tab:red"),
}
SOLVED = 100.0  # mean return over the last 3 evaluations
COVERAGE_STEPS = 20_000
GRID = 30


def load(results: Path) -> dict:
    """{method: {column: array of shape (seeds, evals)}}, seeds in file order."""
    runs = defaultdict(list)
    for f in sorted(results.glob("*.csv")):
        runs[f.stem.split("_K")[0]].append(
            np.genfromtxt(f, delimiter=",", names=True))
    return {m: {c: np.stack([r[c] for r in rs]) for c in rs[0].dtype.names}
            for m, rs in runs.items()}


def mean_se(x: np.ndarray):
    return x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))


def coverage(obs: np.ndarray):
    """2-D histogram of visited (theta, thetadot) and the fraction of cells hit."""
    theta = np.arctan2(obs[:, 1], obs[:, 0])
    H, _, _ = np.histogram2d(theta, obs[:, 2], bins=GRID,
                             range=[[-np.pi, np.pi], [-8, 8]])
    return H, (H > 0).mean()


def save(fig, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure3(runs: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for m, (label, color) in METHODS.items():
        steps = runs[m]["step"][0] / 1000
        ret = runs[m]["eval_return"]
        solved = (ret[:, -3:].mean(1) >= SOLVED).sum()
        mean, se = mean_se(ret)
        ax.plot(steps, mean, color=color, label=f"{label}  ({solved}/{len(ret)} solved)")
        ax.fill_between(steps, mean - se, mean + se, color=color, alpha=0.2, lw=0)
    ax.set(xlabel="env steps (thousands)", ylabel="evaluation return",
           title="Sparse pendulum swing-up")
    ax.legend(fontsize=8, loc="center right")
    save(fig, out, "fig3_pendulum_returns")


def figure4(results: Path, out: Path, frac: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, m in zip(axes, ("sac", "auto")):
        obs = np.load(sorted(results.glob(f"{m}_K*_s0_obs.npz"))[0])["obs"]
        H, _ = coverage(obs[:COVERAGE_STEPS])
        ax.imshow(np.log1p(H.T), origin="lower", aspect="auto", cmap="viridis",
                  extent=[-np.pi, np.pi, -8, 8])
        f_mean, f_se = frac[m]
        ax.set(title=f"{METHODS[m][0]}: {100 * f_mean:.0f} ± {100 * f_se:.0f}% of cells",
               xlabel="θ (0 = upright)")
    axes[0].set_ylabel("θ̇")
    fig.suptitle(f"States visited in the first {COVERAGE_STEPS // 1000}k steps "
                 f"(seed 0, log counts; % over seeds on a {GRID}×{GRID} grid)", fontsize=10)
    save(fig, out, "fig4_pendulum_coverage")


def figure5(runs: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    steps = runs["auto"]["step"][0] / 1000
    a2 = runs["auto"]["alpha2"]
    for seed_curve in a2:
        ax.plot(steps, seed_curve, color="tab:red", lw=0.8, alpha=0.3)
    ax.plot(steps, a2.mean(0), color="tab:red", lw=2, label="mean over seeds")
    ax.set(xlabel="env steps (thousands)", ylabel="α₂", yscale="log",
           title="Auto-tuned bonus weight")
    ax.legend(fontsize=8)
    save(fig, out, "fig5_pendulum_alpha2")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results/phase2/main"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs = load(args.results)
    frac = {}
    print(f"{'method':24s} {'final return':>16s} {'solved':>7s} {'coverage':>14s}")
    for m, (label, _) in METHODS.items():
        ret = runs[m]["eval_return"]
        f = [coverage(np.load(path)["obs"][:COVERAGE_STEPS])[1]
             for path in sorted(args.results.glob(f"{m}_K*_obs.npz"))]
        frac[m] = mean_se(np.array(f))
        r_mean, r_se = mean_se(ret[:, -1])
        solved = (ret[:, -3:].mean(1) >= SOLVED).sum()
        print(f"{label:24s} {r_mean:8.1f} ± {r_se:5.1f} {solved:>4d}/{len(ret)} "
              f"{100 * frac[m][0]:8.1f} ± {100 * frac[m][1]:.1f}%")

    figure3(runs, args.out)
    figure4(args.results, args.out, frac)
    figure5(runs, args.out)


if __name__ == "__main__":
    main()
