"""Pendulum figures and tables.

Figures 3-5 compare the methods (scripts/run_phase2.sh main K); Figures 6-7
look at how well the ensemble's uncertainty tracks its error for 2, 5 and 10
members (P = 5 comes from the main runs, P = 2 and 10 from `ensemble K`).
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
ENSEMBLE_SIZES = {2: "tab:orange", 5: "tab:red", 10: "tab:purple"}
CALIB_STEP = 50_000  # checkpoint used for the calibration curves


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


def figure3(runs: dict, out: Path, tag: str = "") -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for m, (label, color) in METHODS.items():
        steps = runs[m]["step"][0] / 1000
        ret = runs[m]["eval_return"]
        solved = (ret[:, -3:].mean(1) >= SOLVED).sum()
        mean, se = mean_se(ret)
        ax.plot(steps, mean, color=color, label=f"{label}  ({solved}/{len(ret)} solved)")
        ax.fill_between(steps, mean - se, mean + se, color=color, alpha=0.2, lw=0)
    ax.set(xlabel="env steps (thousands)", ylabel="evaluation return",
           title="Sparse pendulum swing-up" + (f", {tag.strip('_').replace('K', 'K = ')}" if tag else ""))
    ax.legend(fontsize=8, loc="center right")
    save(fig, out, f"fig3_pendulum_returns{tag}")


def figure4(results: Path, out: Path, frac: dict, tag: str = "") -> None:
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
    save(fig, out, f"fig4_pendulum_coverage{tag}")


def figure5(runs: dict, out: Path, tag: str = "") -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    steps = runs["auto"]["step"][0] / 1000
    a2 = runs["auto"]["alpha2"]
    for seed_curve in a2:
        ax.plot(steps, seed_curve, color="tab:red", lw=0.8, alpha=0.3)
    ax.plot(steps, a2.mean(0), color="tab:red", lw=2, label="mean over seeds")
    ax.set(xlabel="env steps (thousands)", ylabel="α₂", yscale="log",
           title="Auto-tuned bonus weight")
    ax.legend(fontsize=8)
    save(fig, out, f"fig5_pendulum_alpha2{tag}")


def load_calibration(folders) -> dict:
    """{P: {key: array of shape (seeds, ...)}} from the *_calib.npz files of auto runs."""
    out = {}
    for P in ENSEMBLE_SIZES:
        files = sorted(f for d in folders for f in d.glob(f"auto_K*_P{P}_s*_calib.npz"))
        data = [np.load(f) for f in files]
        out[P] = {k: np.stack([d[k] for d in data]) for k in data[0].files}
    return out


def figure6(calib: dict, out: Path) -> None:
    """Spearman rho between the bonus and the actual error, over training."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for P, color in ENSEMBLE_SIZES.items():
        steps = calib[P]["step"][0] / 1000
        for test_set, ls in (("uniform", "-"), ("policy", "--")):
            mean, se = mean_se(calib[P][f"{test_set}_rho"])
            ax.plot(steps, mean, color=color, ls=ls,
                    label=f"P = {P}, {'uniform' if test_set == 'uniform' else 'on-policy'}")
            ax.fill_between(steps, mean - se, mean + se, color=color, alpha=0.15, lw=0)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="env steps (thousands)", ylabel="Spearman ρ (bonus vs squared error)",
           title="Does disagreement track the model's error?")
    ax.legend(fontsize=7, ncol=3, loc="lower center")
    save(fig, out, "fig6_uncertainty_rho")


def figure7(calib: dict, out: Path) -> None:
    """RMSE vs predicted std on the uniform test set at CALIB_STEP.

    Even a perfect ensemble (members = posterior samples) has error of its mean
    about sqrt((P + 1) / (P - 1)) times the members' spread; dashed lines.
    """
    fig, ax = plt.subplots(figsize=(5, 4.5))
    lims = []
    for P, color in ENSEMBLE_SIZES.items():
        i = list(calib[P]["step"][0]).index(CALIB_STEP)
        std = calib[P]["uniform_std_bins"][:, i].mean(0)
        rmse = calib[P]["uniform_rmse_bins"][:, i].mean(0)
        ax.plot(std, rmse, "o-", color=color, ms=4, label=f"P = {P}")
        lims += [std.min(), std.max(), rmse.max()]
        x = np.array([std.min(), std.max()])
        ax.plot(x, np.sqrt((P + 1) / (P - 1)) * x, color=color, ls="--", lw=0.8)
    x = np.array([min(lims), max(lims)])
    ax.plot(x, x, "k-", lw=0.8, label="y = x (calibrated)")
    ax.set(xscale="log", yscale="log", xlabel="predicted std (members' spread)",
           ylabel="RMSE of the ensemble mean",
           title=f"Calibration at {CALIB_STEP // 1000}k steps (uniform states)")
    ax.legend(fontsize=8)
    save(fig, out, "fig7_uncertainty_calibration")


def ensemble_table(folders, calib: dict) -> None:
    print(f"\n{'P':>3s} {'final return':>16s} {'solved':>7s} {'rho uniform':>13s} "
          f"{'rho on-policy':>15s} {'final alpha2':>13s}")
    for P in ENSEMBLE_SIZES:
        files = sorted(f for d in folders for f in d.glob(f"auto_K*_P{P}_s*.csv"))
        runs = [np.genfromtxt(f, delimiter=",", names=True) for f in files]
        ret = np.stack([r["eval_return"] for r in runs])
        a2 = np.array([r["alpha2"][-1] for r in runs])
        solved = (ret[:, -3:].mean(1) >= SOLVED).sum()
        # rho averaged over all checkpoints from 20k on, then over seeds
        rho = {t: mean_se(calib[P][f"{t}_rho"][:, 1:].mean(1)) for t in ("uniform", "policy")}
        r_mean, r_se = mean_se(ret[:, -1])
        print(f"{P:3d} {r_mean:8.1f} ± {r_se:5.1f} {solved:>4d}/{len(ret)} "
              f"{rho['uniform'][0]:7.2f} ± {rho['uniform'][1]:.2f} "
              f"{rho['policy'][0]:9.2f} ± {rho['policy'][1]:.2f} "
              f"{a2.mean():8.3f} ± {a2.std(ddof=1) / np.sqrt(len(a2)):.3f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results/phase2/main"))
    p.add_argument("--ensemble", type=Path, default=Path("results/phase2/ensemble"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--tag", default="", help="suffix for figure names, e.g. _K0.1")
    p.add_argument("--no-ensemble", action="store_true", help="skip Figures 6-7")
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

    figure3(runs, args.out, args.tag)
    figure4(args.results, args.out, frac, args.tag)
    figure5(runs, args.out, args.tag)
    if args.no_ensemble:
        return

    folders = (args.results, args.ensemble)
    calib = load_calibration(folders)
    ensemble_table(folders, calib)
    figure6(calib, args.out)
    figure7(calib, args.out)


if __name__ == "__main__":
    main()
