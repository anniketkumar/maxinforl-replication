"""Run one (algo, alpha, seed) bandit experiment and save its regret.

Example:
    python -m bandit.run --algo eps-uncertainty --alpha 0.333 --seed 0
"""

import argparse
from pathlib import Path

import numpy as np

from bandit.algos import ALGOS, select
from bandit.gp import GridGP, rbf_kernel, sample_prior


def run(algo: str, alpha: float, seed: int, T: int = 2**15, n: int = 200,
        lengthscale: float = 0.1, noise_std: float = 0.1) -> dict:
    """Play T rounds on a fresh GP-sampled function; return per-round results."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    K = rbf_kernel(x, x, lengthscale)
    # f is drawn first, so the same seed gives the same function for every algo
    f = sample_prior(K, rng)
    gp = GridGP(K, noise_std)

    picks = np.empty(T, dtype=np.int64)
    for t in range(1, T + 1):
        i = select(algo, gp.mu, gp.sigma, t, rng, alpha)
        gp.update(i, f[i] + noise_std * rng.standard_normal())
        picks[t - 1] = i

    regret = f.max() - f[picks]  # noise-free instantaneous regret r_t
    return {"f": f, "picks": picks, "regret": regret}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=ALGOS, required=True)
    p.add_argument("--alpha", type=float, default=1 / 3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--T", type=int, default=2**15)
    p.add_argument("--out", type=Path, default=Path("results/bandit"))
    args = p.parse_args()

    out = run(args.algo, args.alpha, args.seed, args.T)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.algo}_a{args.alpha:.3f}_s{args.seed}.npz"
    np.savez(path, alpha=args.alpha, seed=args.seed, **out)
    print(f"{path}  R_T = {out['regret'].sum():.1f}")


if __name__ == "__main__":
    main()
