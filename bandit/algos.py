"""Point-selection rules for the GP bandit.

Each rule sees the current posterior (mu, sigma) on the grid and returns the
index to query at round t (t starts at 1).
"""

import numpy as np

ALGOS = ("greedy", "gp-ucb", "eps-uniform", "eps-uncertainty")


def rand_argmax(v: np.ndarray, rng: np.random.Generator) -> int:
    """argmax with ties broken uniformly at random."""
    return int(rng.choice(np.flatnonzero(v == v.max())))


def epsilon(t: int, alpha: float) -> float:
    """Exploration probability eps_t = t^(2*alpha - 1), equal to 1 at t = 1."""
    return t ** (2 * alpha - 1)


def select(algo: str, mu: np.ndarray, sigma: np.ndarray, t: int,
           rng: np.random.Generator, alpha: float = 1 / 3,
           ucb_beta: float = 2.0) -> int:
    if algo == "greedy":
        return rand_argmax(mu, rng)
    if algo == "gp-ucb":
        return rand_argmax(mu + ucb_beta * sigma, rng)

    if algo not in ALGOS:
        raise ValueError(f"unknown algo: {algo}")
    if rng.random() >= epsilon(t, alpha):
        return rand_argmax(mu, rng)  # exploit
    if algo == "eps-uniform":
        return int(rng.integers(len(mu)))
    return rand_argmax(sigma, rng)  # eps-uncertainty: most uncertain point
