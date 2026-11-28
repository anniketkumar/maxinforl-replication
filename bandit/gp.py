"""Gaussian-process posterior on a fixed 1-D grid.

On a finite grid the GP is just a multivariate Gaussian, so we keep its mean
vector and covariance matrix and update both after every observation.
"""

import numpy as np


def rbf_kernel(x1: np.ndarray, x2: np.ndarray, lengthscale: float = 0.1,
               variance: float = 1.0) -> np.ndarray:
    """k(x, x') = variance * exp(-(x - x')^2 / (2 * lengthscale^2))."""
    sq_dist = (x1[:, None] - x2[None, :]) ** 2
    return variance * np.exp(-sq_dist / (2 * lengthscale**2))


def sample_prior(K: np.ndarray, rng: np.random.Generator,
                 jitter: float = 1e-6) -> np.ndarray:
    """One draw f ~ N(0, K), with a small jitter so the Cholesky succeeds."""
    L = np.linalg.cholesky(K + jitter * np.eye(len(K)))
    return L @ rng.standard_normal(len(K))


class GridGP:
    """Exact GP posterior over grid points, with known kernel and noise."""

    def __init__(self, K: np.ndarray, noise_std: float = 0.1):
        self.noise_var = noise_std**2
        self.mu = np.zeros(len(K))
        self.Sigma = K.copy()

    @property
    def sigma(self) -> np.ndarray:
        """Posterior std at every grid point (clipped at 0 for round-off)."""
        return np.sqrt(np.maximum(np.diag(self.Sigma), 0.0))

    def update(self, i: int, y: float) -> None:
        """Condition on a noisy observation y of f at grid index i.

        Rank-one form of the usual Gaussian conditioning: O(N^2), no inverse.
        """
        c = self.Sigma[:, i].copy()
        d = self.Sigma[i, i] + self.noise_var
        self.mu += c * (y - self.mu[i]) / d
        self.Sigma -= np.outer(c, c) / d
