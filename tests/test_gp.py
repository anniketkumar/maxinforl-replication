import numpy as np

from bandit.gp import GridGP, rbf_kernel, sample_prior


def test_rank_one_update_matches_batch_posterior():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 200)
    K = rbf_kernel(x, x)
    noise_std = 0.1
    f = sample_prior(K, rng)

    # 30 random observations (repeated indices are allowed)
    idx = rng.integers(0, len(x), size=30)
    y = f[idx] + noise_std * rng.standard_normal(30)

    gp = GridGP(K, noise_std)
    for i, yi in zip(idx, y):
        gp.update(i, yi)

    # Textbook posterior: K_*X (K_XX + s^2 I)^-1 y and K - K_*X (K_XX + s^2 I)^-1 K_X*
    K_sx = K[:, idx]
    A = K[np.ix_(idx, idx)] + noise_std**2 * np.eye(30)
    mu = K_sx @ np.linalg.solve(A, y)
    Sigma = K - K_sx @ np.linalg.solve(A, K_sx.T)

    assert np.allclose(gp.mu, mu, atol=1e-6)
    assert np.allclose(gp.Sigma, Sigma, atol=1e-6)
    assert np.allclose(gp.sigma, np.sqrt(np.maximum(np.diag(Sigma), 0)), atol=1e-6)
