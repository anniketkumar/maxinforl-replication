import numpy as np
import pytest

from bandit.algos import epsilon, select


def two_peaks():
    """mu peaks at index 10, sigma at index 150."""
    mu, sigma = np.zeros(200), np.zeros(200)
    mu[10], sigma[150] = 1.0, 1.0
    return mu, sigma


def test_greedy_is_argmax_mu():
    rng = np.random.default_rng(0)
    mu = rng.standard_normal(200)
    sigma = rng.random(200)
    assert select("greedy", mu, sigma, 1, rng) == np.argmax(mu)


def test_gp_ucb_is_argmax_upper_bound():
    rng = np.random.default_rng(0)
    mu = rng.standard_normal(200)
    sigma = rng.random(200)
    assert select("gp-ucb", mu, sigma, 1, rng) == np.argmax(mu + 2 * sigma)


@pytest.mark.parametrize("algo", ["greedy", "gp-ucb"])
def test_ties_broken_at_random(algo):
    rng = np.random.default_rng(0)
    mu = np.zeros(200)
    sigma = np.ones(200)
    picks = [select(algo, mu, sigma, 1, rng) for _ in range(2000)]
    # 2000 uniform draws from 200 points should hit nearly all of them
    assert len(set(picks)) > 190


def test_epsilon_schedule():
    assert epsilon(1, 1 / 3) == 1.0
    assert epsilon(1000, 1 / 3) == pytest.approx(0.1)
    assert epsilon(100, 0.3) > epsilon(1000, 0.3)


def test_eps_uncertainty_explores_by_max_sigma():
    rng = np.random.default_rng(0)
    mu, sigma = two_peaks()
    picks = np.array([select("eps-uncertainty", mu, sigma, t, rng, alpha=1 / 3)
                      for t in range(1, 5001)])
    assert set(picks) == {10, 150}
    # exploring rounds should match the expected sum of eps_t
    expected = sum(epsilon(t, 1 / 3) for t in range(1, 5001))
    assert abs((picks == 150).sum() - expected) < 4 * np.sqrt(expected)


@pytest.mark.parametrize("algo", ["eps-uniform", "eps-uncertainty"])
def test_alpha_near_half_explores_almost_always(algo):
    rng = np.random.default_rng(0)
    mu, sigma = two_peaks()
    picks = np.array([select(algo, mu, sigma, t, rng, alpha=0.499)
                      for t in range(1, 5001)])
    assert (picks != 10).mean() > 0.95


def test_unknown_algo():
    with pytest.raises(ValueError):
        select("ucb", np.zeros(3), np.ones(3), 1, np.random.default_rng(0))

