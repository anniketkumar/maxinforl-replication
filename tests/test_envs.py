import gymnasium as gym
import numpy as np
import pytest

from rl.envs import make_env

K = 0.1


def test_reset_hangs_down():
    env = make_env(K)
    for seed in range(20):
        obs, _ = env.reset(seed=seed)
        assert obs[0] < -0.99  # cos(theta)
        assert obs[2] == 0.0


def test_zero_action_gives_zero_return():
    env = make_env(K)
    env.reset(seed=0)
    total, steps, done = 0.0, 0, False
    while not done:
        _, r, terminated, truncated, _ = env.step(np.zeros(1))
        assert not terminated  # episodes only end by the time limit
        total += r
        steps += 1
        done = truncated
    assert steps == 200
    assert total == 0.0


def test_rewards_in_range():
    env = make_env(K)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        _, r, _, truncated, _ = env.step(rng.uniform(-1, 1, size=1))
        assert -K <= r <= 1.0
        if truncated:
            env.reset()


def test_upright_gives_reward():
    env = make_env(K)
    env.reset(seed=0)
    env.unwrapped.state = np.array([0.0, 0.0])
    _, r, *_ = env.step(np.zeros(1))
    assert r == 1.0


def test_action_scaled_to_max_torque():
    env, raw = make_env(K), gym.make("Pendulum-v1")
    env.reset(seed=0)
    raw.reset(seed=0)
    raw.unwrapped.state = env.unwrapped.state.copy()
    obs, *_ = env.step(np.array([0.5]))
    obs_raw, *_ = raw.step(np.array([1.0]))
    assert np.allclose(obs, obs_raw)


def test_dense_is_original_pendulum():
    env, raw = make_env(dense=True), gym.make("Pendulum-v1")
    obs, _ = env.reset(seed=3)
    obs_raw, _ = raw.reset(seed=3)
    assert np.allclose(obs, obs_raw)  # same random start
    _, r, *_ = env.step(np.array([-1.0]))
    _, r_raw, *_ = raw.step(np.array([-2.0]))
    assert r == pytest.approx(r_raw)
