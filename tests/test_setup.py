import gymnasium as gym
import numpy as np


def test_pendulum_matches_assumptions():
    # The sparse pendulum wrapper relies on these Pendulum-v1 details.
    env = gym.make("Pendulum-v1")
    assert env.observation_space.shape == (3,)
    assert np.allclose(env.action_space.high, 2.0)
    assert env.spec.max_episode_steps == 200
    env.close()
