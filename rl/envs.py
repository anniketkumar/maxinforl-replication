"""Sparse-reward pendulum swing-up built on Gymnasium's Pendulum-v1.

The agent always acts in [-1, 1]; actions are scaled to Pendulum's +-2 torque.
"""

import gymnasium as gym
import numpy as np

UPRIGHT_COS = np.cos(np.pi / 6)  # within 30 degrees of upright


class SparsePendulum(gym.Wrapper):
    """Starts hanging down; reward is 1 when near upright, minus K * a^2.

    The motor is too weak to lift the pole directly, so the agent has to swing
    up, and the action cost makes "do nothing" (return 0) a tempting optimum.
    """

    def __init__(self, env: gym.Env, action_cost: float):
        super().__init__(env)
        self.action_cost = action_cost

    def reset(self, *, seed=None, options=None):
        _, info = self.env.reset(seed=seed, options=options)
        pend = self.env.unwrapped
        pend.state = np.array([np.pi + pend.np_random.uniform(-0.1, 0.1), 0.0])
        return pend._get_obs(), info

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        obs, _, terminated, truncated, info = self.env.step(action)
        theta = self.env.unwrapped.state[0]  # angle after the step, 0 = upright
        reward = float(np.cos(theta) >= UPRIGHT_COS)
        reward -= self.action_cost * float(np.sum(action**2))
        return obs, reward, terminated, truncated, info


def make_env(action_cost: float = 0.0, dense: bool = False) -> gym.Env:
    """Pendulum with actions in [-1, 1].

    dense=True keeps the original Pendulum-v1 (random start, original reward),
    which is used to sanity-check SAC.
    """
    one = np.ones(1, dtype=np.float32)
    env = gym.wrappers.RescaleAction(gym.make("Pendulum-v1"), -one, one)
    return env if dense else SparsePendulum(env, action_cost)
