import numpy as np
import torch

from rl.ensemble import Ensemble
from rl.envs import make_env
from rl.sac import ReplayBuffer


def transitions(n: int, max_speed: float, min_speed: float = 0.0, seed: int = 0):
    """n one-step transitions from random pendulum states with |thetadot| in range."""
    rng = np.random.default_rng(seed)
    env = make_env(action_cost=0.1)
    env.reset(seed=seed)
    buf = ReplayBuffer(3, 1, n, torch.device("cpu"))
    for _ in range(n):
        speed = rng.uniform(min_speed, max_speed) * rng.choice([-1, 1])
        env.unwrapped.state = np.array([rng.uniform(-np.pi, np.pi), speed])
        obs = env.unwrapped._get_obs()
        act = rng.uniform(-1, 1, size=1).astype(np.float32)
        next_obs, rew, *_ = env.step(act)
        buf.add(obs, act, rew, next_obs, False)
    return buf


def test_identical_members_give_zero_info_gain():
    torch.manual_seed(0)
    ens = Ensemble(3, 1, P=5)
    with torch.no_grad():
        for p in ens.net.parameters():
            p.copy_(p[:1].expand_as(p))
    ig = ens.info_gain(torch.randn(10, 3), torch.rand(10, 1))
    assert torch.all(ig == 0)


def test_disagreement_higher_out_of_distribution():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    train = transitions(2000, max_speed=1.0)
    ens = Ensemble(3, 1, P=5)
    ens.refresh_normalisation(train)
    for _ in range(1000):
        loss = ens.train_step(train, rng)
    assert loss < 0.05  # it actually fits the training data

    def mean_ig(buf):
        obs = torch.as_tensor(buf.obs)
        return ens.info_gain(obs, torch.as_tensor(buf.act)).mean().item()

    seen = mean_ig(transitions(500, max_speed=1.0, seed=1))
    unseen = mean_ig(transitions(500, max_speed=8.0, min_speed=6.0, seed=2))
    print(f"info gain: seen {seen:.1f}, unseen {unseen:.1f}")
    assert unseen > seen + 5


def test_constant_target_is_not_blown_up():
    # sparse reward with no successes yet: the reward column is all zeros
    torch.manual_seed(0)
    buf = transitions(500, max_speed=1.0)
    buf.rew[:] = 0.0
    ens = Ensemble(3, 1, P=5)
    ens.refresh_normalisation(buf)
    assert ens.out_std[-1] == 1.0

    # the first reward must not turn into a huge standardised target
    buf.rew[0] = 1.0
    loss = ens.train_step(buf, np.random.default_rng(0))
    assert loss < 10
