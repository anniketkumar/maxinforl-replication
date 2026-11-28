"""Does ensemble disagreement track the model's actual error?

At each checkpoint we build two fresh test sets, one from uniformly random
states and one from the current policy, and measure:
  - Spearman rho between the bonus I(s, a) and the squared error of the
    ensemble's mean prediction (summed over outputs, standardised space);
  - a calibration curve: RMSE vs predicted std, over 10 equal-size bins of
    all (transition, output) pairs.
"""

import numpy as np
import torch
from scipy.stats import spearmanr

from rl.ensemble import Ensemble
from rl.envs import make_env
from rl.sac import SAC


def uniform_transitions(env, n: int, rng: np.random.Generator):
    """One step from n random states (theta ~ U(-pi, pi), thetadot ~ U(-8, 8))."""
    data = []
    for _ in range(n):
        env.reset()
        pend = env.unwrapped
        pend.state = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(-8, 8)])
        obs = pend._get_obs()
        act = rng.uniform(-1, 1, size=1).astype(np.float32)
        next_obs, rew, *_ = env.step(act)
        data.append((obs, act, next_obs, rew))
    return [np.array(x, dtype=np.float32) for x in zip(*data)]


def policy_transitions(agent: SAC, env, episodes: int, seed: int):
    """All transitions from full episodes of the current (stochastic) policy."""
    data = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            act = agent.act(obs)
            next_obs, rew, terminated, truncated, _ = env.step(act)
            data.append((obs, act, next_obs, rew))
            obs, done = next_obs, terminated or truncated
    return [np.array(x, dtype=np.float32) for x in zip(*data)]


def calibration_curve(std: np.ndarray, err: np.ndarray, bins: int = 10):
    """Sort by predicted std, split into equal-size bins; return (mean std, RMSE) per bin."""
    order = np.argsort(std.ravel())
    std_bins = np.array_split(std.ravel()[order], bins)
    err_bins = np.array_split(err.ravel()[order], bins)
    return (np.array([s.mean() for s in std_bins]),
            np.array([np.sqrt(np.mean(e**2)) for e in err_bins]))


@torch.no_grad()
def evaluate_model(ensemble: Ensemble, obs, act, next_obs, rew) -> dict:
    """Spearman rho and calibration curve of the ensemble on one test set."""
    dev = ensemble.in_mean.device
    preds = ensemble(torch.as_tensor(obs, device=dev), torch.as_tensor(act, device=dev))
    target = np.concatenate([next_obs - obs, rew[:, None]], axis=1)
    target = (torch.as_tensor(target, device=dev) - ensemble.out_mean) / ensemble.out_std

    err = (preds.mean(0) - target).cpu().numpy()  # error of the ensemble mean
    std = preds.std(0, correction=0).cpu().numpy()  # members' spread
    ig = ensemble.info_gain(torch.as_tensor(obs, device=dev),
                            torch.as_tensor(act, device=dev)).cpu().numpy()
    std_bins, rmse_bins = calibration_curve(std, err)
    return {"rho": spearmanr(ig, (err**2).sum(1)).statistic,
            "std_bins": std_bins, "rmse_bins": rmse_bins}


class CalibrationLog:
    """Runs the checks at each checkpoint and saves them to an .npz."""

    def __init__(self, path, action_cost: float, seed: int, n: int = 2000):
        self.path, self.n = path, n
        self.env = make_env(action_cost)
        self.env.reset(seed=seed)
        self.rng = np.random.default_rng(seed + 1)
        self.rows = []

    def __call__(self, step: int, agent: SAC, ensemble: Ensemble) -> dict:
        sets = {"uniform": uniform_transitions(self.env, self.n, self.rng),
                "policy": policy_transitions(agent, self.env, self.n // 200,
                                             seed=20_000 + step)}
        res = {name: evaluate_model(ensemble, *data) for name, data in sets.items()}
        self.rows.append((step, res))
        np.savez(self.path, step=[s for s, _ in self.rows],
                 **{f"{name}_{key}": [r[name][key] for _, r in self.rows]
                    for name in sets for key in ("rho", "std_bins", "rmse_bins")})
        return res
