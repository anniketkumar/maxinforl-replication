"""Ensemble of dynamics models and the information-gain bonus.

Each member predicts (s' - s, r) from (s, a). Where the members disagree, the
model is uncertain, and visiting (s, a) is expected to be informative.
"""

import math

import numpy as np
import torch
import torch.nn as nn

from rl.sac import ReplayBuffer


class BatchedLinear(nn.Module):
    """P independent linear layers applied in one batched matmul."""

    def __init__(self, P: int, n_in: int, n_out: int):
        super().__init__()
        bound = 1 / math.sqrt(n_in)  # same range as nn.Linear's default init
        self.weight = nn.Parameter(torch.empty(P, n_in, n_out).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(P, 1, n_out).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [P, B, n_in] -> [P, B, n_out]
        return torch.baddbmm(self.bias, x, self.weight)


class Ensemble(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, P: int = 5, hidden: int = 256,
                 lr: float = 1e-3, noise_std: float = 1e-3):
        super().__init__()
        n_in, n_out = obs_dim + act_dim, obs_dim + 1
        self.P, self.noise_var = P, noise_std**2
        self.net = nn.Sequential(BatchedLinear(P, n_in, hidden), nn.ReLU(),
                                 BatchedLinear(P, hidden, hidden), nn.ReLU(),
                                 BatchedLinear(P, hidden, n_out))
        # input/target statistics, refreshed from the replay buffer
        self.register_buffer("in_mean", torch.zeros(n_in))
        self.register_buffer("in_std", torch.ones(n_in))
        self.register_buffer("out_mean", torch.zeros(n_out))
        self.register_buffer("out_std", torch.ones(n_out))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)

    @staticmethod
    def _data(buffer: ReplayBuffer, idx: np.ndarray):
        """Inputs (s, a) and targets (s' - s, r) for the given buffer indices."""
        x = np.concatenate([buffer.obs[idx], buffer.act[idx]], axis=-1)
        y = np.concatenate([buffer.next_obs[idx] - buffer.obs[idx],
                            buffer.rew[idx][..., None]], axis=-1)
        return x, y

    def refresh_normalisation(self, buffer: ReplayBuffer) -> None:
        x, y = self._data(buffer, np.arange(min(buffer.n, buffer.size)))
        for name, v in (("in", x), ("out", y)):
            v = torch.as_tensor(v, device=self.in_mean.device)
            getattr(self, f"{name}_mean").copy_(v.mean(0))
            std = v.std(0)
            # a constant column (e.g. reward before the pole has ever been upright)
            # is left unscaled; dividing by ~0 would blow up the first nonzero target
            getattr(self, f"{name}_std").copy_(torch.where(std > 1e-6, std, torch.ones_like(std)))

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Standardised predictions of every member.

        obs, act: [B, dim] (shared by all members) or [P, B, dim] (one batch each).
        Returns [P, B, obs_dim + 1].
        """
        x = (torch.cat([obs, act], dim=-1) - self.in_mean) / self.in_std
        if x.dim() == 2:
            x = x.expand(self.P, *x.shape)
        return self.net(x)

    def train_step(self, buffer: ReplayBuffer, rng: np.random.Generator,
                   batch_size: int = 256) -> float:
        """One Adam step on the MSE in standardised space.

        Each member gets its own minibatch, which (with its own init) is what
        keeps the members from agreeing everywhere.
        """
        idx = rng.integers(min(buffer.n, buffer.size), size=(self.P, batch_size))
        x, y = (torch.as_tensor(v, device=self.in_mean.device)
                for v in self._data(buffer, idx))
        obs_dim = buffer.obs.shape[1]
        pred = self(x[..., :obs_dim], x[..., obs_dim:])
        loss = ((pred - (y - self.out_mean) / self.out_std) ** 2).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return loss.item()

    @torch.no_grad()
    def info_gain(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """I(s, a) = sum_j log(1 + var_j / noise_var), var_j = ensemble variance of output j."""
        var = self(obs, act).var(dim=0, correction=0)
        return torch.log1p(var / self.noise_var).sum(-1)
