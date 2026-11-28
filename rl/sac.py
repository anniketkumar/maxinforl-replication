"""Soft Actor-Critic: tanh-Gaussian actor, twin critics, automatic entropy tuning."""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


def mlp(n_in: int, n_out: int, hidden: int = 256) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, n_out))


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim)

    def forward(self, obs: torch.Tensor):
        """Sample a = tanh(u), u ~ N(mean, std); return (a, log pi(a|s), tanh(mean))."""
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp()
        u = mean + std * torch.randn_like(mean)
        a = torch.tanh(u)
        # Gaussian log-density, corrected for the tanh squashing
        log_prob = torch.distributions.Normal(mean, std).log_prob(u)
        log_prob = (log_prob - torch.log(1 - a.pow(2) + 1e-6)).sum(-1)
        return a, log_prob, torch.tanh(mean)


class TwinQ(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1)
        self.q2 = mlp(obs_dim + act_dim, 1)

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def min(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return torch.min(*self(obs, act))


def polyak(net: nn.Module, target: nn.Module, tau: float) -> None:
    """target <- tau * net + (1 - tau) * target"""
    with torch.no_grad():
        for p, p_targ in zip(net.parameters(), target.parameters()):
            p_targ.lerp_(p, tau)


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, size: int, device: torch.device):
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.act = np.zeros((size, act_dim), dtype=np.float32)
        self.rew = np.zeros(size, dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.term = np.zeros(size, dtype=np.float32)
        self.size, self.n, self.device = size, 0, device

    def add(self, obs, act, rew, next_obs, terminated) -> None:
        i = self.n % self.size
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.term[i] = next_obs, terminated
        self.n += 1

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict:
        idx = rng.integers(min(self.n, self.size), size=batch_size)
        batch = dict(obs=self.obs[idx], act=self.act[idx], rew=self.rew[idx],
                     next_obs=self.next_obs[idx], term=self.term[idx])
        return {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}


class SAC:
    """SAC, optionally with an intrinsic critic for the information-gain bonus.

    With intrinsic=True the actor maximises Q_ext + w * Q_int + alpha * entropy.
    The bonus weight w is either fixed (bonus_weight) or, with auto_bonus=True,
    tuned as alpha2 so the policy stays at least as informative as a slowly
    updated copy of itself (the target policy).
    """

    def __init__(self, obs_dim: int, act_dim: int, device: torch.device,
                 intrinsic: bool = False, bonus_weight: float = 0.0,
                 auto_bonus: bool = False,
                 gamma: float = 0.99, tau: float = 0.005, lr_actor: float = 3e-4,
                 lr_critic: float = 1e-3, lr_alpha: float = 3e-4,
                 int_std_momentum: float = 0.99):
        self.gamma, self.tau = gamma, tau
        self.actor = Actor(obs_dim, act_dim).to(device)
        self.critic = TwinQ(obs_dim, act_dim).to(device)
        self.critic_targ = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.zeros(1, device=device, requires_grad=True)
        self.target_entropy = -float(act_dim)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr_alpha)

        self.intrinsic = intrinsic
        self.bonus_weight = bonus_weight
        if intrinsic:
            self.critic_int = TwinQ(obs_dim, act_dim).to(device)
            self.critic_int_targ = copy.deepcopy(self.critic_int).requires_grad_(False)
            self.critic_int_opt = torch.optim.Adam(self.critic_int.parameters(), lr=lr_critic)
            self.int_std = None  # running std of the raw bonus
            self.int_std_momentum = int_std_momentum

        self.auto_bonus = auto_bonus
        if auto_bonus:
            self.actor_targ = copy.deepcopy(self.actor).requires_grad_(False)
            self.log_alpha2 = torch.zeros(1, device=device, requires_grad=True)  # alpha2 = 1
            self.alpha2_opt = torch.optim.Adam([self.log_alpha2], lr=lr_alpha)

    @property
    def alpha(self) -> float:
        return self.log_alpha.exp().item()

    @property
    def w(self) -> float:
        """Current weight on the intrinsic critic."""
        return self.log_alpha2.exp().item() if self.auto_bonus else self.bonus_weight

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs = torch.as_tensor(obs, dtype=torch.float32,
                              device=self.log_alpha.device).unsqueeze(0)
        a, _, a_det = self.actor(obs)
        return (a_det if deterministic else a)[0].cpu().numpy()

    @staticmethod
    def _td_step(critic: TwinQ, opt, b: dict, y: torch.Tensor) -> None:
        q1, q2 = critic(b["obs"], b["act"])
        loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    def update_critic(self, b: dict) -> None:
        """Soft TD target: r + gamma * (min Q_targ(s', a') - alpha * log pi(a'|s'))."""
        with torch.no_grad():
            a2, logp2, _ = self.actor(b["next_obs"])
            q_next = self.critic_targ.min(b["next_obs"], a2) - self.alpha * logp2
            y = b["rew"] + self.gamma * (1 - b["term"]) * q_next
        self._td_step(self.critic, self.critic_opt, b, y)

    def update_intrinsic_critic(self, b: dict, info_gain: torch.Tensor) -> None:
        """TD update on r_int = I / running_std(I), with no entropy term.

        info_gain is I(s, a) for the batch, computed with the current ensemble
        (not stored in the buffer, since it goes stale as the model learns).
        """
        std = info_gain.std().item()
        m = self.int_std_momentum
        self.int_std = std if self.int_std is None else m * self.int_std + (1 - m) * std
        with torch.no_grad():
            a2, _, _ = self.actor(b["next_obs"])
            q_next = self.critic_int_targ.min(b["next_obs"], a2)
            y = info_gain / (self.int_std + 1e-8) + self.gamma * (1 - b["term"]) * q_next
        self._td_step(self.critic_int, self.critic_int_opt, b, y)

    def actor_loss(self, obs: torch.Tensor):
        """mean of alpha * log pi(a|s) - min Q_ext(s, a) - w * min Q_int(s, a)."""
        a, logp, _ = self.actor(obs)
        loss = self.log_alpha.exp().detach() * logp - self.critic.min(obs, a)
        if self.intrinsic:
            loss = loss - self.w * self.critic_int.min(obs, a)
        return loss.mean(), logp

    def update_actor(self, b: dict) -> None:
        """One actor step, then one step on alpha towards the target entropy."""
        loss, logp = self.actor_loss(b["obs"])
        self.actor_opt.zero_grad()
        loss.backward()
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha.exp() * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

    def update_alpha2(self, obs: torch.Tensor, ensemble) -> None:
        """Lagrangian step on the constraint E_pi[I] >= E_target_pi[I].

        If the current policy is less informative than the target policy,
        alpha2 goes up (more pressure to explore); otherwise it drifts down.
        Then the target policy moves towards the current one.
        """
        with torch.no_grad():
            a, _, _ = self.actor(obs)
            a_targ, _, _ = self.actor_targ(obs)
            # same normalisation as the intrinsic reward
            gap = (ensemble.info_gain(obs, a) - ensemble.info_gain(obs, a_targ)).mean()
            gap = gap / (self.int_std + 1e-8)
        loss = self.log_alpha2.exp() * gap
        self.alpha2_opt.zero_grad()
        loss.backward()
        self.alpha2_opt.step()
        polyak(self.actor, self.actor_targ, self.tau)

    def update_targets(self) -> None:
        polyak(self.critic, self.critic_targ, self.tau)
        if self.intrinsic:
            polyak(self.critic_int, self.critic_int_targ, self.tau)
