"""Train SAC on the pendulum and log evaluations to a CSV.

Example (sanity check on the original dense Pendulum):
    python -m rl.train --dense --steps 30000 --seed 0
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from rl.envs import UPRIGHT_COS, make_env
from rl.sac import SAC, ReplayBuffer


def evaluate(agent: SAC, env, episodes: int, seed: int):
    """Mean return and fraction of steps near upright, with the deterministic policy."""
    returns, upright = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total, done = 0.0, False
        while not done:
            obs, r, terminated, truncated, _ = env.step(agent.act(obs, deterministic=True))
            total += r
            upright.append(obs[0] >= UPRIGHT_COS)
            done = terminated or truncated
        returns.append(total)
    return float(np.mean(returns)), float(np.mean(upright))


def train(args) -> Path:
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = make_env(args.K, args.dense)
    eval_env = make_env(args.K, args.dense)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    agent = SAC(obs_dim, act_dim, device)
    buffer = ReplayBuffer(obs_dim, act_dim, args.steps, device)

    name = f"sac{'-dense' if args.dense else ''}_K{args.K}_s{args.seed}"
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / f"{name}.csv"
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["step", "eval_return", "eval_upright_frac", "alpha1"])

    obs, _ = env.reset(seed=args.seed)
    start = time.time()
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            act = rng.uniform(-1, 1, size=act_dim).astype(np.float32)
        else:
            act = agent.act(obs)
        next_obs, rew, terminated, truncated, _ = env.step(act)
        # only true termination cuts the bootstrap; time-limit truncation does not
        buffer.add(obs, act, rew, next_obs, terminated)
        obs = env.reset()[0] if terminated or truncated else next_obs

        if step > args.warmup:
            batch = buffer.sample(args.batch_size, rng)
            agent.update_critic(batch)
            if step % 2 == 0:
                agent.update_actor(batch)
            agent.update_targets()

        if step % args.eval_every == 0:
            ret, up = evaluate(agent, eval_env, args.eval_episodes, seed=10_000 + step)
            log.writerow([step, ret, up, agent.alpha])
            log_file.flush()
            print(f"step {step:6d}  return {ret:8.1f}  upright {up:.2f}  "
                  f"alpha1 {agent.alpha:.3f}  ({time.time() - start:.0f}s)", flush=True)

    log_file.close()
    np.savez(args.out / f"{name}_obs.npz", obs=buffer.obs[:buffer.n])
    return log_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--K", type=float, default=0.0, help="action cost")
    p.add_argument("--dense", action="store_true", help="original Pendulum-v1 reward")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--warmup", type=int, default=5_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=5_000)
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--out", type=Path, default=Path("results/phase2"))
    train(p.parse_args())


if __name__ == "__main__":
    main()
