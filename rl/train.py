"""Train SAC (optionally with the information-gain bonus) and log evaluations to a CSV.

Examples:
    python -m rl.train --dense --steps 30000            # SAC sanity check
    python -m rl.train --K 0.1 --bonus fixed --lam 1.0  # sparse pendulum + fixed bonus
    python -m rl.train --K 0.1 --bonus auto             # MaxInfoSAC (auto-tuned alpha2)
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from rl.calibration import CalibrationLog
from rl.ensemble import Ensemble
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


def run_name(args) -> str:
    if args.dense:
        method = "sac-dense"
    else:
        method = {"none": "sac", "fixed": f"fixed{args.lam:g}", "auto": "auto"}[args.bonus]
    return f"{method}_K{args.K:g}_P{args.P}_s{args.seed}"


def train(args) -> Path:
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = make_env(args.K, args.dense)
    eval_env = make_env(args.K, args.dense)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    use_bonus = args.bonus != "none"
    agent = SAC(obs_dim, act_dim, device, intrinsic=use_bonus, bonus_weight=args.lam,
                auto_bonus=args.bonus == "auto")
    ensemble = Ensemble(obs_dim, act_dim, P=args.P).to(device) if use_bonus else None
    buffer = ReplayBuffer(obs_dim, act_dim, args.steps, device)

    name = run_name(args)
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / f"{name}.csv"
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    # alpha2 is the bonus weight w: tuned for auto, lambda for fixed, 0 without a bonus
    log.writerow(["step", "eval_return", "eval_upright_frac", "alpha1", "alpha2",
                  "mean_info_gain", "ensemble_mse"])
    info_gains, model_losses = [], []  # since the last evaluation
    if use_bonus:
        calibration = CalibrationLog(args.out / f"{name}_calib.npz", args.K, args.seed)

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
            if use_bonus:
                # refresh on the first update, then every 1000 steps
                if (step - args.warmup - 1) % 1000 == 0:
                    ensemble.refresh_normalisation(buffer)
                model_losses.append(ensemble.train_step(buffer, rng))
            agent.update_critic(batch)
            if use_bonus:
                ig = ensemble.info_gain(batch["obs"], batch["act"])
                info_gains.append(ig.mean().item())
                agent.update_intrinsic_critic(batch, ig)
            if step % 2 == 0:
                agent.update_actor(batch)
                if agent.auto_bonus:
                    agent.update_alpha2(batch["obs"], ensemble)
            agent.update_targets()

        if step % args.eval_every == 0:
            ret, up = evaluate(agent, eval_env, args.eval_episodes, seed=10_000 + step)
            ig = np.mean(info_gains) if info_gains else np.nan
            mse = np.mean(model_losses) if model_losses else np.nan
            w = agent.w if use_bonus else 0.0
            log.writerow([step, ret, up, agent.alpha, w, ig, mse])
            log_file.flush()
            info_gains, model_losses = [], []
            print(f"step {step:6d}  return {ret:8.1f}  upright {up:.2f}  "
                  f"alpha1 {agent.alpha:.3f}  alpha2 {w:.3f}  info gain {ig:6.2f}  "
                  f"model mse {mse:.4f}  ({time.time() - start:.0f}s)", flush=True)

        if use_bonus and step > args.warmup and step % args.calib_every == 0:
            res = calibration(step, agent, ensemble)
            print(f"  calibration: rho uniform {res['uniform']['rho']:.2f}, "
                  f"on-policy {res['policy']['rho']:.2f}", flush=True)

    log_file.close()
    np.savez(args.out / f"{name}_obs.npz", obs=buffer.obs[:buffer.n])
    return log_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--K", type=float, default=0.0, help="action cost")
    p.add_argument("--dense", action="store_true", help="original Pendulum-v1 reward")
    p.add_argument("--bonus", choices=["none", "fixed", "auto"], default="none")
    p.add_argument("--lam", type=float, default=1.0, help="fixed bonus weight")
    p.add_argument("--P", type=int, default=5, help="ensemble size")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--warmup", type=int, default=5_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=5_000)
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--calib-every", type=int, default=10_000)
    p.add_argument("--out", type=Path, default=Path("results/phase2"))
    train(p.parse_args())


if __name__ == "__main__":
    main()
