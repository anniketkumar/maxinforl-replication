# Exploration via information gain

Small, self-contained experiments with directed exploration, following MaxInfoRL
(Sukhija, Coros, Krause, Abbeel & Sferrazza, ICLR 2025, [arXiv:2412.12098](https://arxiv.org/abs/2412.12098)):
an ε-greedy Gaussian-process bandit, and SAC with an ensemble information-gain bonus on a sparse pendulum.

- **Bandit:** with ε_t = t^(2α−1), ε-greedy's regret grows like T^(2α) (measured 0.51–0.90 for α = 0.26–0.45).
  For α < 1/3 that is well below the T^(1−α) term in the paper's bound. GP-UCB grows like T^0.31.
- **Pendulum:** MaxInfoSAC (auto-tuned bonus) solves 5/5 seeds and plain SAC 0/5. In the first 20k steps it
  visits 92% of a 30×30 grid of (θ, θ̇) against SAC's 20%.
  The same holds with an action cost (K = 0.1), where a fixed bonus weight of 1 never settles.
- **Ensemble size:** the bonus rank-correlates with the model's real error (Spearman ρ ≈ 0.6 on random states,
  0.4 on the agent's own states). Two members still explore well, but are up to ~30× overconfident where they think they are sure.

## Setup

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## Layout

```
bandit/    GP posterior on a grid, selection rules, runner, slope fits and plots
rl/        sparse pendulum, dynamics ensemble, SAC (+ intrinsic critic, auto α₂),
           training loop, calibration checks, plots
scripts/   run_bandit.sh, run_phase2.sh (pilot | main K | ensemble K)
results/   CSV logs and calibration files of the runs below (large .npz files are not committed)
figures/   all figures, PNG + PDF
tests/     unit tests
report/    short write-up (report.pdf)
```

## Reproduce

| What | Command | Time |
|---|---|---|
| Bandit runs (280) | `scripts/run_bandit.sh` | ~4 min on 4 cores |
| Figures 1–2, exponent table | `python -m bandit.plot` | ~15 s |
| SAC check on the original Pendulum | `python -m rl.train --dense --steps 30000` | ~3 min |
| Pilot for the action cost K | `scripts/run_phase2.sh pilot` | ~40 min on 4 cores |
| Main pendulum runs (20) | `scripts/run_phase2.sh main 0` | ~3 h on 4 cores |
| Same at K = 0.1 (Figure 3 only) | `OUT=results/phase2/main_K0.1 scripts/run_phase2.sh main 0.1`, then `python -m rl.plot --results results/phase2/main_K0.1 --tag _K0.1 --no-ensemble` | ~3 h on 4 cores |
| Ensemble-size runs (10) | `scripts/run_phase2.sh ensemble 0` | ~2.5 h on 4 cores |
| Figures 3–7, tables | `python -m rl.plot` | ~1 min |

The run scripts use one thread per run and run as many in parallel as there are cores (`JOBS=n` to change),
and they skip finished runs, so they can be restarted. A GPU does not help much: the networks are tiny.
Figure 4 needs the visited-state files (`*_obs.npz`), which are only produced by a fresh run.

## Bandit

A 1-D GP bandit: 200 grid points in [0, 1], RBF kernel (lengthscale 0.1), true function drawn from the prior,
observation noise 0.1, T = 32,768 rounds, 20 seeds. The posterior is updated exactly with rank-one updates.
`eps-uncertainty` is the algorithm of the paper's Theorem A.1: with probability ε_t = t^(2α−1) query the
point of highest posterior std, otherwise the highest posterior mean. `eps-uniform` explores uniformly instead.

The regret exponent is the slope of log W(t) against log t, where W(t) = R_2t − R_t over doubling windows
from t = 512. This removes the constant offset from early regret, which would bias a direct fit.
Error bars are bootstrap standard deviations over seeds.

![Figure 1](figures/fig1_bandit_regret.png)

**Figure 1.** Cumulative regret at α = 1/3 (mean ± SE over 20 seeds). Both ε-greedy variants grow like t^(2/3);
GP-UCB grows far more slowly; greedy gets stuck on most seeds.

![Figure 2](figures/fig2_bandit_exponents.png)

**Figure 2.** Measured exponent against α. Both ε-greedy rules sit on 2α, also below α = 1/3 where the
theorem's bound is 1 − α.

| α | eps-uncertainty | eps-uniform | 2α | bound max(2α, 1 − α) |
|---|---|---|---|---|
| 0.26 | 0.512 ± 0.015 | 0.519 ± 0.015 | 0.52 | 0.74 |
| 0.30 | 0.581 ± 0.009 | 0.593 ± 0.015 | 0.60 | 0.70 |
| 0.333 | 0.655 ± 0.009 | 0.661 ± 0.011 | 0.67 | 0.67 |
| 0.40 | 0.796 ± 0.005 | 0.798 ± 0.004 | 0.80 | 0.80 |
| 0.45 | 0.895 ± 0.003 | 0.901 ± 0.003 | 0.90 | 0.90 |
| 0.499 | 1.000 ± 0.000 | 1.001 ± 0.001 | 1.00 | 1.00 |

GP-UCB (μ + 2σ): 0.306 ± 0.079. Greedy: 1.000 ± 0.000.

## Pendulum

Gymnasium's `Pendulum-v1` with actions in [−1, 1] (scaled to the ±2 torque), the pole starting hanging down,
and a sparse reward: 1 when within 30° of upright, minus K·a². The motor cannot lift the pole directly,
so the agent has to swing up, and random actions almost never get there.

Methods, all on the same SAC code (tanh-Gaussian actor, twin critics, auto-tuned entropy weight α₁):

- **SAC**: no bonus.
- **SAC + bonus (fixed λ)**: the actor maximises Q_ext + λ·Q_int + α₁·entropy, where Q_int is a separate critic
  trained on the information gain I(s, a) = Σ_j log(1 + σ_j²/σ²) of a 5-member dynamics ensemble (σ = 10⁻³),
  normalised by a running std.
- **MaxInfoSAC (auto α₂)**: as above with weight α₂, tuned so that the policy's expected information gain stays
  at least that of a slowly updated copy of itself (the target policy).

100k environment steps, 5k random warm-up steps, 5 seeds. "Solved" means a mean evaluation return of at least 100
over the last 3 evaluations (balancing scores about 150; swinging through the top scores 20–40).

**SAC check.** On the original dense `Pendulum-v1` (random start, original reward) the same SAC reaches an
evaluation return of −124 after 10k steps and −142 after 30k, with the pole upright 88% of the time (an untrained
policy scores about −1,600; log in `results/phase2/sanity`). So SAC's zero on the sparse task is a failure to
explore, not a broken agent.

**Choosing K.** The rule, fixed before the pilot, was: the smallest K at which SAC fails on both seeds and the
bonus succeeds. SAC never found the reward at any K, so K = 0.

| K | SAC, seed 0 | SAC, seed 1 | fixed bonus λ = 1 (final / best) |
|---|---|---|---|
| 0 | 0.0 | 0.0 | 152.8 / 153.2 |
| 0.05 | 0.0 | 0.0 | 31.2 / 146.6 |
| 0.1 | 0.0 | 0.0 | 18.2 / 145.5 |
| 0.2 | 0.0 | 0.0 | 21.1 / 142.9 |

Final evaluation return after 50k steps. With an action cost, the fixed bonus learns to balance and then
keeps exploring away from it. (The K = 0 bonus run in this pilot was made before a fix to the ensemble's
target scaling; the SAC runs do not use the ensemble.)

![Figure 3](figures/fig3_pendulum_returns.png)

**Figure 3.** Evaluation return (mean ± SE, 5 seeds). SAC never leaves 0. The auto-tuned bonus and λ = 0.1
solve every seed; λ = 1 learns to balance but keeps leaving the top to explore.

![Figure 4](figures/fig4_pendulum_coverage.png)

**Figure 4.** States visited in the first 20k steps (seed 0). SAC stays near the bottom; MaxInfoSAC covers
almost the whole (θ, θ̇) plane.

![Figure 5](figures/fig5_pendulum_alpha2.png)

**Figure 5.** α₂ during training: it falls steadily from 1 to about 0.13 on every seed as the model becomes certain.

| Method | Final return | Solved | Grid cells visited (first 20k steps) |
|---|---|---|---|
| SAC | 0.0 ± 0.0 | 0/5 | 19.8 ± 1.1% |
| SAC + bonus, λ = 0.1 | 156.2 ± 0.1 | 5/5 | 90.4 ± 0.4% |
| SAC + bonus, λ = 1 | 65.4 ± 19.1 | 1/5 | 92.9 ± 0.1% |
| MaxInfoSAC (auto α₂) | 155.8 ± 0.2 | 5/5 | 92.0 ± 0.4% |

**Extra run with an action cost, K = 0.1.** Added after the main results; it was not part of the plan fixed
before the runs. With an action cost, doing nothing is a local optimum and every bit of exploration costs reward,
so it is a harder test of how the bonus weight is set. Same 20 runs, same settings.

![Figure 3, K = 0.1](figures/fig3_pendulum_returns_K0.1.png)

| Method | Final return | Solved | First evaluation ≥ 100 |
|---|---|---|---|
| SAC | 0.0 ± 0.0 | 0/5 | never |
| SAC + bonus, λ = 0.1 | 146.8 ± 1.9 | 5/5 | 20–25k steps |
| SAC + bonus, λ = 1 | 93.5 ± 23.0 | 1/5 | 15–20k steps |
| MaxInfoSAC (auto α₂) | 150.4 ± 0.3 | 5/5 | 15k steps on every seed |

SAC learns to apply no torque at all (return exactly 0: no reward, no cost). MaxInfoSAC again solves every seed
and is the quickest to balance; α₂ follows the same decay as at K = 0 and ends at 0.133 ± 0.004. λ = 1 balances
early, then falls back below a return of 20 at some point on all 5 seeds and never settles. λ = 0.1 also solves
every seed, just 5–10k steps later. So the action cost confirms that a large fixed weight cannot settle, but it
does not separate the auto-tuned weight from a well-chosen small fixed one. The ensemble's ρ is about the same as
at K = 0 (0.64 on random states, 0.46 on-policy). State coverage was not measured for this batch (the
visited-state files were not kept).

## Is the uncertainty any good?

The bonus can only be as good as the ensemble's uncertainty. Every 10k steps, two fresh test sets are built:
2,000 one-step transitions from uniformly random states, and 10 episodes of the current policy. On each,
Spearman ρ is measured between the bonus and the squared error of the ensemble mean (standardised outputs),
and a calibration curve compares RMSE with the members' spread. MaxInfoSAC was run with 2, 5 and 10 members.

![Figure 6](figures/fig6_uncertainty_rho.png)

**Figure 6.** ρ during training (mean ± SE). The bonus tracks the error clearly on random states and less well
on the agent's own states. Two members rank errors worse; 5 and 10 are nearly the same.

![Figure 7](figures/fig7_uncertainty_calibration.png)

**Figure 7.** RMSE against predicted std at 50k steps, random states. Dashed lines: √((P+1)/(P−1)) × std, the
error expected even if the members were exact posterior samples. With 2 members the error at low predicted std is
about 30× the spread, far beyond that factor; 5 and 10 members are slightly cautious there. All are about
2× overconfident in the most uncertain bin.

| Members P | Final return | Solved | ρ, random states | ρ, on-policy | Final α₂ |
|---|---|---|---|---|---|
| 2 | 153.1 ± 0.8 | 5/5 | 0.47 ± 0.01 | 0.31 ± 0.02 | 0.330 ± 0.012 |
| 5 | 155.8 ± 0.2 | 5/5 | 0.61 ± 0.01 | 0.44 ± 0.02 | 0.132 ± 0.005 |
| 10 | 155.9 ± 0.3 | 5/5 | 0.64 ± 0.01 | 0.42 ± 0.04 | 0.099 ± 0.007 |

ρ is averaged over the checkpoints from 20k steps on. With 2 members α₂ ends about 3× higher: the noisier
bonus keeps the information constraint from relaxing.

## Predictions vs outcomes

Written down before the runs.

| # | Prediction | Outcome |
|---|---|---|
| P1 | `eps-uncertainty` exponent ≈ 2α | Yes (table above) |
| P2 | every ε-greedy exponent ≤ max(2α, 1 − α) | Yes, within error |
| P3 | for α < 1/3, the exponent is clearly below 1 − α | Yes: 0.51 vs 0.74 at α = 0.26 |
| P4 | `gp-ucb` exponent well below 1/2 | Yes: 0.31 ± 0.08 |
| P5 | `greedy` gets stuck on some seeds | Yes, on most: only 5 of 20 seeds end with R_T below 2,300; exponent 1.00 |
| P6 | `eps-uniform` ≈ `eps-uncertainty` | Yes, in 1-D |
| P7 | MaxInfoSAC solves most seeds, SAC few or none | Yes: 5/5 vs 0/5 |
| P8 | λ = 0.1 behaves like SAC; λ = 1 explores but scores lower late than auto | Half wrong: λ = 0.1 solves 5/5. λ = 1 does keep exploring (65 vs 156) |
| P9 | MaxInfoSAC covers far more of (θ, θ̇) early on | Yes: 92% vs 20% |
| P10 | shape of α₂ over training | Not recorded in advance. Observed: a steady, roughly exponential decay |
| P11 | ρ clearly positive on random states, lower on-policy | Yes: ≈ 0.6 vs 0.4 |
| P12 | 2 members give noisier bonuses and lower ρ | Yes: 0.47 vs 0.61 |
| P13 | 2 members still mostly explore fine | Yes: 5/5 solved |

## Differences from the paper

- One environment of my own (a sparse Gymnasium pendulum) instead of the paper's benchmark tasks; K = 0 in the main runs, plus one extra batch at K = 0.1.
- A deliberate change: the paper's MaxInfoSAC puts α₂·I into a single soft critic, like the entropy term. Here the
  bonus has its own critic Q_int and the actor uses Q_ext + α₂·Q_int. This is the same objective for a fixed weight,
  and keeps the critics consistent when α₂ changes. The paper's ε-MaxInfoRL variant (Section 3.1) also trains
  separate extrinsic and intrinsic critics.
- The α₂ update follows the paper's Lagrangian (Eqs. 10–11): the loss is α₂·(E_π[I] − E_π̄[I]), and the target
  policy π̄ is updated like a target critic (Polyak, τ = 0.005). The initial value α₂ = 1 and its learning rate
  (Adam, 3·10⁻⁴) are my choices.
- The noise level σ = 10⁻³ is applied to standardised outputs, and the intrinsic reward is divided by a running
  std of the bonus (the paper normalises it without giving details).
- Ensemble size (5 by default) and all other hyperparameters are my own choices; 100k steps per run.
- Bandit: the theorem assumes a function with bounded RKHS norm; here it is drawn from the GP prior on a grid,
  with the kernel and noise level known. GP-UCB uses a fixed β = 2 rather than the theoretical schedule.

## Limitations

- One small, deterministic environment and 5 seeds per method. With no action cost, plain SAC never sees a
  reward at all, so it is a clean but extreme test of exploration.
- The calibration test on random states includes states the agent never needs to model.
- The bandit is 1-D, where uniform exploration covers the space as well as directed exploration.

## References

- B. Sukhija, S. Coros, A. Krause, P. Abbeel, C. Sferrazza. *MaxInfoRL: Boosting exploration in reinforcement
  learning through information gain maximization.* ICLR 2025.
- N. Srinivas, A. Krause, S. Kakade, M. Seeger. *Gaussian Process Optimization in the Bandit Setting.* ICML 2010.
- T. Haarnoja et al. *Soft Actor-Critic Algorithms and Applications.* 2018.
- B. Lakshminarayanan, A. Pritzel, C. Blundell. *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* NeurIPS 2017.

## Acknowledgements

I used Claude Code as a coding assistant while building this project.

## License

MIT
