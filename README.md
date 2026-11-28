# Exploration via information gain

Directed exploration through information gain, tried out in two small settings:

- **Bandit:** epsilon-greedy and GP-UCB on a 1-D Gaussian-process bandit, checking how regret scales with the exploration schedule.
- **Control:** SAC with an ensemble-disagreement bonus (and an auto-tuned bonus weight) on a sparse-reward pendulum swing-up.

The method follows MaxInfoRL (Sukhija et al., ICLR 2025, [arXiv:2412.12098](https://arxiv.org/abs/2412.12098)).

Work in progress.

## Setup

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## Layout

```
bandit/   GP bandit: posterior, selection rules, runner, plots
rl/       pendulum env, dynamics ensemble, SAC, training loop
tests/    unit tests
```

## License

MIT
