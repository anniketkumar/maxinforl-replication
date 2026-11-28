import numpy as np
import pytest
import torch
from scipy.stats import spearmanr

from rl.calibration import calibration_curve, evaluate_model, uniform_transitions
from rl.ensemble import Ensemble
from rl.envs import make_env


@pytest.mark.filterwarnings("ignore:An input array is constant")  # rho is undefined here
def test_identical_members_have_zero_std():
    torch.manual_seed(0)
    ens = Ensemble(3, 1, P=5)
    with torch.no_grad():
        for p in ens.net.parameters():
            p.copy_(p[:1].expand_as(p))
    data = uniform_transitions(make_env(0.1), 200, np.random.default_rng(0))
    res = evaluate_model(ens, *data)
    assert np.all(res["std_bins"] == 0)


def test_calibrated_errors_lie_on_diagonal():
    rng = np.random.default_rng(0)
    std = rng.uniform(0.1, 2.0, size=100_000)
    err = rng.normal(0, std)  # errors drawn with exactly the predicted std
    std_bins, rmse_bins = calibration_curve(std, err)
    assert np.allclose(rmse_bins, std_bins, rtol=0.05)


def test_unrelated_errors_give_zero_rho():
    rng = np.random.default_rng(0)
    std = rng.uniform(0.1, 2.0, size=10_000)
    err = rng.normal(0, 1.0, size=10_000)
    assert abs(spearmanr(std, err**2).statistic) < 0.05
    _, rmse_bins = calibration_curve(std, err)
    assert np.allclose(rmse_bins, 1.0, rtol=0.1)  # flat curve
