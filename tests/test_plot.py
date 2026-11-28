import numpy as np

from bandit.plot import window_slope


def test_window_slope_ignores_offset():
    t = np.arange(1, 2**15 + 1)
    for k in (0.5, 2 / 3, 0.9):
        R = 500.0 + 3.0 * t**k  # a large early offset must not bias the slope
        assert abs(window_slope(R) - k) < 1e-9


def test_window_slope_flat_regret_is_nan():
    R = np.full(2**15, 10.0)
    assert np.isnan(window_slope(R))
