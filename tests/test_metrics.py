import numpy as np
import pytest

from e2e_pelvis.metrics import phase_max_rmse

TIME = np.arange(1000) * 0.01
STRIDES = [(1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]


def test_worst_bin():
    error = np.full(len(TIME), 0.5)
    for start in (100, 200, 300):
        error[start + 40:start + 45] = 3.0          # 40% to 45% of each stride
    rmse, phase, n = phase_max_rmse(error, TIME, STRIDES)
    assert rmse == pytest.approx(3.0, rel=1e-6)
    assert phase == 42.5 and n == 3


def test_mean_over_strides():
    error = np.zeros(len(TIME))
    for start, value in ((100, 1.0), (200, 2.0), (300, 6.0)):
        error[start + 70:start + 75] = value
    rmse, phase, _ = phase_max_rmse(error, TIME, STRIDES)
    assert rmse == pytest.approx(3.0, rel=1e-6)
    assert phase == 72.5


def test_empty_strides():
    error = np.ones(len(TIME))
    rmse, _, n = phase_max_rmse(error, TIME, STRIDES + [(50.0, 51.0)])
    assert n == 3 and rmse == pytest.approx(1.0)
    with pytest.raises(ValueError):
        phase_max_rmse(error, TIME, [(50.0, 51.0)])
