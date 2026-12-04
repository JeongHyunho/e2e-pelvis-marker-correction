from pathlib import Path

import pytest

from e2e_pelvis.data import load_trial
from e2e_pelvis.physics import Physics

FIXTURE = Path(__file__).parent / 'data' / 'P1_day1'      # first 6 s of trial P1_day1


@pytest.fixture(scope='session')
def trial():
    return load_trial(FIXTURE)


@pytest.fixture(scope='session')
def physics(trial):
    return Physics(trial.model_path, 'cpu', ik_max_iters=50)
