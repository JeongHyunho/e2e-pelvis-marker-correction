"""Check the released weights against the errors reported in the paper.

Needs data.zip and weights.zip unpacked into data/ and weights/ (or E2E_PELVIS_DATA and E2E_PELVIS_WEIGHTS set
to their folders); skipped otherwise. Takes a few minutes on a GPU.
"""
import csv
import os
from pathlib import Path

import pytest
import torch

from e2e_pelvis import configure_torch
from e2e_pelvis.data import list_trials, load_trial
from e2e_pelvis.evaluate import IK_MAX_ITERS, evaluate_trial, summarize
from e2e_pelvis.physics import Physics
from e2e_pelvis.tcn import load_model

ROOT = Path(__file__).parents[1]
DATA = Path(os.environ.get('E2E_PELVIS_DATA', ROOT / 'data'))
WEIGHTS = Path(os.environ.get('E2E_PELVIS_WEIGHTS', ROOT / 'weights'))
EXPECTED = Path(__file__).parent / 'expected_phase_max_summary.csv'


@pytest.mark.skipif(len(list(DATA.glob('*/markers.csv'))) != 13 or len(list(WEIGHTS.glob('*.pt'))) != 5,
                    reason='the released data and weights are not unpacked')
def test_reported_results():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    configure_torch()
    models = {p.stem: load_model(p, device) for p in sorted(WEIGHTS.glob('*.pt'))}
    rows = []
    for folder in list_trials(DATA):
        trial = load_trial(folder)
        rows += evaluate_trial(trial, Physics(trial.model_path, device, IK_MAX_ITERS), models, device)
    summary = {(s['quantity'], s['joint']): s for s in summarize(rows)}
    with open(EXPECTED, newline='') as f:
        expected = list(csv.DictReader(f))
    assert len(expected) == len(summary) == 8
    for row in expected:
        got = summary[(row['quantity'], row['joint'])]
        for column in ('no_landmark_mean', 'no_landmark_sd', 'corrected_mean', 'corrected_sd', 'reduction_pct'):
            assert got[column] == pytest.approx(float(row[column]), rel=2e-3), (row['quantity'], row['joint'], column)
