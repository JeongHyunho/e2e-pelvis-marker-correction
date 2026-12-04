import csv
import math

import pytest
import torch

from e2e_pelvis.data import feature_statistics
from e2e_pelvis.evaluate import evaluate_trial, summarize
from e2e_pelvis.tcn import MarkerCorrectionTCN, load_model
from e2e_pelvis.train import IK_MAX_ITERS, TrainingData, end_to_end_loss, train

CONFIG = {
    'feature_set': 'residual_knee',
    'model': {'hidden_dim': 8, 'num_layers': 2, 'kernel_size': 3, 'dropout': 0.0},
    'training': {'seed': 0, 'epochs': 2, 'window_size': 200, 'window_stride': 100, 'batch_size': 2,
                 'learning_rate': 1e-3, 'weight_decay': 1e-4, 'grad_clip_norm': 1.0,
                 'lr_reduce_factor': 0.5, 'lr_reduce_patience': 5},
    'loss': {'type': 'end_to_end', 'torque': True, 'torque_warmup_epochs': 1, 'smoothness_weight': 0.005},
}


def test_loss_gradients(trial):
    mean, std = feature_statistics([trial], 'residual_knee')
    data = TrainingData([trial], 'residual_knee', mean, std, {}, 'cpu')
    torch.manual_seed(0)
    model = MarkerCorrectionTCN(len(mean), **CONFIG['model'])
    batch, physics = data.batch([(0, 0), (0, 300)], 200)
    assert physics.ik.max_iters == IK_MAX_ITERS

    angle_only = end_to_end_loss(model, batch, physics, 0.0, torque_weight=0.0)
    assert angle_only['torque'].item() == 0.0
    grad_angle = torch.autograd.grad(angle_only['loss'], list(model.parameters()))

    both = end_to_end_loss(model, batch, physics, 0.0, torque_weight=1.0)
    assert both['torque'].item() > 0.0
    grad_both = torch.autograd.grad(both['loss'], list(model.parameters()))

    for g_angle, g_both in zip(grad_angle, grad_both):
        assert torch.isfinite(g_both).all() and g_angle.abs().max() > 0
    # the moment term changes the output layer gradient
    assert not torch.allclose(grad_angle[-2], grad_both[-2], rtol=1e-3)


@pytest.mark.parametrize('loss', [CONFIG['loss'], {'type': 'marker', 'smoothness_weight': 0.0}])
def test_train_and_evaluate(trial, physics, tmp_path, loss):
    config = {**CONFIG, 'loss': loss}
    best = train(config, [trial], [trial], tmp_path, 'cpu')
    assert math.isfinite(best['S'])
    with open(tmp_path / 'log.csv', newline='') as f:
        log = list(csv.DictReader(f))
    assert [int(r['epoch']) for r in log] == [0, 1]
    assert best['S'] == min(float(r['S']) for r in log)
    assert float(log[0]['train_loss']) > 0 and int(log[0]['skipped_batches']) == 0
    assert float(log[0]['S']) != float(log[1]['S'])

    summary = summarize(evaluate_trial(trial, physics, {'trained': load_model(tmp_path / 'best.pt')}, 'cpu'))
    assert len(summary) == 8
    for row in summary:
        assert row['no_landmark_mean'] > 0 and math.isfinite(row['corrected_mean'])
        assert math.isfinite(row['reduction_pct'])
