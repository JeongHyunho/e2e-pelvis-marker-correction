"""Train the marker correction network end to end through IK and inverse dynamics.

    python -m e2e_pelvis.train --config configs/residual_knee.yaml --train <dir> --val <dir> --out <dir>

After each epoch the network is scored on the validation trials by S = A/A0 + T/T0, the mean squared errors of
joint angles (A) and joint moments (T) divided by their values without correction. The best weights are saved to
<out>/best.pt.
"""

import argparse
import csv
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

from . import configure_torch
from .data import PELVIS_MARKERS, Trial, feature_statistics, list_trials, load_trial, model_inputs, to_tensor
from .physics import Physics
from .tcn import MarkerCorrectionTCN, save_model

# Coordinates that enter the losses and the validation score.
LOSS_COORDINATES = ['hip_flexion_r', 'hip_flexion_l', 'hip_adduction_r', 'hip_adduction_l',
                    'hip_rotation_r', 'hip_rotation_l', 'knee_angle_r', 'knee_angle_l',
                    'ankle_angle_r', 'ankle_angle_l']
IK_MAX_ITERS = 20           # evaluate.py uses 50
VALIDATION_CHUNK = 1000     # frames per IK and inverse dynamics call in validation
VALIDATION_CHUNKS_PER_CALL = 16
_TRIAL_ARRAYS = ('q_full_marker', 'q_no_landmark', 'pelvis_markers', 'body_markers',
                 'grf_right', 'grf_left', 'cop_right', 'cop_left')


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    configure_torch()


class TrainingData:
    """Arrays and physics of a set of trials."""

    def __init__(self, trials: Sequence[Trial], feature_set: str, mean: np.ndarray, std: np.ndarray,
                 physics: Dict[Path, Physics], device: str):
        self.device = device
        self.trials = list(trials)
        self.arrays = []
        for trial in trials:
            features, heading = model_inputs(trial, feature_set, mean, std)
            self.arrays.append({'features': features, 'heading': heading,
                                **{k: getattr(trial, k) for k in _TRIAL_ARRAYS}})
        for trial in trials:
            if trial.model_path not in physics:
                physics[trial.model_path] = Physics(trial.model_path, device, IK_MAX_ITERS)
        self.physics = [physics[trial.model_path] for trial in trials]
        self.model_paths = list(dict.fromkeys(trial.model_path for trial in trials))

    def windows(self, size: int, stride: int) -> List[Tuple[int, int]]:
        """(trial index, first frame) of every full window."""
        return [(i, start) for i, a in enumerate(self.arrays)
                for start in range(0, len(a['features']) - size + 1, stride)]

    def epoch_batches(self, windows: Sequence[Tuple[int, int]], batch_size: int, seed: int, epoch: int
                      ) -> List[List[Tuple[int, int]]]:
        """Shuffled batches for one epoch. Each batch holds windows of a single model (one IK call per batch)."""
        rng = np.random.default_rng([seed, epoch])
        batches: List[List[Tuple[int, int]]] = []
        for path in self.model_paths:
            group = [w for w in windows if self.trials[w[0]].model_path == path]
            order = rng.permutation(len(group))
            batches += [[group[k] for k in order[i:i + batch_size]] for i in range(0, len(group), batch_size)]
        return [batches[i] for i in rng.permutation(len(batches))]

    def batch(self, windows: Sequence[Tuple[int, int]], size: int) -> Tuple[Dict[str, torch.Tensor], Physics]:
        tensors = {k: torch.stack([torch.from_numpy(self.arrays[i][k][s:s + size]) for i, s in windows]
                                  ).to(self.device) for k in self.arrays[0]}
        return tensors, self.physics[windows[0][0]]

    def trial(self, index: int) -> Tuple[Dict[str, torch.Tensor], Physics]:
        return {k: to_tensor(v, self.device) for k, v in self.arrays[index].items()}, self.physics[index]


def _grf(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: batch[k] for k in ('grf_right', 'grf_left', 'cop_right', 'cop_left')}


def smoothness(delta: torch.Tensor) -> torch.Tensor:
    """Mean squared second difference of the marker offsets along time."""
    return ((delta[:, 2:] - 2 * delta[:, 1:-1] + delta[:, :-2]) ** 2).mean()


def end_to_end_loss(model: torch.nn.Module, batch: Dict[str, torch.Tensor], physics: Physics,
                    smoothness_weight: float, torque_weight: float) -> Dict[str, torch.Tensor]:
    """Joint angle loss plus, if torque_weight > 0, joint moment loss."""
    q_gt = batch['q_full_marker']
    joints = [physics.coord_names.index(n) for n in LOSS_COORDINATES]
    delta = model(batch['features'], batch['heading'])
    B, T, _ = delta.shape
    corrected = batch['pelvis_markers'] + delta.reshape(B, T, len(PELVIS_MARKERS), 3)
    q, _ = physics.solve_ik(batch['body_markers'], corrected, batch['q_no_landmark'], requires_grad=True)

    angle = ((q[..., joints] - q_gt[..., joints]) ** 2).mean()
    smooth = smoothness(delta)
    loss = angle + smoothness_weight * smooth
    torque = torch.zeros((), device=delta.device)
    if torque_weight > 0:
        tau = physics.moments(q, **_grf(batch))
        with torch.no_grad():
            tau_gt = physics.moments(q_gt, **_grf(batch))
        m = physics.moments.margin              # frames affected by the padded edges of the low-pass
        mass = torch.tensor(physics.body_mass, device=tau.device)
        torque = ((tau[:, m:T - m, joints] / mass - tau_gt[:, m:T - m, joints] / mass) ** 2).mean()
        loss = loss + torque_weight * torque
    return {'loss': loss, 'angle': angle, 'torque': torque, 'smooth': smooth}


def marker_loss(model: torch.nn.Module, batch: Dict[str, torch.Tensor], physics: Physics,
                smoothness_weight: float) -> Dict[str, torch.Tensor]:
    """Loss of the non-diff variant: distance to the pelvis markers at the ground-truth pose, without IK."""
    delta = model(batch['features'], batch['heading'])
    B, T, _ = delta.shape
    corrected = batch['pelvis_markers'] + delta.reshape(B, T, len(PELVIS_MARKERS), 3)
    with torch.no_grad():
        target = physics.fk(batch['q_full_marker'])[:, :, physics.pelvis_marker_index]
    marker = torch.nn.functional.mse_loss(corrected, target)
    smooth = smoothness(delta)
    return {'loss': marker + smoothness_weight * smooth, 'marker': marker, 'smooth': smooth}


@torch.no_grad()
def validation_errors(model: Optional[torch.nn.Module], data: TrainingData) -> Tuple[float, float]:
    """Mean squared errors of joint angles (A) and moments (T) on whole trials; model=None gives A0 and T0.

    Trials are processed in chunks of VALIDATION_CHUNK frames, without the frames near the chunk edges.
    """
    if model is not None:
        model.eval()
    sq_angle = np.zeros(len(LOSS_COORDINATES))
    sq_torque = np.zeros(len(LOSS_COORDINATES))
    n_frames = 0
    for index in range(len(data.trials)):
        t, physics = data.trial(index)
        joints = [physics.coord_names.index(n) for n in LOSS_COORDINATES]
        margin = physics.moments.margin
        n = len(t['features'])
        markers = t['pelvis_markers']
        if model is not None:
            delta = model(t['features'].unsqueeze(0), t['heading'].unsqueeze(0))[0]
            if not bool(torch.isfinite(delta).all()):
                return float('nan'), float('nan')
            markers = markers + delta.reshape(n, len(PELVIS_MARKERS), 3)

        by_length: Dict[int, List[int]] = {}
        for start in range(0, n, VALIDATION_CHUNK):
            length = min(VALIDATION_CHUNK, n - start)
            if length > 2 * margin:
                by_length.setdefault(length, []).append(start)
        for length in sorted(by_length, reverse=True):
            starts = by_length[length]
            for i in range(0, len(starts), VALIDATION_CHUNKS_PER_CALL):
                group = starts[i:i + VALIDATION_CHUNKS_PER_CALL]

                def chunks(x: torch.Tensor) -> torch.Tensor:
                    return torch.stack([x[s:s + length] for s in group])

                q, _ = physics.solve_ik(chunks(t['body_markers']), chunks(markers), chunks(t['q_no_landmark']))
                grf = {k: chunks(v) for k, v in _grf(t).items()}
                q_gt = chunks(t['q_full_marker'])
                tau = physics.moments(q, **grf)
                tau_gt = physics.moments(q_gt, **grf)
                scored = slice(margin, length - margin)
                err_a = (q[:, scored][..., joints] - q_gt[:, scored][..., joints]).double()
                err_t = ((tau[:, scored][..., joints] / physics.body_mass).double()
                         - (tau_gt[:, scored][..., joints] / physics.body_mass).double())
                sq_angle += (err_a ** 2).reshape(-1, len(joints)).sum(dim=0).cpu().numpy()
                sq_torque += (err_t ** 2).reshape(-1, len(joints)).sum(dim=0).cpu().numpy()
                n_frames += len(group) * (length - 2 * margin)
    count = n_frames * len(LOSS_COORDINATES)
    return float(sq_angle.sum() / count), float(sq_torque.sum() / count)


def train(config: Dict, train_trials: Sequence[Trial], val_trials: Sequence[Trial], out: Path,
          device: str) -> Dict:
    """Train with a config from configs/. Returns the log row of the best epoch."""
    tr, loss_cfg, arch = config['training'], config['loss'], config['model']
    feature_set = config['feature_set']
    if loss_cfg['type'] not in ('end_to_end', 'marker'):
        raise ValueError(f"loss.type must be 'end_to_end' or 'marker', not {loss_cfg['type']!r}")
    end_to_end = loss_cfg['type'] == 'end_to_end'
    seed_everything(tr['seed'])
    mean, std = feature_statistics(train_trials, feature_set)
    physics: Dict[Path, Physics] = {}
    train_data = TrainingData(train_trials, feature_set, mean, std, physics, device)
    val_data = TrainingData(val_trials, feature_set, mean, std, physics, device)
    windows = train_data.windows(tr['window_size'], tr['window_stride'])
    if not windows:
        raise ValueError('no training trial is longer than window_size')

    model = MarkerCorrectionTCN(len(mean), **arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr['learning_rate'], weight_decay=tr['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=tr['lr_reduce_factor'], patience=tr['lr_reduce_patience'])

    a0, t0 = validation_errors(None, val_data)
    # weight the moment term so that both terms are equal without correction
    torque_weight = a0 / t0 if end_to_end and loss_cfg['torque'] else 0.0
    print(f'uncorrected validation errors: A0 {a0:.4e} rad^2, T0 {t0:.4e} (N m/kg)^2', flush=True)

    out.mkdir(parents=True, exist_ok=True)
    best: Dict = {'S': math.inf}
    log: List[Dict] = []
    for epoch in range(tr['epochs']):
        model.train()
        w_torque = torque_weight if torque_weight and epoch >= loss_cfg['torque_warmup_epochs'] else 0.0
        totals = {k: 0.0 for k in (('loss', 'angle', 'torque', 'smooth') if end_to_end
                                   else ('loss', 'marker', 'smooth'))}
        n_batches = n_skipped = 0
        for batch_windows in train_data.epoch_batches(windows, tr['batch_size'], tr['seed'], epoch):
            batch, batch_physics = train_data.batch(batch_windows, tr['window_size'])
            optimizer.zero_grad()
            if end_to_end:
                terms = end_to_end_loss(model, batch, batch_physics, loss_cfg['smoothness_weight'], w_torque)
            else:
                terms = marker_loss(model, batch, batch_physics, loss_cfg['smoothness_weight'])
            if not math.isfinite(terms['loss'].item()):
                n_skipped += 1
                continue
            terms['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=tr['grad_clip_norm'])
            optimizer.step()
            for k, v in terms.items():
                totals[k] += v.item()
            n_batches += 1

        a, t = validation_errors(model, val_data)
        score = a / a0 + t / t0
        row = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'],
               **{f'train_{k}': v / max(n_batches, 1) for k, v in totals.items()},
               'skipped_batches': n_skipped, 'A': a, 'T': t, 'S': score}
        log.append(row)
        with open(out / 'log.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
            writer.writeheader()
            writer.writerows(log)
        print(', '.join(f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}' for k, v in row.items()),
              flush=True)
        if not math.isfinite(score):
            break
        scheduler.step(score)
        if score < best['S']:
            best = row
            save_model(out / 'best.pt', model, arch, feature_set, mean, std)

    if 'epoch' not in best:
        raise RuntimeError('no finite validation score; best.pt not written')
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--train', type=Path, required=True, help='folder of training trials')
    parser.add_argument('--val', type=Path, required=True, help='folder of validation trials')
    parser.add_argument('--out', type=Path, required=True, help='folder for best.pt and log.csv')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    best = train(config, [load_trial(p) for p in list_trials(args.train)],
                 [load_trial(p) for p in list_trials(args.val)], args.out, args.device)
    print(f"best epoch {best['epoch']}: S {best['S']:.4f}, weights in {args.out / 'best.pt'}")


if __name__ == '__main__':
    main()
