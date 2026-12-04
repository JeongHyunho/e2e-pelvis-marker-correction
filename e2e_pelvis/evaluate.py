"""Evaluate trained weights on the test trials.

    python -m e2e_pelvis.evaluate --data data --weights weights

Reports the phase-max RMSE of joint angles and hip moments against the full-marker ground truth, without
correction and with correction (mean over the weight files).
"""

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from . import configure_torch
from .data import PELVIS_MARKERS, Trial, list_trials, load_trial, model_inputs, to_tensor
from .metrics import phase_max_rmse
from .physics import Physics
from .tcn import load_model

ANGLE_JOINTS = ['hip_flexion', 'hip_adduction', 'hip_rotation', 'knee_angle', 'ankle_angle']
MOMENT_JOINTS = ['hip_flexion', 'hip_adduction', 'hip_rotation']
IK_MAX_ITERS = 50
NO_LANDMARK = 'no_landmark'


def moments_per_kg(physics: Physics, q: torch.Tensor, trial: Trial, device: str) -> np.ndarray:
    """Joint moments in N m/kg for coordinates q of shape (1, T, C)."""
    grf = {k: to_tensor(getattr(trial, k), device).unsqueeze(0)
           for k in ('grf_right', 'grf_left', 'cop_right', 'cop_left')}
    with torch.no_grad():
        return (physics.moments(q, **grf)[0] / physics.body_mass).cpu().numpy()


def corrected_markers(model: torch.nn.Module, weights: Dict, trial: Trial, device: str) -> torch.Tensor:
    features, heading = model_inputs(trial, weights['feature_set'], weights['feature_mean'], weights['feature_std'])
    with torch.no_grad():
        delta = model(to_tensor(features, device).unsqueeze(0), to_tensor(heading, device).unsqueeze(0))
    return to_tensor(trial.pelvis_markers, device) + delta[0].reshape(-1, len(PELVIS_MARKERS), 3)


def correct_trial(model: torch.nn.Module, weights: Dict, physics: Physics, trial: Trial, device: str
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Coordinates and joint moments (N m/kg) after correcting the markers."""
    markers = corrected_markers(model, weights, trial, device)
    q, _ = physics.solve_ik(to_tensor(trial.body_markers, device).unsqueeze(0), markers.unsqueeze(0),
                            to_tensor(trial.q_no_landmark, device).unsqueeze(0))
    return q[0].cpu().numpy(), moments_per_kg(physics, q, trial, device)


def phase_max_rows(trial: Trial, source: str, q: np.ndarray, tau: np.ndarray, q_gt: np.ndarray,
                   tau_gt: np.ndarray) -> List[Dict]:
    """Phase-max RMSE of the estimate for each joint and side."""
    rows = []
    for quantity, joints, scale, gt, x in (('angle_deg', ANGLE_JOINTS, 180.0 / np.pi, q_gt, q),
                                           ('moment_nm_per_kg', MOMENT_JOINTS, 1.0, tau_gt, tau)):
        for joint in joints:
            for side in ('right', 'left'):
                j = trial.coord_names.index(f'{joint}_{side[0]}')
                error = (gt[:, j].astype(np.float64) - x[:, j].astype(np.float64)) * scale
                rmse, phase, n = phase_max_rmse(error, trial.time, trial.strides[side])
                rows.append({'trial': trial.name, 'source': source, 'quantity': quantity, 'joint': joint,
                             'side': side, 'phase_max_rmse': rmse, 'phase_pct': phase, 'n_strides': n})
    return rows


def evaluate_trial(trial: Trial, physics: Physics, models: Dict, device: str) -> List[Dict]:
    """Phase-max rows without correction and for each model in models ({name: load_model(path)})."""
    q_gt = trial.q_full_marker
    tau_gt = moments_per_kg(physics, to_tensor(q_gt, device).unsqueeze(0), trial, device)
    tau_nl = moments_per_kg(physics, to_tensor(trial.q_no_landmark, device).unsqueeze(0), trial, device)
    rows = phase_max_rows(trial, NO_LANDMARK, trial.q_no_landmark, tau_nl, q_gt, tau_gt)
    for name, (model, weights) in models.items():
        q, tau = correct_trial(model, weights, physics, trial, device)
        rows += phase_max_rows(trial, name, q, tau, q_gt, tau_gt)
    return rows


def summarize(rows: List[Dict]) -> List[Dict]:
    """Mean and SD over trials of the left-right average, and the mean per-trial reduction in percent."""
    summary = []
    trials = sorted({r['trial'] for r in rows})
    corrected_sources = sorted({r['source'] for r in rows} - {NO_LANDMARK})
    ddof = 1 if len(trials) > 1 else 0
    for quantity, joints in (('angle_deg', ANGLE_JOINTS), ('moment_nm_per_kg', MOMENT_JOINTS)):
        for joint in joints:
            def side_mean(trial: str, source: str) -> float:
                return float(np.mean([r['phase_max_rmse'] for r in rows
                                      if (r['trial'], r['source'], r['quantity'], r['joint'])
                                      == (trial, source, quantity, joint)]))

            before = np.array([side_mean(t, NO_LANDMARK) for t in trials])
            after = np.array([np.mean([side_mean(t, s) for s in corrected_sources]) for t in trials])
            summary.append({'quantity': quantity, 'joint': joint, 'n_trials': len(trials),
                            'no_landmark_mean': before.mean(), 'no_landmark_sd': before.std(ddof=ddof),
                            'corrected_mean': after.mean(), 'corrected_sd': after.std(ddof=ddof),
                            'reduction_pct': float(np.mean(100.0 * (1.0 - after / before)))})
    return summary


def write_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True, help='folder with one sub-folder per trial')
    parser.add_argument('--weights', type=Path, required=True, help='a weight file or a folder of .pt files')
    parser.add_argument('--out', type=Path, default=Path('results'), help='folder for the result tables')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    configure_torch()
    folders = list_trials(args.data)
    weight_files = sorted(args.weights.glob('*.pt')) if args.weights.is_dir() else [args.weights]
    if not weight_files:
        raise SystemExit(f'no .pt file in {args.weights}')
    models = {p.stem: load_model(p, args.device) for p in weight_files}

    rows: List[Dict] = []
    for folder in folders:
        trial = load_trial(folder)
        physics = Physics(trial.model_path, args.device, IK_MAX_ITERS)
        if physics.coord_names != trial.coord_names:
            raise SystemExit(f'{trial.name}: coordinate columns differ from the model')
        rows += evaluate_trial(trial, physics, models, args.device)
        print(f'{trial.name}: {len(trial.time)} frames', flush=True)

    summary = summarize(rows)
    write_csv(args.out / 'phase_max_per_trial.csv', rows)
    write_csv(args.out / 'phase_max_summary.csv', summary)
    print()
    print(format_summary(summary))


def format_summary(summary: List[Dict]) -> str:
    lines = [f"Phase-max RMSE, mean +/- SD over {int(summary[0]['n_trials'])} trials (left and right averaged)",
             f"{'':30s}{'no-landmark':>18s}{'corrected':>18s}{'reduction':>11s}"]
    for s in summary:
        is_angle = s['quantity'] == 'angle_deg'
        digits = 2 if is_angle else 3
        joint = s['joint'].replace('_angle', '').replace('_', ' ')
        label = f"{joint} {'angle (deg)' if is_angle else 'moment (N m/kg)'}"
        before = f"{float(s['no_landmark_mean']):.{digits}f} +/- {float(s['no_landmark_sd']):.{digits}f}"
        after = f"{float(s['corrected_mean']):.{digits}f} +/- {float(s['corrected_sd']):.{digits}f}"
        lines.append(f"{label:30s}{before:>18s}{after:>18s}{float(s['reduction_pct']):>9.0f} %")
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
