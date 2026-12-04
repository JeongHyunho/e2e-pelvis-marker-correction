"""Reading of trial folders (layout in data/README.md)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

SAMPLE_INTERVAL = 0.01      # s; the network and the moment low-pass are set up for 100 Hz
BODY_MARKERS = ['r.thigh', 'r.knee', 'r.shank', 'r.ankle', 'r.heel', 'r.mt5', 'r.mt2',
                'l.thigh', 'l.knee', 'l.shank', 'l.ankle', 'l.heel', 'l.mt5', 'l.mt2']
PELVIS_MARKERS = ['l.f.pelvis', 'r.f.pelvis', 'l.b.pelvis', 'r.b.pelvis']

_RESIDUAL = [f'res_{m}_{a}' for m in ('lf', 'rf', 'lb', 'rb') for a in 'xyz']
_THIGH = [f'thigh_{s}_r6d_{i}' for s in 'lr' for i in range(1, 7)]
_KNEE = ['knee_angle_l', 'knee_angle_r']
FEATURE_SETS = {
    'residual_knee': _RESIDUAL + _KNEE,
    'residual_only': _RESIDUAL,
    'residual_thigh_knee': _RESIDUAL + _THIGH + _KNEE,
    'thigh_knee': _THIGH + _KNEE,
    'thigh_only': _THIGH,
}


@dataclass
class Trial:
    """One trial at 100 Hz. Positions in m, angles in rad, lab frame with X forward, Y up and Z right."""
    name: str
    model_path: Path                # scaled OpenSim model of the participant
    time: np.ndarray                # (T,) s
    coord_names: List[str]
    q_full_marker: np.ndarray       # (T, C) full-marker IK, the ground truth
    q_no_landmark: np.ndarray       # (T, C) no-landmark IK, the uncorrected estimate
    body_markers: np.ndarray        # (T, 14, 3) lower-limb markers, BODY_MARKERS order
    pelvis_markers: np.ndarray      # (T, 4, 3) alternative pelvis markers, PELVIS_MARKERS order
    grf_right: np.ndarray           # (T, 6) force (N) and free moment (N m)
    grf_left: np.ndarray
    cop_right: np.ndarray           # (T, 3) centre of pressure
    cop_left: np.ndarray
    feature_names: List[str]
    features: np.ndarray            # (T, 26) model inputs before normalization
    strides: Dict[str, List[Tuple[float, float]]]   # 'right' / 'left' -> heel strike to next heel strike (s)


def read_table(path: Path) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Read a CSV file whose first column is time. Returns the other column names, time and values."""
    with open(path) as f:
        names = f.readline().strip().split(',')
    if names[0] != 'time':
        raise ValueError(f"{path}: the first column must be 'time'")
    data = np.loadtxt(path, delimiter=',', skiprows=1, dtype=np.float64, ndmin=2)
    return names[1:], data[:, 0], data[:, 1:].astype(np.float32)


def _columns(names: Sequence[str], values: np.ndarray, wanted: Sequence[str], path: Path) -> np.ndarray:
    missing = [n for n in wanted if n not in names]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return np.ascontiguousarray(values[:, [names.index(n) for n in wanted]])


def load_trial(folder: Path) -> Trial:
    folder = Path(folder)
    names, time, markers = read_table(folder / 'markers.csv')
    if len(time) < 2 or not np.allclose(np.diff(time), SAMPLE_INTERVAL, atol=1e-6):
        raise ValueError(f'{folder}: trials must be sampled every {SAMPLE_INTERVAL} s')
    marker_cols = [f'{m}_{a}' for m in BODY_MARKERS + PELVIS_MARKERS for a in 'xyz']
    markers = _columns(names, markers, marker_cols, folder / 'markers.csv').reshape(len(time), -1, 3)

    tables = {}
    for name in ('grf', 'coordinates_full_marker', 'coordinates_no_landmark', 'features'):
        cols, t, values = read_table(folder / f'{name}.csv')
        if not np.array_equal(t, time):
            raise ValueError(f"{folder / name}.csv: time differs from markers.csv")
        tables[name] = (cols, values)

    coord_names, q_full = tables['coordinates_full_marker']
    if tables['coordinates_no_landmark'][0] != coord_names:
        raise ValueError(f"{folder}: the two coordinate files have different columns")
    grf_cols, grf = tables['grf']
    wrench = {side: _columns(grf_cols, grf, [f'{side}_{c}' for c in ('fx', 'fy', 'fz', 'mx', 'my', 'mz')],
                             folder / 'grf.csv') for side in ('right', 'left')}
    cop = {side: _columns(grf_cols, grf, [f'{side}_{c}' for c in ('px', 'py', 'pz')], folder / 'grf.csv')
           for side in ('right', 'left')}

    strides: Dict[str, List[Tuple[float, float]]] = {'right': [], 'left': []}
    with open(folder / 'strides.csv') as f:
        next(f)
        for line in f:
            side, start, end = line.strip().split(',')
            strides[side].append((float(start), float(end)))

    return Trial(name=folder.name, model_path=folder / 'model.osim', time=time, coord_names=coord_names,
                 q_full_marker=q_full, q_no_landmark=tables['coordinates_no_landmark'][1],
                 body_markers=np.ascontiguousarray(markers[:, :len(BODY_MARKERS)]),
                 pelvis_markers=np.ascontiguousarray(markers[:, len(BODY_MARKERS):]),
                 grf_right=wrench['right'], grf_left=wrench['left'], cop_right=cop['right'], cop_left=cop['left'],
                 feature_names=tables['features'][0], features=tables['features'][1], strides=strides)


def list_trials(data_dir: Path) -> List[Path]:
    folders = sorted(p.parent for p in Path(data_dir).glob('*/markers.csv'))
    if not folders:
        raise FileNotFoundError(f'no trial folder with markers.csv in {data_dir}')
    return folders


def to_tensor(array: np.ndarray, device: str = 'cpu') -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(array), dtype=torch.float32).to(device)


def select_features(trial: Trial, feature_set: str) -> np.ndarray:
    return _columns(trial.feature_names, trial.features, FEATURE_SETS[feature_set], trial.model_path.parent)


def feature_statistics(trials: Sequence[Trial], feature_set: str) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of each feature over all frames."""
    stacked = np.vstack([select_features(t, feature_set) for t in trials])
    mean = stacked.mean(axis=0, dtype=np.float64)
    std = stacked.std(axis=0, dtype=np.float64) + 1e-8
    return mean.astype(np.float32), std.astype(np.float32)


def pelvis_heading(trial: Trial) -> np.ndarray:
    """Heading of the no-landmark pelvis, [cos psi, sin psi] per frame.

    The pelvis orientation is Rz(tilt) Rx(list) Ry(rotation), and psi is the angle of its X axis in the ground plane.
    """
    tilt, lst, rot = (trial.q_no_landmark[:, trial.coord_names.index(n)].astype(np.float64)
                      for n in ('pelvis_tilt', 'pelvis_list', 'pelvis_rotation'))
    v0, v2 = np.cos(rot), -np.sin(rot)                      # Ry(rotation) e_x
    w0, w1, w2 = v0, -np.sin(lst) * v2, np.cos(lst) * v2    # Rx(list)
    x0, x2 = np.cos(tilt) * w0 - np.sin(tilt) * w1, w2      # Rz(tilt)
    psi = np.arctan2(-x2, x0)
    return np.stack([np.cos(psi), np.sin(psi)], axis=1).astype(np.float32)


def model_inputs(trial: Trial, feature_set: str, mean: np.ndarray, std: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray]:
    features = (select_features(trial, feature_set) - mean) / std
    return features.astype(np.float32), pelvis_heading(trial)
