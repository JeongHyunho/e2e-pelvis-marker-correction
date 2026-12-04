import numpy as np
import pytest

from e2e_pelvis.data import FEATURE_SETS, feature_statistics, model_inputs, select_features


def test_load_trial(trial):
    n = len(trial.time)
    assert n == 600
    assert np.allclose(np.diff(trial.time), 0.01)
    assert trial.body_markers.shape == (n, 14, 3) and trial.pelvis_markers.shape == (n, 4, 3)
    assert trial.q_full_marker.shape == trial.q_no_landmark.shape == (n, len(trial.coord_names))
    assert trial.grf_right.shape == (n, 6) and trial.cop_left.shape == (n, 3)
    assert trial.features.shape == (n, 26)
    for array in (trial.body_markers, trial.q_full_marker, trial.grf_left, trial.features):
        assert array.dtype == np.float32 and np.isfinite(array).all()


def test_strides(trial):
    for side in ('right', 'left'):
        assert len(trial.strides[side]) >= 4
        for start, end in trial.strides[side]:
            assert trial.time[0] <= start < end <= trial.time[-1]
            assert 0.6 <= end - start <= 1.6


@pytest.mark.parametrize('feature_set, width', [('residual_knee', 14), ('residual_only', 12),
                                                ('residual_thigh_knee', 26), ('thigh_knee', 14),
                                                ('thigh_only', 12)])
def test_feature_sets(trial, feature_set, width):
    assert select_features(trial, feature_set).shape == (len(trial.time), width)
    assert len(FEATURE_SETS[feature_set]) == width


def test_knee_feature(trial):
    knee = select_features(trial, 'residual_knee')[:, 12:]
    columns = [trial.coord_names.index(n) for n in ('knee_angle_l', 'knee_angle_r')]
    assert np.array_equal(knee, trial.q_no_landmark[:, columns])


def test_model_inputs(trial):
    mean, std = feature_statistics([trial], 'residual_knee')
    features, heading = model_inputs(trial, 'residual_knee', mean, std)
    assert features.dtype == np.float32 and heading.shape == (len(trial.time), 2)
    assert np.allclose(features.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(features.std(axis=0), 1.0, atol=1e-3)
    assert np.allclose(np.linalg.norm(heading, axis=1), 1.0, atol=1e-6)
    # tilt and list are small in walking, so psi is close to pelvis_rotation (range 0.38 rad here)
    rotation = trial.q_no_landmark[:, trial.coord_names.index('pelvis_rotation')]
    assert np.abs(np.arctan2(heading[:, 1], heading[:, 0]) - rotation).max() < 0.02
