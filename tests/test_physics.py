import pytest
import torch

from e2e_pelvis.data import to_tensor

GRAVITY = 9.81      # as in inverse_dynamics.py


def test_ik_recovers_pose(trial, physics):
    q_true = to_tensor(trial.q_full_marker[:40]).unsqueeze(0)
    markers = physics.ik.fk(q_true)
    q, info = physics.solve_ik(markers[:, :, :14], markers[:, :, 14:],
                               to_tensor(trial.q_no_landmark[:40]).unsqueeze(0))
    assert info['frac_converged'] == 1.0
    assert (q - q_true).abs().max() < 2e-4                  # rad and m


def test_ik_keeps_q_init(trial, physics):
    q_init = to_tensor(trial.q_no_landmark[:10]).unsqueeze(0)
    before = q_init.clone()
    physics.solve_ik(to_tensor(trial.body_markers[:10]).unsqueeze(0), to_tensor(trial.pelvis_markers[:10]).unsqueeze(0),
                     q_init)
    assert torch.equal(q_init, before)


def test_ik_gradient(trial, physics):
    # implicit gradient vs. central differences, for markers with weights 1 (pelvis), 5 (thigh) and 10 (knee)
    q_true = to_tensor(trial.q_full_marker[100:101]).unsqueeze(0)
    q_init = to_tensor(trial.q_no_landmark[100:101]).unsqueeze(0)
    markers = physics.ik.fk(q_true).clone().requires_grad_(True)        # (1, 1, 18, 3)
    watched = [physics.coord_names.index(n) for n in ('pelvis_tilt', 'hip_flexion_r', 'hip_adduction_r',
                                                      'hip_rotation_r')]

    def solve(m, requires_grad=False):
        q, _ = physics.solve_ik(m[:, :, :14], m[:, :, 14:], q_init, requires_grad=requires_grad)
        return q[..., watched].sum()

    solve(markers, requires_grad=True).backward()

    eps = 1e-3
    checked = [0, 1, 14, 15, 16, 17]                                    # r.thigh, r.knee, pelvis markers
    numeric = torch.zeros(len(checked), 3)
    for row, marker in enumerate(checked):
        for axis in range(3):
            step = torch.zeros_like(markers)
            step[0, 0, marker, axis] = eps
            numeric[row, axis] = (solve((markers + step).detach()) - solve((markers - step).detach())) / (2 * eps)
    analytic = markers.grad[0, 0, checked]
    for row in range(len(checked)):
        assert numeric[row].abs().max() > 0.1
        assert (analytic[row] - numeric[row]).abs().max() < 0.03 * numeric[row].abs().max()


def test_static_pose(trial, physics):
    frames = 200
    q = to_tensor(trial.q_full_marker[100]).repeat(1, frames, 1)
    tau = physics.moments(q)[0, frames // 2]
    weight = physics.body_mass * GRAVITY
    names = physics.coord_names
    assert tau[names.index('pelvis_ty')].item() == pytest.approx(weight, rel=1e-3)
    assert abs(tau[names.index('pelvis_tx')].item()) < 1e-3 * weight
    assert abs(tau[names.index('pelvis_tz')].item()) < 1e-3 * weight


def test_grf_balances_weight(trial, physics):
    frames = 200
    q = to_tensor(trial.q_full_marker[100]).repeat(1, frames, 1)
    weight = physics.body_mass * GRAVITY
    grf = torch.zeros(1, frames, 6)
    grf[..., 1] = weight
    zero_wrench, origin = torch.zeros(1, frames, 6), torch.zeros(1, frames, 3)
    tau = physics.moments(q, grf_right=grf, grf_left=zero_wrench, cop_right=origin, cop_left=origin)[0, frames // 2]
    assert abs(tau[physics.coord_names.index('pelvis_ty')].item()) < 1e-3 * weight


def test_moment_edges(trial, physics):
    q = to_tensor(trial.q_full_marker).unsqueeze(0)
    grf = {k: to_tensor(getattr(trial, k)).unsqueeze(0) for k in ('grf_right', 'grf_left', 'cop_right', 'cop_left')}
    full = physics.moments(q, **grf)
    part = physics.moments(q[:, 100:400], **{k: v[:, 100:400] for k, v in grf.items()})
    m = physics.moments.margin
    scale = full.abs().max()
    assert (part[:, m:-m] - full[:, 100 + m:400 - m]).abs().max() < 1e-4 * scale
    assert (part[:, :m] - full[:, 100:100 + m]).abs().max() > 1e-3 * scale
