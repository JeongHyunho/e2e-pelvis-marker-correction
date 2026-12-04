"""Inverse dynamics of an OpenSim model by the recursive Newton-Euler algorithm (Featherstone, Rigid Body Dynamics
Algorithms, 2008), in the conventions of Simbody's FunctionBased mobilizers (OpenSim CustomJoint).

As in OpenSim's InverseDynamicsSolver, the result is the generalized force that the motion requires minus the
generalized force of the ground reactions: tau = ID(q, qd, qdd) - J^T f_ext.

Spatial vectors are [angular; linear], expressed in a body frame and taken at the body origin.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .fk import ForwardKinematics
from .kinematic_chain import Joint, KinematicChain
from .rotation import axis_angle_to_matrix, skew


def cross_motion(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    """Motion cross product v1 x v2 = [omega1 x omega2; omega1 x lin2 + lin1 x omega2]."""
    omega1 = v1[..., :3]
    lin1 = v1[..., 3:]
    omega2 = v2[..., :3]
    lin2 = v2[..., 3:]
    omega_out = torch.cross(omega1, omega2, dim=-1)
    lin_out = torch.cross(omega1, lin2, dim=-1) + torch.cross(lin1, omega2, dim=-1)
    return torch.cat([omega_out, lin_out], dim=-1)


def cross_force(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Force cross product v x* f = [omega x tau + lin x force; omega x force] of a motion v and a force f."""
    omega = v[..., :3]
    lin = v[..., 3:]
    tau = f[..., :3]
    force = f[..., 3:]
    tau_out = torch.cross(omega, tau, dim=-1) + torch.cross(lin, force, dim=-1)
    force_out = torch.cross(omega, force, dim=-1)
    return torch.cat([tau_out, force_out], dim=-1)


def spatial_inertia(mass: float, inertia: torch.Tensor, com: torch.Tensor) -> torch.Tensor:
    """Spatial inertia at the body origin; inertia is about the mass center, com is in the body frame."""
    cx = skew(com)

    # Parallel-axis term moves the rotational inertia from the mass center to the body origin
    I_rot = inertia + mass * (cx @ cx.T)
    m_cx = mass * cx
    m_eye = mass * torch.eye(3, device=inertia.device, dtype=inertia.dtype)

    I_s = torch.zeros(6, 6, device=inertia.device, dtype=inertia.dtype)
    I_s[:3, :3] = I_rot
    I_s[:3, 3:] = m_cx
    I_s[3:, :3] = m_cx.T
    I_s[3:, 3:] = m_eye
    return I_s


class SpatialTransform:
    """Change of frame from a parent body frame P to a child body frame C, batched over (B, T).

    R (B, T, 3, 3) rotates vectors from P to C coordinates, and p (B, T, 3) is the origin of C in P coordinates.
    Motions transform as v_C = X v_P with X = [R, 0; -R px, R], forces as f_P = X^T f_C (px = skew(p)).
    """

    def __init__(self, R: torch.Tensor, p: torch.Tensor):
        self.R = R
        self.p = p

    def motion_transform(self) -> torch.Tensor:
        """X (B, T, 6, 6), parent motion to child coordinates."""
        R = self.R
        skew_p = self._skew_batch(self.p)
        X = torch.zeros(*R.shape[:-2], 6, 6, device=R.device, dtype=R.dtype)
        X[..., :3, :3] = R
        X[..., 3:, :3] = -torch.einsum('...ij,...jk->...ik', R, skew_p)
        X[..., 3:, 3:] = R
        return X

    def force_transform(self) -> torch.Tensor:
        """X^T = [R^T, px R^T; 0, R^T] (B, T, 6, 6), child force to parent coordinates."""
        R = self.R
        skew_p = self._skew_batch(self.p)
        R_t = R.transpose(-1, -2)
        X_star = torch.zeros(*R.shape[:-2], 6, 6, device=R.device, dtype=R.dtype)
        X_star[..., :3, :3] = R_t
        X_star[..., :3, 3:] = torch.einsum('...ij,...jk->...ik', skew_p, R_t)
        X_star[..., 3:, 3:] = R_t
        return X_star

    @staticmethod
    def _skew_batch(v: torch.Tensor) -> torch.Tensor:
        zeros = torch.zeros_like(v[..., 0])
        return torch.stack([torch.stack([zeros, -v[..., 2], v[..., 1]], dim=-1),
                            torch.stack([v[..., 2], zeros, -v[..., 0]], dim=-1),
                            torch.stack([-v[..., 1], v[..., 0], zeros], dim=-1)], dim=-2)


class InverseDynamics(nn.Module):
    """Generalized forces (B, T, C) of a model from coordinates, speeds and accelerations, with the body
    transforms of fk. Gravity is 9.81 m/s^2 along the negative ground y axis; the gravity of the model file is
    not read."""

    def __init__(self, chain: KinematicChain, fk: ForwardKinematics):
        super().__init__()
        self.chain = chain
        self.fk = fk

        self.register_buffer('gravity', torch.tensor([0., -9.81, 0.]))

        self._index_joints()
        self._register_spatial_inertias()

    def _index_joints(self):
        coord_to_idx = self.chain.coord_index
        self._joint_to_coord_indices: Dict[str, List[int]] = {}
        self._joint_to_rot_indices: Dict[str, List[int]] = {}
        self._joint_to_trans_indices: Dict[str, List[int]] = {}
        for joint_name, joint in self.chain.joints.items():
            self._joint_to_coord_indices[joint_name] = [coord_to_idx[c] for c in joint.coord_names]
            self._joint_to_rot_indices[joint_name] = [coord_to_idx[c] for c in joint.rot_coord_names]
            self._joint_to_trans_indices[joint_name] = [coord_to_idx[c] for c in joint.trans_coord_names]

        self._body_order = self._sorted_bodies()

    def _sorted_bodies(self) -> List[str]:
        """Bodies with every parent before its children."""
        order = []
        visited = set()

        def visit(body_name: str):
            if body_name in visited or body_name == 'ground':
                return
            visited.add(body_name)
            joint = self.chain.joints[self.chain.get_parent_joint(body_name)]
            visit(joint.parent_body)
            order.append(body_name)

        for body_name in self.chain.bodies:
            visit(body_name)
        return order

    def _register_spatial_inertias(self):
        for body_name, body in self.chain.bodies.items():
            self.register_buffer(f'_I_s_{body_name}', spatial_inertia(body.mass, body.inertia, body.mass_center))

    @staticmethod
    def _parent_to_child(body_transforms: Dict[str, Tuple[torch.Tensor, torch.Tensor]], parent_body: str,
                         child_body: str) -> SpatialTransform:
        R_parent, t_parent = body_transforms[parent_body]
        R_child, t_child = body_transforms[child_body]

        # R_rel = R_child^T @ R_parent rotates vectors from parent to child coordinates
        R_rel = torch.einsum('btij,btik->btjk', R_child, R_parent)

        # Child origin in parent coordinates
        p_pc = torch.einsum('btij,btj->bti', R_parent.transpose(-1, -2), t_child - t_parent)

        return SpatialTransform(R_rel, p_pc)

    def solve(self, q: torch.Tensor, qd: torch.Tensor, qdd: torch.Tensor, grf_right: Optional[torch.Tensor] = None,
              grf_left: Optional[torch.Tensor] = None, cop_right: Optional[torch.Tensor] = None,
              cop_left: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Generalized forces for q, qd and qdd of shape (B, T, C). grf_* is [force, moment about the COP] and cop_*
        the COP, in the ground frame, applied to calcn_r and calcn_l."""
        B, T, C = q.shape
        device = q.device
        dtype = q.dtype

        tau = torch.zeros(B, T, C, device=device, dtype=dtype)

        body_transforms = self.fk.body_transforms(q)

        # Forward pass: spatial velocity and acceleration of each body, in body coordinates
        V_body: Dict[str, torch.Tensor] = {}
        A_body: Dict[str, torch.Tensor] = {}

        # Gravity enters as an upward acceleration of the ground: a0 = [0; -g]
        V_body['ground'] = torch.zeros(B, T, 6, device=device, dtype=dtype)
        a0 = torch.zeros(B, T, 6, device=device, dtype=dtype)
        a0[..., 3:] = -self.gravity.unsqueeze(0).unsqueeze(0)
        A_body['ground'] = a0

        for body_name in self._body_order:
            joint_name = self.chain.get_parent_joint(body_name)
            joint = self.chain.joints[joint_name]
            parent_body = joint.parent_body

            V_parent = V_body[parent_body]
            A_parent = A_body[parent_body]

            rot_angles, _ = self._joint_coords(joint_name, q)
            rot_vels, trans_vels = self._joint_coords(joint_name, qd)
            rot_accels, trans_accels = self._joint_coords(joint_name, qdd)
            if joint.trans_splines:
                trans_vels, trans_accels = self._spline_rates(joint, q, qd, qdd, trans_vels, trans_accels)

            # Joint velocity S qd and acceleration S qdd + Sdot qd in child coordinates
            vJ, aJ = self._joint_motion(joint, rot_angles, rot_vels, rot_accels, trans_vels, trans_accels)

            X_motion = self._parent_to_child(body_transforms, parent_body, body_name).motion_transform()

            # v = X v_parent + vJ;  a = X a_parent + aJ + v x vJ
            V_parent_in_child = torch.einsum('...ij,...j->...i', X_motion, V_parent)
            V_body[body_name] = V_parent_in_child + vJ

            A_parent_in_child = torch.einsum('...ij,...j->...i', X_motion, A_parent)
            v_cross_vJ = cross_motion(V_body[body_name], vJ)
            A_body[body_name] = A_parent_in_child + aJ + v_cross_vJ

        # Backward pass: net spatial force on each body and its subtree, without external forces
        F_body: Dict[str, torch.Tensor] = {}
        for body_name in self.chain.bodies:
            F_body[body_name] = torch.zeros(B, T, 6, device=device, dtype=dtype)

        for body_name in reversed(self._body_order):
            I_s = getattr(self, f'_I_s_{body_name}').to(device=device, dtype=dtype)

            V = V_body[body_name]
            A = A_body[body_name]

            # f = I a + v x* (I v); gravity is in a through a0
            I_v = torch.einsum('ij,...j->...i', I_s, V)
            I_a = torch.einsum('ij,...j->...i', I_s, A)
            v_cross_Iv = cross_force(V, I_v)

            F_body[body_name] = F_body[body_name] + I_a + v_cross_Iv

            joint_name = self.chain.get_parent_joint(body_name)
            joint = self.chain.joints[joint_name]
            parent_body = joint.parent_body

            if parent_body != 'ground':
                X_force = self._parent_to_child(body_transforms, parent_body, body_name).force_transform()
                F_child_in_parent = torch.einsum('...ij,...j->...i', X_force, F_body[body_name])
                F_body[parent_body] = F_body[parent_body] + F_child_in_parent

            # tau = S^T f
            rot_angles, _ = self._joint_coords(joint_name, q)
            tau_joint = self._joint_torque(joint, F_body[body_name], rot_angles, q)
            for i, idx in enumerate(self._joint_to_coord_indices[joint_name]):
                tau[..., idx] = tau_joint[..., i]

        # External forces: tau = tau_required - J^T f_ext
        for foot_body, grf, cop in (('calcn_r', grf_right, cop_right), ('calcn_l', grf_left, cop_left)):
            if grf is not None and cop is not None:
                tau = tau - self._grf_torque(foot_body, grf, cop, body_transforms, q)

        return tau

    def _joint_coords(self, joint_name: str, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = q.shape
        rot = q[..., self._joint_to_rot_indices[joint_name]]
        trans_indices = self._joint_to_trans_indices[joint_name]
        if trans_indices:
            trans = q[..., trans_indices]
        else:
            trans = torch.zeros(B, T, 0, device=q.device, dtype=q.dtype)
        return rot, trans

    def _joint_axes(self, joint: Joint, rot_angles: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Joint axes in child body coordinates, the columns of the motion subspace S.

        Returns rotation axes (B, T, num_rot, 3), translation axes (B, T, num_trans, 3) and R_FM (B, T, 3, 3).
        As in Simbody's FunctionBased mobilizer, rotation i is about axis_i after the preceding rotations, i.e.
        R_pre axis_i in F with R_pre = R_0 ... R_(i-1); translation axes are fixed in F. Both are mapped to M with
        R_FM^T and to the child body with the child frame rotation.
        """
        B, T = rot_angles.shape[:2]
        device = rot_angles.device
        dtype = rot_angles.dtype
        num_rot = joint.num_rot_coords
        num_trans = joint.num_trans_coords

        R_identity = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)
        R_identity = R_identity.expand(B, T, 3, 3).contiguous()

        # Orientation of frame M in the child body
        R_child_frame = joint.child_rot.to(device=device, dtype=dtype)

        R_list = []
        for i in range(num_rot):
            axis_local = joint.axes[i].to(device=device, dtype=dtype)
            angle = rot_angles[..., i]
            R_i = axis_angle_to_matrix(axis_local, angle)
            R_list.append(R_i)

        R_joint = R_identity
        for R_i in R_list:
            R_joint = torch.einsum('btij,btjk->btik', R_joint, R_i)

        axes_rot_child = torch.zeros(B, T, num_rot, 3, device=device, dtype=dtype)
        R_pre = R_identity
        for i in range(num_rot):
            axis_local = joint.axes[i].to(device=device, dtype=dtype)
            axis_F = torch.einsum('btij,j->bti', R_pre, axis_local)
            axis_M = torch.einsum('btij,btj->bti', R_joint.transpose(-1, -2), axis_F)
            axis_child = torch.einsum('ij,btj->bti', R_child_frame, axis_M)
            axes_rot_child[..., i, :] = axis_child

            R_pre = torch.einsum('btij,btjk->btik', R_pre, R_list[i])

        axes_trans_child = torch.zeros(B, T, num_trans, 3, device=device, dtype=dtype)
        for i in range(num_trans):
            axis_local = joint.trans_axes[i].to(device=device, dtype=dtype)
            axis_M = torch.einsum('btij,j->bti', R_joint.transpose(-1, -2), axis_local)
            axis_child = torch.einsum('ij,bti->bti', R_child_frame, axis_M)
            axes_trans_child[..., i, :] = axis_child

        return axes_rot_child, axes_trans_child, R_joint

    def _joint_motion(self, joint: Joint, rot_angles: torch.Tensor, rot_rates: torch.Tensor, rot_accels: torch.Tensor,
                      trans_rates: torch.Tensor, trans_accels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Joint velocity vJ = S qd and acceleration aJ = S qdd + Sdot qd (B, T, 6) in child body coordinates.

        Sdot holds the rates of the axes, which turn with the later rotations of the joint.
        """
        B, T = rot_angles.shape[:2]
        device = rot_angles.device
        dtype = rot_angles.dtype
        num_rot = joint.num_rot_coords
        num_trans = joint.num_trans_coords

        axes_rot_child, axes_trans_child, _ = self._joint_axes(joint, rot_angles)

        omega = torch.sum(axes_rot_child * rot_rates.unsqueeze(-1), dim=-2)
        alpha = torch.sum(axes_rot_child * rot_accels.unsqueeze(-1), dim=-2)

        # Rate of rotation axis i from the angular velocity of the rotations after it
        if num_rot > 1:
            omega_after = torch.zeros(B, T, 3, device=device, dtype=dtype)
            for i in reversed(range(num_rot)):
                axis_i = axes_rot_child[..., i, :]
                qd_i = rot_rates[..., i]
                if i < num_rot - 1:
                    axis_dot = -torch.cross(omega_after, axis_i, dim=-1)
                    alpha = alpha + axis_dot * qd_i.unsqueeze(-1)
                omega_after = omega_after + axis_i * qd_i.unsqueeze(-1)

        v_lin = torch.zeros(B, T, 3, device=device, dtype=dtype)
        a_lin = torch.zeros(B, T, 3, device=device, dtype=dtype)

        if num_trans > 0:
            v_lin = torch.sum(axes_trans_child * trans_rates.unsqueeze(-1), dim=-2)
            a_lin = torch.sum(axes_trans_child * trans_accels.unsqueeze(-1), dim=-2)

            # Translation axes are fixed in F, so in child coordinates they turn with -omega
            axis_dot_trans = -torch.cross(omega.unsqueeze(-2), axes_trans_child, dim=-1)
            a_lin = a_lin + torch.sum(axis_dot_trans * trans_rates.unsqueeze(-1), dim=-2)

        # Move the linear terms from the origin of M to the child body origin when they differ
        p_BM = joint.child_offset.to(device=device, dtype=dtype)
        if torch.any(p_BM != 0):
            p_MB = -p_BM  # from M to the body origin, in body coordinates
            p_MB_bt = p_MB.view(1, 1, 3)
            v_lin = v_lin + torch.cross(omega, p_MB_bt, dim=-1)
            a_lin = a_lin + torch.cross(alpha, p_MB_bt, dim=-1)
            a_lin = a_lin + torch.cross(omega, torch.cross(omega, p_MB_bt, dim=-1), dim=-1)

        vJ = torch.cat([omega, v_lin], dim=-1)
        aJ = torch.cat([alpha, a_lin], dim=-1)

        return vJ, aJ

    def _spline_rates(self, joint: Joint, q: torch.Tensor, qd: torch.Tensor, qdd: torch.Tensor,
                      trans_vels: torch.Tensor, trans_accels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rates of the spline translations y(q): y' qd and y'' qd^2 + y' qdd, in place of the coordinate rates."""
        trans_vels = trans_vels.clone()
        trans_accels = trans_accels.clone()

        for info in joint.trans_splines.values():
            axis_idx = info['axis_idx']

            coord_idx = self.chain.coord_index[info['coordinate']]
            coord_val = q[..., coord_idx]
            coord_vel = qd[..., coord_idx]
            coord_acc = qdd[..., coord_idx]

            spline = info['spline']
            dy_dq = spline.derivative(coord_val, order=1).to(device=q.device, dtype=q.dtype)
            d2y_dq2 = spline.derivative(coord_val, order=2).to(device=q.device, dtype=q.dtype)

            trans_vels[..., axis_idx] = dy_dq * coord_vel
            trans_accels[..., axis_idx] = d2y_dq2 * coord_vel ** 2 + dy_dq * coord_acc

        return trans_vels, trans_accels

    def _joint_torque(self, joint: Joint, F: torch.Tensor, rot_angles: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """tau = S^T F of the joint for a spatial force F (B, T, 6) on the child body."""
        B, T, _ = q.shape
        device = q.device
        dtype = q.dtype
        num_rot = joint.num_rot_coords
        num_trans = joint.num_trans_coords

        tau = torch.zeros(B, T, num_rot + num_trans, device=device, dtype=dtype)

        axes_rot_child, axes_trans_child, _ = self._joint_axes(joint, rot_angles)

        # Rotations: axis . moment about the origin of M (the force is given at the body origin)
        r = -joint.child_offset.to(device=device, dtype=dtype)  # from M to the body origin
        r_cross_F = torch.cross(r.view(1, 1, 3), F[..., 3:], dim=-1)
        M_joint = F[..., :3] + r_cross_F
        for i in range(num_rot):
            axis_child = axes_rot_child[..., i, :]
            tau[..., i] = torch.einsum('...i,...i->...', M_joint, axis_child)

        # Translations: axis . force
        for i in range(num_trans):
            axis_child = axes_trans_child[..., i, :]
            tau[..., num_rot + i] = torch.einsum('...i,...i->...', F[..., 3:], axis_child)

        # A spline translation y(q) of a rotational coordinate adds y'(q) (axis . force) to that coordinate,
        # as both parts belong to the same mobility of the FunctionBased mobilizer.
        if joint.trans_splines:
            rot_name_to_idx = {name: idx for idx, name in enumerate(joint.rot_coord_names)}
            for info in joint.trans_splines.values():
                coord_name = info['coordinate']
                coord_idx = self.chain.coord_index[coord_name]
                coord_val = q[..., coord_idx]

                dy_dq = info['spline'].derivative(coord_val, order=1).to(device=device, dtype=dtype)

                axis_child = axes_trans_child[..., info['axis_idx'], :]
                tau_linear = torch.einsum('...i,...i->...', F[..., 3:], axis_child)

                rot_idx = rot_name_to_idx[coord_name]
                tau[..., rot_idx] = tau[..., rot_idx] + tau_linear * dy_dq

        return tau

    def _grf_torque(self, foot_body: str, grf: torch.Tensor, cop: torch.Tensor,
                    body_transforms: Dict[str, Tuple[torch.Tensor, torch.Tensor]], q: torch.Tensor) -> torch.Tensor:
        """J^T f_ext (B, T, C) of a ground reaction on foot_body: the wrench is carried from the foot to the root,
        and each joint on the way takes S^T of it."""
        tau_ext = torch.zeros_like(q)

        force = grf[..., :3]
        moment_cop = grf[..., 3:]

        R_foot, t_foot = body_transforms[foot_body]

        # Wrench at the foot origin in foot coordinates; the moment is shifted from the COP in the ground frame
        force_body = torch.einsum('btji,btj->bti', R_foot, force)
        r = cop - t_foot
        r_cross_f = torch.cross(r, force, dim=-1)
        moment_body = torch.einsum('btji,btj->bti', R_foot, moment_cop + r_cross_f)

        f_ext = torch.cat([moment_body, force_body], dim=-1)

        current_body = foot_body
        while current_body != 'ground':
            joint_name = self.chain.get_parent_joint(current_body)
            joint = self.chain.joints[joint_name]
            parent_body = joint.parent_body

            rot_angles, _ = self._joint_coords(joint_name, q)
            tau_joint = self._joint_torque(joint, f_ext, rot_angles, q)
            for i, idx in enumerate(self._joint_to_coord_indices[joint_name]):
                tau_ext[..., idx] = tau_joint[..., i]

            X_force = self._parent_to_child(body_transforms, parent_body, current_body).force_transform()
            f_ext = torch.einsum('...ij,...j->...i', X_force, f_ext)

            current_body = parent_body

        return tau_ext
