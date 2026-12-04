"""Differentiable forward kinematics of an OpenSim model: body transforms, marker positions and their Jacobian."""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .kinematic_chain import Joint, KinematicChain
from .osim import read_osim
from .rotation import axis_angle_to_matrix


class ForwardKinematics(nn.Module):
    """Marker positions (B, T, M, 3) in the ground frame from coordinates q (B, T, C).

    marker_names selects and orders the markers (default: all markers of the model).
    """

    def __init__(self, chain: KinematicChain, marker_names: Optional[List[str]] = None):
        super().__init__()
        self.chain = chain
        self._marker_names = marker_names or chain.marker_names
        self._coord_names = chain.coordinate_names

        self._index_markers()
        self._find_joint_chains()
        self._register_buffers()

    @classmethod
    def from_osim(cls, osim_path: str, marker_names: Optional[List[str]] = None) -> 'ForwardKinematics':
        return cls(read_osim(osim_path), marker_names)

    def _index_markers(self):
        self._marker_to_idx = {name: i for i, name in enumerate(self._marker_names)}

        self._marker_to_body: Dict[str, str] = {}
        for marker_name in self._marker_names:
            for body_name, body in self.chain.bodies.items():
                if marker_name in body.marker_offsets:
                    self._marker_to_body[marker_name] = body_name
                    break

        self._body_to_markers: Dict[str, List[str]] = {}
        for marker_name, body_name in self._marker_to_body.items():
            if body_name not in self._body_to_markers:
                self._body_to_markers[body_name] = []
            self._body_to_markers[body_name].append(marker_name)

    def _find_joint_chains(self) -> None:
        """Joints between each body and the ground, which move the markers of the body."""
        self._body_to_joint_chain: Dict[str, List[str]] = {}
        for body_name in self.chain.bodies.keys():
            joint_chain: List[str] = []
            cur_body = body_name
            while True:
                parent_joint = self.chain.get_parent_joint(cur_body)
                if parent_joint is None:
                    break
                joint_chain.append(parent_joint)
                cur_body = self.chain.joints[parent_joint].parent_body
            self._body_to_joint_chain[body_name] = joint_chain

    def _register_buffers(self):
        offsets = []
        for marker_name in self._marker_names:
            body = self.chain.bodies[self._marker_to_body[marker_name]]
            offsets.append(body.marker_offsets[marker_name])
        self.register_buffer('_marker_offsets', torch.stack(offsets))

        for joint_name, joint in self.chain.joints.items():
            self.register_buffer(f'_joint_offset_{joint_name}', joint.parent_offset.clone())
            self.register_buffer(f'_joint_child_offset_{joint_name}', joint.child_offset.clone())
            self.register_buffer(f'_joint_parent_rot_{joint_name}', joint.parent_rot.clone())
            self.register_buffer(f'_joint_child_rot_{joint_name}', joint.child_rot.clone())
            for i, axis in enumerate(joint.axes):
                self.register_buffer(f'_joint_axis_{joint_name}_{i}', axis.clone())

    @property
    def num_coords(self) -> int:
        return len(self._coord_names)

    @property
    def num_markers(self) -> int:
        return len(self._marker_names)

    @property
    def coord_names(self) -> List[str]:
        return self._coord_names.copy()

    @property
    def marker_names(self) -> List[str]:
        return self._marker_names.copy()

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return self._markers(self.body_transforms(q), q)

    def _markers(self, transforms: Dict[str, Tuple[torch.Tensor, torch.Tensor]], q: torch.Tensor) -> torch.Tensor:
        B, T, _ = q.shape
        markers = torch.zeros(B, T, self.num_markers, 3, device=q.device, dtype=q.dtype)
        for body_name, marker_list in self._body_to_markers.items():
            R_body, t_body = transforms[body_name]
            marker_indices = [self._marker_to_idx[name] for name in marker_list]
            offsets = self._marker_offsets[marker_indices].to(device=q.device, dtype=q.dtype)
            markers[:, :, marker_indices, :] = torch.einsum('btij,mj->btmi', R_body, offsets) + t_body.unsqueeze(2)
        return markers

    def body_transforms(self, q: torch.Tensor, joint_info: Optional[Dict[str, Dict[str, object]]] = None
                        ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Orientation R (B, T, 3, 3) and origin t (B, T, 3) of every body in the ground frame, by body name.

        If joint_info is given, it receives the ground-frame joint origin and axes of every joint (see
        _joint_axes_world).
        """
        B, T, _ = q.shape
        device = q.device
        dtype = q.dtype

        transforms = {}
        R_ground = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)
        R_ground = R_ground.expand(B, T, 3, 3).contiguous()
        t_ground = torch.zeros(B, T, 3, device=device, dtype=dtype)
        transforms['ground'] = (R_ground, t_ground)

        coord_index = self.chain.coord_index
        for joint_name in self.chain.joint_order:
            joint = self.chain.joints[joint_name]
            R_parent, t_parent = transforms[joint.parent_body]

            rot_angles = q[..., [coord_index[name] for name in joint.rot_coord_names]]
            if joint.trans_coord_names:
                trans_values = q[..., [coord_index[name] for name in joint.trans_coord_names]]
            else:
                trans_values = torch.zeros(B, T, 0, device=device, dtype=dtype)
            R_joint = self._joint_rotation(joint, rot_angles)
            t_joint = self._joint_translation(joint, trans_values, q)

            offset_parent = getattr(self, f'_joint_offset_{joint_name}').to(device=device, dtype=dtype)
            offset_child = getattr(self, f'_joint_child_offset_{joint_name}').to(device=device, dtype=dtype)
            R_parent_frame = getattr(self, f'_joint_parent_rot_{joint_name}').to(device=device, dtype=dtype)
            R_child_frame = getattr(self, f'_joint_child_rot_{joint_name}').to(device=device, dtype=dtype)

            if joint_info is not None:
                joint_info[joint_name] = self._joint_axes_world(joint, q, R_parent, t_parent, R_parent_frame,
                                                                offset_parent, t_joint)

            # OpenSim/Simbody composition X_PB = X_PF * X_FM(q) * X_MB, with P the parent body, F and M the joint
            # frames in the parent and child body, B the child body, and X_MB the inverse of X_BM.
            R_MB = R_child_frame.transpose(-1, -2)

            # R_child = R_parent @ R_PF @ R_FM @ R_MB
            R_tmp = torch.einsum('btij,jk->btik', R_parent, R_parent_frame)
            R_tmp = torch.einsum('btij,btjk->btik', R_tmp, R_joint)
            R_child = torch.einsum('btij,jk->btik', R_tmp, R_MB)

            # p_PB = p_PF + R_PF p_FM + R_PF R_FM p_MB, with p_MB = -R_MB p_BM (p_BM is the child offset)
            p_MB = -torch.einsum('ij,j->i', R_MB, offset_child)
            p_FM_in_P = torch.einsum('ij,btj->bti', R_parent_frame, t_joint)
            p_MB_in_F = torch.einsum('btij,j->bti', R_joint, p_MB)
            p_MB_in_P = torch.einsum('ij,btj->bti', R_parent_frame, p_MB_in_F)
            p_PB = offset_parent.unsqueeze(0).unsqueeze(0) + p_FM_in_P + p_MB_in_P

            t_child = torch.einsum('btij,btj->bti', R_parent, p_PB) + t_parent
            transforms[joint.child_body] = (R_child, t_child)

        return transforms

    def _joint_axes_world(self, joint: Joint, q: torch.Tensor, R_parent: torch.Tensor, t_parent: torch.Tensor,
                          R_parent_frame: torch.Tensor, offset_parent: torch.Tensor, t_joint: torch.Tensor
                          ) -> Dict[str, object]:
        """Ground-frame origin of joint frame M ('origin') and the axes of the joint's coordinates: 'rot_axes', a list
        of (coord_idx, axis), and 'trans_axes', a list of (coord_idx, axis, d translation / d coordinate)."""
        B, T, _ = q.shape
        device = q.device
        dtype = q.dtype

        R_joint_frame_world = torch.einsum('btij,jk->btik', R_parent, R_parent_frame)
        p_FM_in_P = torch.einsum('ij,btj->bti', R_parent_frame, t_joint)
        joint_origin_world = t_parent + torch.einsum('btij,btj->bti', R_parent,
                                                     offset_parent.unsqueeze(0).unsqueeze(0) + p_FM_in_P)

        rot_axes_world: List[Tuple[int, torch.Tensor]] = []
        trans_axes_world: List[Tuple[int, torch.Tensor, torch.Tensor]] = []

        # Rotations are body-fixed, R_FM = R_0(q0) R_1(q1) R_2(q2), so in the ground frame axis i is
        #   e_i = R_parent R_PF R_0 ... R_(i-1) axis_i
        R_accum = R_joint_frame_world
        for i, axis in enumerate(joint.axes):
            coord_idx = self.chain.coord_index[joint.rot_coord_names[i]]
            axis_tensor = axis.to(device=device, dtype=dtype)
            axis_world = torch.einsum('btij,j->bti', R_accum, axis_tensor)
            rot_axes_world.append((coord_idx, axis_world))
            angle_i = q[..., coord_idx]
            R_i = axis_angle_to_matrix(axis_tensor, angle_i)
            R_accum = torch.einsum('btij,btjk->btik', R_accum, R_i)

        # Translation axes are fixed in F; a spline translation moves along its axis at the spline slope
        if joint.trans_splines:
            for info in joint.trans_splines.values():
                coord_idx = self.chain.coord_index[info['coordinate']]
                coord_val = q[..., coord_idx]
                torch_spline = info['spline']
                scale = torch_spline.derivative(coord_val, order=1)
                axis_vec = joint.trans_axes[info['axis_idx']]
                axis_world = torch.einsum('btij,j->bti', R_joint_frame_world, axis_vec.to(device=device, dtype=dtype))
                trans_axes_world.append((coord_idx, axis_world, scale))
        else:
            for i, axis in enumerate(joint.trans_axes):
                coord_idx = self.chain.coord_index[joint.trans_coord_names[i]]
                axis_world = torch.einsum('btij,j->bti', R_joint_frame_world, axis.to(device=device, dtype=dtype))
                scale = torch.ones(B, T, device=device, dtype=dtype)
                trans_axes_world.append((coord_idx, axis_world, scale))

        return {'origin': joint_origin_world, 'rot_axes': rot_axes_world, 'trans_axes': trans_axes_world}

    def marker_jacobian(self, q: torch.Tensor, free_indices: torch.Tensor) -> torch.Tensor:
        """Jacobian (B, T, M * 3, F) of the marker positions with respect to the coordinates free_indices, from the
        joint axes: axis x (marker - joint origin) for a rotation, the axis times the translation rate for a
        translation."""
        B, T, _ = q.shape
        joint_info: Dict[str, Dict[str, object]] = {}
        transforms = self.body_transforms(q, joint_info)
        markers = self._markers(transforms, q)

        num_free = len(free_indices)
        J = torch.zeros(B, T, self.num_markers, 3, num_free, device=q.device, dtype=q.dtype)
        free_map = {int(idx): i for i, idx in enumerate(free_indices.tolist())}

        for body_name, marker_list in self._body_to_markers.items():
            marker_indices = [self._marker_to_idx[name] for name in marker_list]
            p_markers = markers[:, :, marker_indices, :]

            for joint_name in self._body_to_joint_chain[body_name]:
                info = joint_info[joint_name]
                rel = p_markers - info['origin'].unsqueeze(2)

                for coord_idx, axis_world in info['rot_axes']:
                    col = free_map.get(int(coord_idx))
                    if col is None:
                        continue
                    axis_expanded = axis_world.unsqueeze(2).expand_as(rel)
                    dp = torch.cross(axis_expanded, rel, dim=-1)
                    J[:, :, marker_indices, :, col] += dp

                for coord_idx, axis_world, scale in info['trans_axes']:
                    col = free_map.get(int(coord_idx))
                    if col is None:
                        continue
                    axis_expanded = axis_world.unsqueeze(2)
                    scale_expanded = scale.unsqueeze(-1).unsqueeze(2)
                    dp = axis_expanded * scale_expanded
                    if dp.shape[2] == 1 and len(marker_indices) > 1:
                        dp = dp.expand(B, T, len(marker_indices), 3)
                    J[:, :, marker_indices, :, col] += dp

        return J.reshape(B, T, self.num_markers * 3, num_free)

    def _joint_rotation(self, joint: Joint, angles: torch.Tensor) -> torch.Tensor:
        """R_FM, the rotations about the joint axes in order (body-fixed)."""
        B, T = angles.shape[:2]
        R = torch.eye(3, device=angles.device, dtype=angles.dtype).unsqueeze(0).unsqueeze(0)
        R = R.expand(B, T, 3, 3).contiguous()
        for i in range(len(joint.axes)):
            angle = angles[..., i]
            axis_tensor = getattr(self, f'_joint_axis_{joint.name}_{i}').to(device=angles.device, dtype=angles.dtype)
            R_i = axis_angle_to_matrix(axis_tensor, angle)
            R = torch.einsum('btij,btjk->btik', R, R_i)
        return R

    def _joint_translation(self, joint: Joint, values: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """p_FM in frame F: the translational coordinates values along their axes, or for a spline joint the spline
        values of the driving coordinates in q."""
        B, T = values.shape[:2]
        device = values.device
        dtype = values.dtype

        t = torch.zeros(B, T, 3, device=device, dtype=dtype)
        if joint.trans_splines:
            for info in joint.trans_splines.values():
                torch_spline = info['spline']
                coord_val = q[..., self.chain.coord_index[info['coordinate']]]
                spline_val = torch_spline(coord_val)
                axis_tensor = joint.trans_axes[info['axis_idx']].to(device=device, dtype=dtype).view(1, 1, 3)
                t = t + axis_tensor * spline_val.unsqueeze(-1)
        else:
            for i, axis in enumerate(joint.trans_axes):
                val = values[..., i:i + 1]
                axis_tensor = axis.to(device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)
                t = t + axis_tensor * val
        return t
