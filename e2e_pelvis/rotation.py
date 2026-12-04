"""Rotation matrices: OpenSim frame orientations (body-fixed X-Y-Z angles) and rotations about joint axes."""

import torch


def euler_xyz_to_matrix(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Rotation matrices R = Rx(x) Ry(y) Rz(z) of body-fixed X-Y-Z angles in rad.

    OpenSim uses this convention for the orientation of a PhysicalOffsetFrame.
    """
    cx, sx = torch.cos(x), torch.sin(x)
    cy, sy = torch.cos(y), torch.sin(y)
    cz, sz = torch.cos(z), torch.sin(z)

    r00 = cy * cz
    r01 = -cy * sz
    r02 = sy
    r10 = sx * sy * cz + cx * sz
    r11 = -sx * sy * sz + cx * cz
    r12 = -sx * cy
    r20 = -cx * sy * cz + sx * sz
    r21 = cx * sy * sz + sx * cz
    r22 = cx * cy

    return torch.stack([torch.stack([r00, r01, r02], dim=-1),
                        torch.stack([r10, r11, r12], dim=-1),
                        torch.stack([r20, r21, r22], dim=-1)], dim=-2)


def skew(v: torch.Tensor) -> torch.Tensor:
    """Skew-symmetric matrix of a 3-vector v, so that skew(v) @ w = v x w."""
    return torch.tensor([[0., -v[2], v[1]],
                         [v[2], 0., -v[0]],
                         [-v[1], v[0], 0.]], device=v.device, dtype=v.dtype)


def axis_angle_to_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (B, T, 3, 3) about axis by angle (B, T) in rad, by Rodrigues' formula.

    The axis is normalized here; it must be on the device and dtype of angle.
    """
    axis = axis / (torch.norm(axis) + 1e-8)
    K = skew(axis)
    K2 = K @ K

    c = torch.cos(angle).unsqueeze(-1).unsqueeze(-1)
    s = torch.sin(angle).unsqueeze(-1).unsqueeze(-1)
    eye = torch.eye(3, device=angle.device, dtype=angle.dtype).unsqueeze(0).unsqueeze(0)

    return eye + s * K.unsqueeze(0).unsqueeze(0) + (1 - c) * K2.unsqueeze(0).unsqueeze(0)
