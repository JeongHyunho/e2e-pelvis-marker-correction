"""Bodies, joints and coordinates of an OpenSim model (see osim.read_osim)."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from .rotation import euler_xyz_to_matrix


@dataclass
class Body:
    """Rigid body. Marker offsets and mass center are in the body frame, inertia is about the mass center."""

    name: str
    marker_offsets: Dict[str, torch.Tensor] = field(default_factory=dict)
    mass: float = 0.0
    inertia: torch.Tensor = field(default_factory=lambda: torch.zeros(3, 3))
    mass_center: torch.Tensor = field(default_factory=lambda: torch.zeros(3))


class Joint:
    """OpenSim CustomJoint between a parent and a child body.

    The joint frame F is fixed in the parent body (parent_offset, parent_rot) and the joint frame M in the child body
    (child_offset, child_rot). The rotation R_FM is the product of the rotations about axes taken in order
    (body-fixed), one per rotational coordinate. The translation of M, expressed in F, is along trans_axes, one per
    translational TransformAxis that has a coordinate. A translation in trans_splines ({TransformAxis name:
    {'spline': SimmSplineTorch, 'coordinate': driving coordinate, 'axis_idx': index into trans_axes}}) is the spline
    of a rotational coordinate instead (the knee).
    """

    def __init__(self, name: str, parent_body: str, child_body: str, axes: List[torch.Tensor],
                 trans_axes: List[torch.Tensor], parent_offset: torch.Tensor, child_offset: torch.Tensor,
                 parent_orientation: torch.Tensor, child_orientation: torch.Tensor, coord_names: List[str],
                 coord_limits: List[Tuple[float, float]], rot_coord_names: List[str], trans_coord_names: List[str],
                 trans_splines: Dict[str, Any]):
        self.name = name
        self.parent_body = parent_body
        self.child_body = child_body
        self.axes = axes
        self.trans_axes = trans_axes
        self.parent_offset = parent_offset
        self.child_offset = child_offset

        # Frame orientations are body-fixed X-Y-Z angles in OpenSim
        self.parent_rot = euler_xyz_to_matrix(parent_orientation[0], parent_orientation[1], parent_orientation[2])
        self.child_rot = euler_xyz_to_matrix(child_orientation[0], child_orientation[1], child_orientation[2])
        self.coord_names = coord_names
        self.rot_coord_names = rot_coord_names
        self.trans_coord_names = trans_coord_names
        self.coord_limits = coord_limits
        self.trans_splines = trans_splines

    @property
    def num_rot_coords(self) -> int:
        return len(self.rot_coord_names)

    @property
    def num_trans_coords(self) -> int:
        return len(self.trans_coord_names)


class KinematicChain:
    """Bodies and joints of a model. Joints, and coordinates within them, keep the order of the .osim file, in which
    every parent body comes before its children."""

    def __init__(self, bodies: List[Body], joints: List[Joint]):
        self.bodies: Dict[str, Body] = {body.name: body for body in bodies}
        self.joints: Dict[str, Joint] = {joint.name: joint for joint in joints}
        self._marker_names = [marker for body in bodies for marker in body.marker_offsets]
        self._coord_names = [coord for joint in joints for coord in joint.coord_names]
        self.coord_index: Dict[str, int] = {coord: i for i, coord in enumerate(self._coord_names)}
        self._body_to_parent_joint = {joint.child_body: joint.name for joint in joints}

    @property
    def coordinate_names(self) -> List[str]:
        return self._coord_names.copy()

    @property
    def marker_names(self) -> List[str]:
        return self._marker_names.copy()

    @property
    def joint_order(self) -> List[str]:
        return list(self.joints)

    def get_parent_joint(self, body_name: str) -> Optional[str]:
        """Name of the joint whose child is body_name; None for the ground."""
        return self._body_to_parent_joint.get(body_name)
