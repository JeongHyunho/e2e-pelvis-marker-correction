"""Inverse kinematics and joint moments of one scaled OpenSim model."""

from pathlib import Path
from typing import Dict, Tuple

import torch

from .data import BODY_MARKERS, PELVIS_MARKERS, SAMPLE_INTERVAL
from .fk import ForwardKinematics
from .ik import InverseKinematics
from .inverse_dynamics import InverseDynamics
from .moments import JointMoments

# Marker weights of the IK problem: thigh, knee, shank, ankle, heel, mt5, mt2 of each leg, then the pelvis markers.
MARKER_WEIGHTS = [5, 10, 5, 10, 10, 10, 10] * 2 + [1] * len(PELVIS_MARKERS)
# Locked as in the IK of the data files. The lumbar coordinates have no markers and keep their initial value too.
LOCKED_COORDINATES = ['subtalar_angle_r', 'mtp_angle_r', 'subtalar_angle_l', 'mtp_angle_l']


class Physics:
    """IK and inverse dynamics of one scaled model."""

    def __init__(self, model_path: Path, device: str = 'cpu', ik_max_iters: int = 20):
        self.fk = ForwardKinematics.from_osim(str(model_path)).to(device).eval()
        self.ik = InverseKinematics.from_osim(str(model_path), marker_names=BODY_MARKERS + PELVIS_MARKERS,
                                              marker_weights=MARKER_WEIGHTS, max_iters=ik_max_iters).to(device).eval()
        self.moments = JointMoments(InverseDynamics(self.fk.chain, self.fk), SAMPLE_INTERVAL).to(device)
        self.coord_names = list(self.fk.coord_names)
        self.body_mass = float(sum(body.mass for body in self.fk.chain.bodies.values()))
        # positions of the alternative pelvis markers in the output of self.fk
        self.pelvis_marker_index = [self.fk.marker_names.index(m) for m in PELVIS_MARKERS]

    def solve_ik(self, body_markers: torch.Tensor, pelvis_markers: torch.Tensor, q_init: torch.Tensor,
                 requires_grad: bool = False) -> Tuple[torch.Tensor, Dict]:
        """Fit the coordinates to the markers, starting from q_init. With requires_grad, the result can be
        differentiated with respect to the markers."""
        markers = torch.cat([body_markers, pelvis_markers], dim=2)
        return self.ik.solve(markers, q_init.clone(), locked_coords=LOCKED_COORDINATES, requires_grad=requires_grad)
