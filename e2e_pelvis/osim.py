"""Reader of OpenSim 4 .osim models built from CustomJoints, such as the scaled Gait2354 models of the data.

Read: the mass properties of the bodies, the joint frames (PhysicalOffsetFrames), the TransformAxes of every
CustomJoint, and the markers. A TransformAxis is either driven by its coordinate directly, or (translations only)
through a SimmSpline of the coordinate as in the knee, or it has no coordinate and is the constant 0. Other joint
types with coordinates and other transform functions raise a ValueError. Muscles, constraints and the gravity of
the model are not read.
"""

import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .kinematic_chain import Body, Joint, KinematicChain
from .simmspline import SimmSpline


def _floats(elem: Optional[ET.Element], default: Optional[List[float]] = None) -> List[float]:
    if elem is not None and elem.text and elem.text.strip():
        return [float(x) for x in elem.text.strip().split()]
    if default is None:
        raise ValueError('a required numeric element is missing or empty')
    return default


def _tensor(values: List[float]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32)


def _text(elem: Optional[ET.Element]) -> Optional[str]:
    return elem.text.strip() if elem is not None and elem.text and elem.text.strip() else None


def _transform_function(axis_elem: ET.Element, label: str) -> Tuple[str, Optional[SimmSpline]]:
    """('zero', None), ('identity', None) or ('spline', SimmSpline) for the function of a TransformAxis."""
    function = axis_elem.find("*[@name='function']")
    if function is None:
        raise ValueError(f'{label}: no transform function')
    scale = 1.0
    if function.tag == 'MultiplierFunction':
        scale = _floats(function.find('scale'), [1.0])[0]
        inner = function.find('function')
        if inner is None or len(inner) != 1:
            raise ValueError(f'{label}: MultiplierFunction without a single inner function')
        function = inner[0]
    if function.tag == 'Constant' and _floats(function.find('value'))[0] * scale == 0.0:
        return 'zero', None
    if function.tag == 'LinearFunction' and _floats(function.find('coefficients')) == [1.0, 0.0] and scale == 1.0:
        return 'identity', None
    if function.tag == 'SimmSpline':
        x = np.array(_floats(function.find('x')))
        y = np.array(_floats(function.find('y')))
        return 'spline', SimmSpline(x, y * scale)
    raise ValueError(f'{label}: unsupported transform function {function.tag}')


def _read_joint(elem: ET.Element) -> Joint:
    name = elem.get('name')
    coord_names: List[str] = []
    limits: Dict[str, Tuple[float, float]] = {}
    for coord in elem.findall('coordinates/Coordinate'):
        lo, hi = _floats(coord.find('range'))
        coord_names.append(coord.get('name'))
        limits[coord.get('name')] = (lo, hi)
    if coord_names and elem.tag != 'CustomJoint':
        raise ValueError(f"joint '{name}' is a {elem.tag}; coordinates are supported for CustomJoint only")

    rot_coords: List[str] = []
    rot_axes: List[torch.Tensor] = []
    trans_coords: List[str] = []
    trans_axes: List[torch.Tensor] = []
    splines = {}
    for axis_elem in elem.findall('SpatialTransform/TransformAxis'):
        axis_name = axis_elem.get('name', '')
        label = f'{name}/{axis_name}'
        kind, spline = _transform_function(axis_elem, label)
        coord = _text(axis_elem.find('coordinates'))
        if coord is None:
            if kind != 'zero':
                raise ValueError(f'{label}: a TransformAxis without a coordinate must be the constant 0')
            continue
        if coord not in limits:
            raise ValueError(f"{label}: coordinate '{coord}' does not belong to the joint")
        axis = _tensor(_floats(axis_elem.find('axis')))
        if axis_name.startswith('rotation') and kind == 'identity':
            rot_coords.append(coord)
            rot_axes.append(axis)
        elif axis_name.startswith('translation') and kind in ('identity', 'spline'):
            if kind == 'spline':
                # trans_axes lists only the translation axes that have a coordinate, so 'translationN' is entry
                # N - 1 only while no constant axis precedes it
                index = int(axis_name[len('translation'):]) - 1
                if index != len(trans_axes):
                    raise ValueError(f'{label}: a spline translation after a constant translation axis')
                splines[axis_name] = {'spline': spline.to_torch(), 'coordinate': coord, 'axis_idx': index}
            trans_coords.append(coord)
            trans_axes.append(axis)
        else:
            raise ValueError(f'{label}: unsupported combination of axis and transform function')

    frames = {}
    for frame in elem.findall('frames/PhysicalOffsetFrame'):
        socket = _text(frame.find('socket_parent')) or ''
        if socket == '/ground':
            body = 'ground'
        elif socket.startswith('/bodyset/'):
            body = socket[len('/bodyset/'):]
        else:
            raise ValueError(f"joint '{name}': frame '{frame.get('name')}' is attached to '{socket}'")
        frames[frame.get('name')] = (body, _floats(frame.find('translation'), [0., 0., 0.]),
                                     _floats(frame.find('orientation'), [0., 0., 0.]))
    parent_body, parent_offset, parent_orientation = frames[_text(elem.find('socket_parent_frame'))]
    child_body, child_offset, child_orientation = frames[_text(elem.find('socket_child_frame'))]

    return Joint(name=name, parent_body=parent_body, child_body=child_body, axes=rot_axes, trans_axes=trans_axes,
                 parent_offset=_tensor(parent_offset), child_offset=_tensor(child_offset),
                 parent_orientation=_tensor(parent_orientation), child_orientation=_tensor(child_orientation),
                 coord_names=coord_names, coord_limits=[limits[c] for c in coord_names],
                 rot_coord_names=rot_coords, trans_coord_names=trans_coords, trans_splines=splines)


def read_osim(path: str) -> KinematicChain:
    """Bodies, joints and markers of the model file path."""
    model = ET.parse(path).getroot().find('.//Model')
    if model is None:
        raise ValueError(f'{path}: no Model element')

    markers: Dict[str, Dict[str, torch.Tensor]] = {}
    for marker in model.findall('.//MarkerSet/objects/Marker'):
        socket = _text(marker.find('socket_parent_frame')) or ''
        if not socket.startswith('/bodyset/'):
            raise ValueError(f"marker '{marker.get('name')}' is attached to '{socket}', not to a body")
        offset = _tensor(_floats(marker.find('location'), [0., 0., 0.]))
        markers.setdefault(socket[len('/bodyset/'):], {})[marker.get('name')] = offset

    bodies = []
    for body in model.findall('.//BodySet/objects/Body'):
        name = body.get('name')
        ixx, iyy, izz, ixy, ixz, iyz = _floats(body.find('inertia'), [0.] * 6)
        bodies.append(Body(name=name, marker_offsets=markers.get(name, {}), mass=_floats(body.find('mass'), [0.])[0],
                           inertia=_tensor([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]),
                           mass_center=_tensor(_floats(body.find('mass_center'), [0., 0., 0.]))))
    unknown = set(markers) - {b.name for b in bodies}
    if unknown:
        raise ValueError(f'{path}: markers on unknown bodies {sorted(unknown)}')

    return KinematicChain(bodies, [_read_joint(j) for j in model.find('.//JointSet/objects')])
