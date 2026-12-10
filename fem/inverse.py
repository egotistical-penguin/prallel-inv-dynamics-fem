"""FEM nodal loads and virtual-work projection for prescribed link motion."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ..model import Model, _array
from ..solver import _broadcast, _joint_poses, _matvec, _transpose
from .beam import BeamSection, _interpolation, _XI


@dataclass(frozen=True)
class BeamLink:
    """Beam geometry attached to a rigid link's reference frame.

    Attributes:
        length: Beam length along local +x.
        section: Section and material properties.
        rotation: Rotation from beam axes to link axes.
        origin: Position of the beam start in link axes.
    """

    length: float
    section: BeamSection
    rotation: ArrayLike | None = None
    origin: ArrayLike = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class FEMResult:
    """Nodal loads and generalized efforts for prescribed link motion.

    Attributes:
        tau: Joint efforts in model joint order.
        base_wrench: [moment, force] at the base origin, in base axes.
        beam_nodal_forces: Equivalent nodal [force, moment] in world axes.
        beam_node_positions: Positions of the two endpoints of each beam.
    """

    tau: np.ndarray
    base_wrench: np.ndarray
    beam_nodal_forces: np.ndarray
    beam_node_positions: np.ndarray


def project_nodal_effort(nodal_forces, jacobian):
    """Apply virtual work to obtain joint efforts from nodal loads.

    Args:
        nodal_forces: Nodal [force, moment] with shape (..., nodes, 6).
        jacobian: Nodal [linear, angular] Jacobian with shape (..., nodes, 6, dof).

    Returns:
        Generalized efforts with shape (..., dof).
    """
    forces = np.asarray(nodal_forces)
    jacobian = np.asarray(jacobian)
    if (forces.ndim < 2 or jacobian.ndim < 3 or forces.shape[-1] != 6
            or forces.shape[-2:] != jacobian.shape[-3:-1]):
        raise ValueError('expected nodal forces (..., nodes, 6) and Jacobian (..., nodes, 6, dof)')
    return np.einsum('...nk,...nkj->...j', forces, jacobian)


def revolute_nodal_jacobian(positions, joint_nodes, axes, influences):
    """Build a nodal velocity Jacobian for a set of revolute axes.

    Args:
        positions: World node positions with shape (..., nodes, 3).
        joint_nodes: Node index at each joint origin.
        axes: Revolute axes expressed in world coordinates.
        influences: Boolean (nodes, joints) incidence array.

    Returns:
        World nodal Jacobian with linear components before angular components.
    """
    positions = np.asarray(positions, dtype=float)
    if positions.ndim < 2 or positions.shape[-1] != 3 or not np.isfinite(positions).all():
        raise ValueError('positions must be finite with shape (..., nodes, 3)')
    nodes = positions.shape[-2]
    joint_nodes = tuple(joint_nodes)
    if not all(isinstance(i, (int, np.integer)) and 0 <= i < nodes for i in joint_nodes):
        raise ValueError('joint_nodes must contain valid node indices')
    influences = np.asarray(influences, dtype=bool)
    if influences.shape != (nodes, len(joint_nodes)):
        raise ValueError('influences must have shape (nodes, joints)')
    axes = _broadcast(axes, positions.shape[:-2], (len(joint_nodes), 3), 'axes')
    norm = np.linalg.norm(axes, axis=-1, keepdims=True)
    if (norm <= 0).any() or not np.isfinite(norm).all():
        raise ValueError('joint axes must have nonzero finite length')
    arm = positions[..., :, None, :] - positions[..., None, joint_nodes, :]
    angular = np.broadcast_to((axes / norm)[..., None, :, :], arm.shape)
    linear = np.cross(angular, arm)
    return _transpose(np.concatenate((linear, angular), axis=-1) * influences[..., None])


def _check_rotation(rotation, name):
    if (not np.allclose(_transpose(rotation) @ rotation, np.eye(3), rtol=0, atol=1e-9)
            or (np.linalg.det(rotation) <= 0).any()):
        raise ValueError(f'{name} must contain proper rotations')


def _world_kinematics(model, q, qd, qdd, base_p, base_rotation, base_v, base_a):
    relative_r, relative_p = _joint_poses(model, q)
    rotation = np.empty_like(relative_r)
    position = np.empty_like(relative_p)
    omega = np.empty_like(relative_p)
    alpha = np.empty_like(relative_p)
    acceleration = np.empty_like(relative_p)

    rates = np.zeros((len(q), model.nlinks))
    rates[:, model._joints] = qd
    second = np.zeros_like(rates)
    second[:, model._joints] = qdd
    base_omega = _matvec(base_rotation, base_v[:, :3])
    base_alpha = _matvec(base_rotation, base_a[:, :3])
    base_acc = _matvec(base_rotation, base_a[:, 3:] + np.cross(base_v[:, :3], base_v[:, 3:]))
    for i in model._order:
        parent = model._parents[i]
        if parent == -1:
            r_p, p_p, w_p, dw_p, a_p = base_rotation, base_p, base_omega, base_alpha, base_acc
        else:
            r_p, p_p = rotation[:, parent], position[:, parent]
            w_p, dw_p, a_p = omega[:, parent], alpha[:, parent], acceleration[:, parent]
        rotation[:, i] = r_p @ relative_r[:, i]
        offset = _matvec(r_p, relative_p[:, i])
        position[:, i] = p_p + offset
        angular_axis = _matvec(rotation[:, i], model._motion[i, :3])
        linear_axis = _matvec(rotation[:, i], model._motion[i, 3:])
        w_joint = angular_axis * rates[:, i, None]
        v_joint = linear_axis * rates[:, i, None]
        omega[:, i] = w_p + w_joint
        alpha[:, i] = dw_p + np.cross(w_p, w_joint) + angular_axis * second[:, i, None]
        acceleration[:, i] = (a_p + np.cross(dw_p, offset) + np.cross(w_p, np.cross(w_p, offset))
                              + 2 * np.cross(w_p, v_joint) + linear_axis * second[:, i, None])
    return rotation, position, omega, alpha, acceleration


class FEMModel:
    """Prescribed rigid motion with distributed beam mass and rigid attachments.

    Args:
        model: Rigid tree. Links with beam definitions retain only additional
            attached mass and inertia in the rigid model.
        beams: Optional link-name mapping to BeamLink definitions. Beam output
            follows the mapping's order.
    """

    def __init__(self, model: Model, beams=None):
        self.model = model
        self.beam_names = tuple(beams) if beams is not None else ()
        indices = {name: i for i, name in enumerate(model.link_names)}
        length, frame, origin, interpolation, properties = [], [], [], [], []
        for name in self.beam_names:
            if name not in indices:
                raise ValueError(f'unknown beam link {name!r}')
            beam = beams[name]
            rotation = np.eye(3) if beam.rotation is None else _array(beam.rotation, (3, 3), 'beam rotation')
            _check_rotation(rotation, 'beam rotation')
            shape, _, weights = _interpolation(beam.length)
            length.append(beam.length)
            frame.append(rotation)
            origin.append(_array(beam.origin, (3,), 'beam origin'))
            interpolation.append(weights[:, None, None] * shape)
            properties.append(beam.section.line_inertia)
        self._beam_indices = np.array([indices[name] for name in self.beam_names], dtype=np.intp)
        self._length = np.array(length)
        self._frame = np.array(frame).reshape(-1, 3, 3)
        self._origin = np.array(origin).reshape(-1, 3)
        self._interpolation = np.array(interpolation).reshape(-1, len(_XI), 6, 12)
        self._properties = np.array(properties).reshape(-1, 4)

        self._mass = model._inertia[:, 3, 3]
        cross = model._inertia[:, :3, 3:]
        self._first_moment = cross[:, [2, 0, 1], [1, 2, 0]]
        self._inertia_at_origin = model._inertia[:, :3, :3]
        path = np.eye(model.nlinks, dtype=bool)
        for link in model._order[1:]:
            path[link] |= path[model._parents[link]]
        self._influences = path[:, model._joints]

    def _beam_loads(self, rotation, position, omega, alpha, acceleration):
        indices = self._beam_indices
        body_axes = rotation[:, indices]
        beam_axes = body_axes @ self._frame
        to_beam = _transpose(beam_axes)
        offset = _matvec(body_axes, self._origin)
        w = omega[:, indices]
        dw = alpha[:, indices]
        beam_acc = acceleration[:, indices] + np.cross(dw, offset) + np.cross(w, np.cross(w, offset))
        w = _matvec(to_beam, w)[..., None, :]
        dw = _matvec(to_beam, dw)[..., None, :]
        beam_acc = _matvec(to_beam, beam_acc)[..., None, :]
        arm = self._length[:, None, None] * _XI[:, None] * np.array([1., 0., 0.])
        linear = beam_acc + np.cross(dw, arm) + np.cross(w, np.cross(w, arm))
        mass = self._properties[None, :, None, :1]
        inertia = self._properties[None, :, None, 1:]
        moments = np.broadcast_to(inertia * dw + np.cross(w, inertia * w), linear.shape)
        density = np.concatenate((mass * linear, moments), axis=-1)
        local = np.einsum('egki,begk->bei', self._interpolation, density).reshape(len(rotation), len(indices), 2, 6)
        forces = _matvec(beam_axes[:, :, None], local[..., :3])
        moments = _matvec(beam_axes[:, :, None], local[..., 3:])
        ends = np.array([0., 1.])[None, :, None] * (self._length[:, None] * np.array([1., 0., 0.]))[:, None]
        node_offset = offset[:, :, None] + _matvec(beam_axes[:, :, None], ends)
        return forces, moments, node_offset, position[:, indices, None] + node_offset

    def inverse_dynamics(self, q, qd, qdd, *, gravity=(0., 0., -9.81), base_position=(0., 0., 0.),
                         base_rotation=None, base_velocity=None, base_acceleration=None,
                         external_wrenches=None) -> FEMResult:
        """Recover nodal forces and joint efforts from prescribed motion.

        Args:
            q: Joint positions with shape (..., model.ndof).
            qd: Joint velocities with the same shape as ``q``.
            qdd: Joint accelerations with the same shape as ``q``.
            gravity: World gravity vector.
            base_position: World position of the base origin.
            base_rotation: Rotation from base axes to world axes.
            base_velocity: Base velocity in base axes, angular components first.
            base_acceleration: Base spatial acceleration in the same axes and order.
            external_wrenches: Optional link-local [moment, force] at link origins.

        Returns:
            Joint efforts, base wrench, and beam-node positions and loads.
        """
        model = self.model
        q, qd, qdd = (np.asarray(state, dtype=float) for state in (q, qd, qdd))
        if q.ndim == 0 or q.shape[-1] != model.ndof:
            raise ValueError('q must have shape (..., model.ndof)')
        if any(state.shape != q.shape or not np.isfinite(state).all() for state in (q, qd, qdd)):
            raise ValueError('q, qd and qdd must be finite and have the same shape')
        batch = q.shape[:-1]
        count = int(np.prod(batch, dtype=np.intp))
        q, qd, qdd = (state.reshape(count, model.ndof) for state in (q, qd, qdd))

        def field(value, default, shape, name):
            return _broadcast(default if value is None else value, batch, shape, name).reshape(count, *shape)

        base_r = field(base_rotation, np.eye(3), (3, 3), 'base_rotation')
        _check_rotation(base_r, 'base_rotation')
        base_p = field(base_position, np.zeros(3), (3,), 'base_position')
        base_v = field(base_velocity, np.zeros(6), (6,), 'base_velocity')
        base_a = field(base_acceleration, np.zeros(6), (6,), 'base_acceleration')
        loads = field(external_wrenches, np.zeros((model.nlinks, 6)), (model.nlinks, 6), 'external_wrenches')
        rotation, position, omega, alpha, acceleration = _world_kinematics(model, q, qd, qdd, base_p, base_r, base_v, base_a)
        acceleration -= field(gravity, np.zeros(3), (3,), 'gravity')[:, None]

        first_moment = _matvec(rotation, self._first_moment)
        inertia = rotation @ self._inertia_at_origin @ _transpose(rotation)
        force = (self._mass[:, None] * acceleration + np.cross(alpha, first_moment)
                 + np.cross(omega, np.cross(omega, first_moment)) - _matvec(rotation, loads[..., 3:]))
        moment = (_matvec(inertia, alpha) + np.cross(omega, _matvec(inertia, omega))
                  + np.cross(first_moment, acceleration) - _matvec(rotation, loads[..., :3]))

        f, m, offset, nodes = self._beam_loads(rotation, position, omega, alpha, acceleration)
        # Condense each pair of equivalent nodal loads to its link origin.
        force[:, self._beam_indices] += f.sum(axis=2)
        moment[:, self._beam_indices] += (m + np.cross(offset, f)).sum(axis=2)

        joints = model._joints
        angular = _matvec(rotation[:, joints], model._motion[joints, :3])
        linear = _matvec(rotation[:, joints], model._motion[joints, 3:])
        arm = position[:, :, None] - position[:, None, joints]
        generalized_moment = moment[:, :, None] + np.cross(arm, force[:, :, None])
        tau = (np.einsum('bnjk,bjk,nj->bj', generalized_moment, angular, self._influences)
               + np.einsum('bnk,bjk,nj->bj', force, linear, self._influences) + model._armature * qdd)
        base_force = _matvec(_transpose(base_r), force.sum(axis=1))
        base_moment = _matvec(_transpose(base_r), (moment + np.cross(position - base_p[:, None], force)).sum(axis=1))
        return FEMResult(tau.reshape(*batch, model.ndof),
                         np.concatenate((base_moment, base_force), axis=-1).reshape(*batch, 6),
                         np.concatenate((f, m), axis=-1).reshape(*batch, len(self.beam_names), 2, 6),
                         nodes.reshape(*batch, len(self.beam_names), 2, 3))
