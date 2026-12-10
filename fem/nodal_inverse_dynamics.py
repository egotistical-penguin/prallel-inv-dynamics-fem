"""目標リンク運動に対する節点力と仮想仕事による関節トルク換算。"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ..rigid_dynamics.rigid_link_model import Model, _array
from ..rigid_dynamics.rigid_inverse_dynamics import _broadcast, _joint_poses, _matvec, _transpose
from .beam_element import BeamSection, _interpolation, _XI


@dataclass(frozen=True)
class BeamLink:
    """剛体リンクの参照座標系に取り付けるはり形状。

    Attributes:
        length: はりの局所 +x に沿った長さ [m]。
        section: 断面と材料の物性。
        rotation: はり座標系からリンク座標系へ移す回転。
        origin: はりの始点位置。リンク座標系で表す。
    """

    length: float
    section: BeamSection
    rotation: ArrayLike | None = None
    origin: ArrayLike = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class FEMResult:
    """目標リンク運動に対する節点力と一般化力。

    Attributes:
        tau: モデルの関節順に並ぶ駆動トルクまたは力。
        base_wrench: 基底原点の [モーメント, 力]。基底座標系で表す。
        beam_nodal_forces: 世界座標系における等価節点 [力, モーメント]。
        beam_node_positions: 各はりの両端の位置。
    """

    tau: np.ndarray
    base_wrench: np.ndarray
    beam_nodal_forces: np.ndarray
    beam_node_positions: np.ndarray


def project_nodal_effort(nodal_forces, jacobian):
    """仮想仕事の関係を用いて節点力から関節駆動力を求める。

    Args:
        nodal_forces: 節点 [力, モーメント]。形状は (..., nodes, 6)。
        jacobian: 節点の [並進, 回転] ヤコビアン。形状は (..., nodes, 6, dof)。

    Returns:
        形状 (..., dof) の一般化力。
    """
    forces = np.asarray(nodal_forces)
    jacobian = np.asarray(jacobian)
    if (forces.ndim < 2 or jacobian.ndim < 3 or forces.shape[-1] != 6
            or forces.shape[-2:] != jacobian.shape[-3:-1]):
        raise ValueError('expected nodal forces (..., nodes, 6) and Jacobian (..., nodes, 6, dof)')
    return np.einsum('...nk,...nkj->...j', forces, jacobian)


def revolute_nodal_jacobian(positions, joint_nodes, axes, influences):
    """回転関節軸から節点の速度ヤコビアンを組み立てる。

    Args:
        positions: 世界座標系の節点位置。形状は (..., nodes, 3)。
        joint_nodes: 各関節の原点に対応する節点番号。
        axes: 世界座標系で表した回転関節軸。
        influences: 関節が各節点に作用するかを表す真偽配列 (nodes, joints)。

    Returns:
        世界座標系における節点ヤコビアン。並進成分、回転成分の順。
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
    """はりの分布質量と剛体付加物を含む、目標剛体運動のモデル。

    Args:
        model: 剛体ツリー。はりを割り当てたリンクには、付加物の質量と慣性を設定する。
        beams: 任意指定のリンク名と BeamLink の対応表。はりの出力はこの順序に従う。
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
        """目標運動に必要な節点力と関節駆動力を求める。

        Args:
            q: 関節変位。形状は (..., model.ndof)。
            qd: 関節速度。形状と並び順は ``q`` と同じ。
            qdd: 関節加速度。形状と並び順は ``q`` と同じ。
            gravity: 世界座標系における重力加速度。
            base_position: 基底原点の世界座標系における位置。
            base_rotation: 基底座標系から世界座標系へ移す回転。
            base_velocity: 基底座標系における空間速度。角速度が先。
            base_acceleration: 基底の空間加速度。座標系と並びは ``base_velocity`` と同じ。
            external_wrenches: 任意指定の各リンク原点の [モーメント, 力]。リンク座標系で表す。

        Returns:
            関節駆動力、基底レンチ、はりの節点位置と節点力。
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
