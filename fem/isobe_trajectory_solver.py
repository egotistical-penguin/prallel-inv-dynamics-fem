"""磯部・加藤（2007）第2・3節の柔軟リンク増分計算。"""

from dataclasses import dataclass

import numpy as np

from ..rigid_dynamics.rigid_link_model import _array
from .flexible_beam_solver import newmark_acceleration
from .nodal_inverse_dynamics import project_nodal_effort


@dataclass(frozen=True)
class IsobeStep:
    """行列を組み立てる関数に渡す時刻ステップの情報。

    Attributes:
        index: 現在の時刻ステップの添字。
        time: 現在時刻 [s]。
        motion: 現在の目標節点変位。
        previous_motion: 前ステップの目標節点変位。
        previous_elastic: 前ステップの弾性節点変位。
    """

    index: int
    time: float
    motion: np.ndarray
    previous_motion: np.ndarray
    previous_elastic: np.ndarray


@dataclass(frozen=True)
class IsobeAssembly:
    """節点自由度順の全体行列と内力。

    Attributes:
        mass: 全体質量行列。
        stiffness: 全体接線剛性行列。
        damping: 全体減衰行列。
        previous_internal_force: 前ステップの節点内力を平坦化したベクトル。
    """

    mass: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray
    previous_internal_force: np.ndarray


@dataclass(frozen=True)
class IsobeResult:
    """合成軌道、節点力、関節に換算した駆動力。

    Attributes:
        displacement: 目標運動と弾性応答を足した節点変位。
        velocity: 目標運動と弾性応答を足した節点速度。
        acceleration: 目標運動と弾性応答を足した節点加速度。
        motion_acceleration: 目標運動の節点加速度。
        elastic_displacement: 節点の弾性変位。
        elastic_velocity: 節点の弾性速度。
        elastic_acceleration: 節点の弾性加速度。
        inertial_nodal_forces: 重力補償を含む節点慣性力。
        nodal_force_increments: 隣り合う時刻間の節点慣性力の差分。
        required_nodal_forces: 節点慣性力から既知外力を引いた節点力。
        balance_residual: 増分型運動方程式の残差。全節点自由度を含む。
        tau: トルク換算で指定した関節順の駆動力。
    """

    displacement: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    motion_acceleration: np.ndarray
    elastic_displacement: np.ndarray
    elastic_velocity: np.ndarray
    elastic_acceleration: np.ndarray
    inertial_nodal_forces: np.ndarray
    nodal_force_increments: np.ndarray
    required_nodal_forces: np.ndarray
    balance_residual: np.ndarray
    tau: np.ndarray


def _elastic_basis(fixed_dofs, basis, size):
    fixed = tuple(fixed_dofs)
    if not all(isinstance(i, (int, np.integer)) and 0 <= i < size for i in fixed):
        raise ValueError('fixed_dofs must contain valid flat DOF indices')
    if basis is None:
        free = np.ones(size, dtype=bool)
        free[list(fixed)] = False
        return np.eye(size)[:, free]
    basis = np.asarray(basis, dtype=float)
    if basis.ndim != 2 or basis.shape[0] != size or not np.isfinite(basis).all():
        raise ValueError('elastic_basis must have shape (flat DOFs, independent elastic DOFs)')
    if fixed and (basis[list(fixed)] != 0).any():
        raise ValueError('elastic_basis must be zero on fixed_dofs')
    if basis.shape[1] and np.linalg.matrix_rank(basis) != basis.shape[1]:
        raise ValueError('elastic_basis must have independent columns')
    return basis


def _initial_state(value, shape, name, space=None):
    state = np.zeros(shape) if value is None else _array(value, shape, name)
    if value is not None and space is not None:
        flat = state.ravel()
        coords = np.linalg.lstsq(space, flat, rcond=None)[0]
        if not np.allclose(space @ coords, flat, rtol=1e-10, atol=1e-12):
            raise ValueError(f'{name} must satisfy the elastic constraints')
    return state.ravel()


def solve_isobe_trajectory(
    time, motion, assemble, nodal_jacobian=None, *, joint_projection=None,
    fixed_dofs=(), elastic_basis=None,
    external_loads=None, gravity=(0., 0., -9.81), initial_motion_velocity=None,
    initial_motion_acceleration=None, initial_elastic_displacement=None,
    initial_elastic_velocity=None, motion_velocity=None, motion_acceleration=None,
) -> IsobeResult:
    """式(15)を Newmark 法で解き、節点力と関節駆動力を求める。

    Args:
        time: 厳密に増加する時刻列 [s]。
        motion: 目標変位 (time, nodes, 6)。各節点で並進、回転の順。
        assemble: 現在の IsobeStep を受け取り IsobeAssembly を返す関数。
        nodal_jacobian: 節点ヤコビアンの配列、または合成変位を受け取る関数。
        joint_projection: 合成変位と節点レンチを受け、関節駆動力 (time, joints) を返す関数。
            nodal_jacobian と joint_projection のいずれかを指定する。
        fixed_dofs: 弾性変位をゼロに固定する節点自由度の添字。
        elastic_basis: 弾性変位の許容基底。固定行列または時刻添字から得る関数。
        external_loads: 世界座標系での既知の節点外力。[力, モーメント] の順。
        gravity: 世界座標系における重力加速度 [m/s²]。
        initial_motion_velocity: 目標運動の初期節点速度。
        initial_motion_acceleration: 目標運動の初期節点加速度。
        initial_elastic_displacement: 初期弾性変位。
        initial_elastic_velocity: 初期弾性速度。
        motion_velocity: 任意指定の既知の目標節点速度列。
        motion_acceleration: 任意指定の既知の目標節点加速度列。
            既知の微分を使う場合は速度列と加速度列の両方を与える。
            弾性応答には引き続き Newmark 法を使う。

    Returns:
        合成軌道と関節駆動力を含む IsobeResult。

    Raises:
        ValueError: 入力同士の整合が取れないか、弾性基底が不正。
    """
    if (nodal_jacobian is None) == (joint_projection is None):
        raise ValueError('supply either nodal_jacobian or joint_projection')
    if joint_projection is not None and not callable(joint_projection):
        raise ValueError('joint_projection must be callable')
    time = np.asarray(time, dtype=float)
    if time.ndim != 1 or not time.size or not np.isfinite(time).all() or (np.diff(time) <= 0).any():
        raise ValueError('time must be finite and strictly increasing')
    motion = np.asarray(motion, dtype=float)
    if (motion.ndim != 3 or motion.shape[0] != time.size or motion.shape[2] != 6
            or not motion.shape[1] or not np.isfinite(motion).all()):
        raise ValueError('motion must be finite with shape (time, nodes, 6)')
    count, nodes, _ = motion.shape
    nodal_shape = (nodes, 6)
    size = 6 * nodes
    fixed_dofs = tuple(fixed_dofs)
    moving_basis = elastic_basis if callable(elastic_basis) else None
    space = _elastic_basis(fixed_dofs, moving_basis(0) if moving_basis is not None else elastic_basis, size)
    independent_dofs = space.shape[1]
    grav = np.tile(np.r_[_array(gravity, (3,), 'gravity'), np.zeros(3)], nodes)
    loads = (np.zeros_like(motion) if external_loads is None else
             np.broadcast_to(np.asarray(external_loads, dtype=float), motion.shape))
    if not np.isfinite(loads).all():
        raise ValueError('external_loads must be finite')
    loads = loads.reshape(count, size)

    prescribed_v = np.zeros((count, size))
    prescribed_a = np.zeros_like(prescribed_v)
    displacement = np.zeros_like(prescribed_v)
    velocity = np.zeros_like(prescribed_v)
    acceleration = np.zeros_like(prescribed_v)
    known_derivatives = motion_velocity is not None or motion_acceleration is not None
    if known_derivatives:
        if motion_velocity is None or motion_acceleration is None:
            raise ValueError('supply both motion_velocity and motion_acceleration')
        if initial_motion_velocity is not None or initial_motion_acceleration is not None:
            raise ValueError('initial motion derivatives must come from the supplied series')
        prescribed_v[:] = _array(motion_velocity, motion.shape, 'motion_velocity').reshape(count, size)
        prescribed_a[:] = _array(motion_acceleration, motion.shape, 'motion_acceleration').reshape(count, size)
    else:
        prescribed_v[0] = _initial_state(initial_motion_velocity, nodal_shape, 'initial_motion_velocity')
        prescribed_a[0] = _initial_state(initial_motion_acceleration, nodal_shape, 'initial_motion_acceleration')
    displacement[0] = _initial_state(initial_elastic_displacement, nodal_shape, 'initial_elastic_displacement', space)
    velocity[0] = _initial_state(initial_elastic_velocity, nodal_shape, 'initial_elastic_velocity', space)
    inertial = np.zeros_like(prescribed_v)
    balance = np.zeros_like(prescribed_v)

    for i in range(count):
        previous = max(0, i - 1)
        state = IsobeStep(i, float(time[i]), motion[i], motion[previous], displacement[previous].reshape(nodal_shape))
        assembled = assemble(state)
        mass = _array(assembled.mass, (size, size), 'mass')
        stiffness = _array(assembled.stiffness, (size, size), 'stiffness')
        damping = _array(assembled.damping, (size, size), 'damping')
        internal = _array(assembled.previous_internal_force, (size,), 'previous_internal_force')
        if i == 0:
            rhs = loads[0] - internal - mass @ (prescribed_a[0] - grav) - damping @ velocity[0]
            if space.shape[1]:
                acceleration[0] = space @ np.linalg.solve(space.T @ mass @ space, space.T @ rhs)
            incremental_load = internal
        else:
            dt = time[i] - time[previous]
            if not known_derivatives:
                motion_increment = (motion[i] - motion[previous]).ravel()
                # Eqs. (17a,c), with gamma=1/2 and beta=1/4.
                prescribed_a[i] = newmark_acceleration(motion_increment, prescribed_v[previous], prescribed_a[previous], dt)
                prescribed_v[i] = prescribed_v[previous] + dt * (prescribed_a[previous] + prescribed_a[i]) / 2

            # Eq. (18), directly in the unknown elastic displacement increment.
            old_v, old_a = velocity[previous], acceleration[previous]
            effective = stiffness + (2 / dt) * damping + (4 / dt**2) * mass
            rhs = (loads[i] - internal - mass @ (prescribed_a[i] - grav)
                   + mass @ (4 * old_v / dt + old_a) + damping @ old_v)
            increment = np.zeros(size)
            if moving_basis is not None:
                space = _elastic_basis(fixed_dofs, moving_basis(i), size)
                if space.shape[1] != independent_dofs:
                    raise ValueError('elastic_basis must keep the same number of independent DOFs')
                # The new displacement, rather than the increment, must lie
                # in the current space when a rigid offset changes direction.
                increment = -displacement[previous]
                rhs -= effective @ increment
            if independent_dofs:
                increment = increment + space @ np.linalg.solve(space.T @ effective @ space, space.T @ rhs)
            displacement[i] = displacement[previous] + increment
            acceleration[i] = newmark_acceleration(increment, old_v, old_a, dt)
            velocity[i] = old_v + dt * (old_a + acceleration[i]) / 2
            incremental_load = internal + stiffness @ increment

        # Eqs. (4)–(6) use the total acceleration from the combined trajectory.
        # Internal force and damping belong to the deformation solve, Eq. (15).
        inertial[i] = mass @ (prescribed_a[i] + acceleration[i] - grav)
        balance[i] = inertial[i] + damping @ velocity[i] + incremental_load - loads[i]

    displacement = displacement.reshape(motion.shape)
    total = motion + displacement
    required = (inertial - loads).reshape(motion.shape)
    if joint_projection is None:
        jacobian = nodal_jacobian(total) if callable(nodal_jacobian) else nodal_jacobian
        tau = project_nodal_effort(required, jacobian)
    else:
        tau = np.asarray(joint_projection(total, required), dtype=float)
        if tau.ndim != 2 or tau.shape[0] != count or not np.isfinite(tau).all():
            raise ValueError('joint_projection must return finite values shaped (time, joints)')
    return IsobeResult(total, (prescribed_v + velocity).reshape(motion.shape),
                       (prescribed_a + acceleration).reshape(motion.shape),
                       prescribed_a.reshape(motion.shape), displacement, velocity.reshape(motion.shape),
                       acceleration.reshape(motion.shape), inertial.reshape(motion.shape),
                       np.diff(inertial, axis=0).reshape(count - 1, *nodal_shape), required,
                       balance.reshape(motion.shape), tau)
