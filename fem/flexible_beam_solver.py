"""線形弾性のはり組み立てと、平均加速度法による Newmark 積分。"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ..rigid_dynamics.rigid_link_model import _array
from .beam_element import BeamSection, _beam_frame, beam_matrices


@dataclass(frozen=True)
class BeamElement:
    """メッシュの2節点を結ぶはり要素。

    Attributes:
        start: 始点の節点番号。
        end: 終点の節点番号。
        section: 断面と材料の物性。
        transverse_axis: 任意指定の断面 y 軸の基準方向。
    """

    start: int
    end: int
    section: BeamSection
    transverse_axis: ArrayLike | None = None


@dataclass(frozen=True)
class FlexibleResult:
    """節点ごとの線形弾性応答。

    Attributes:
        displacement: 節点の弾性変位の時系列。
        velocity: 節点の弾性速度の時系列。
        acceleration: 節点の弾性加速度の時系列。
        inertial_nodal_forces: 重力補償を含む節点慣性力。
        nodal_residual: 支点反力を含む節点力の残差。
    """

    displacement: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    inertial_nodal_forces: np.ndarray
    nodal_residual: np.ndarray


def assemble_beams(nodes, elements):
    """固定参照配置のはりメッシュを組み立てる。

    Args:
        nodes: 世界座標系の節点位置。形状は (nodes, 3)。
        elements: 節点を2点ずつ結ぶはり要素の列。

    Returns:
        節点自由度順の、全体質量行列と全体剛性行列。
    """
    nodes = np.asarray(nodes, dtype=float)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or not np.isfinite(nodes).all():
        raise ValueError('nodes must be a finite (n, 3) array')
    size = 6 * len(nodes)
    mass = np.zeros((size, size))
    stiffness = np.zeros_like(mass)
    for element in elements:
        start, end = element.start, element.end
        if not all(isinstance(i, (int, np.integer)) and 0 <= i < len(nodes) for i in (start, end)):
            raise ValueError('beam node indices must be valid integers')
        vector = nodes[end] - nodes[start]
        transverse = (None if element.transverse_axis is None else
                      _array(element.transverse_axis, (3,), 'transverse axis'))
        rotation, length = _beam_frame(vector, transverse)
        local_m, local_k = beam_matrices(length, element.section)
        mapping = np.kron(np.eye(4), rotation)
        dofs = np.r_[6 * start + np.arange(6), 6 * end + np.arange(6)]
        mass[np.ix_(dofs, dofs)] += mapping @ local_m @ mapping.T
        stiffness[np.ix_(dofs, dofs)] += mapping @ local_k @ mapping.T
    return mass, stiffness


def newmark_acceleration(displacement_increment, velocity, acceleration, dt):
    """β=1/4、γ=1/2 の Newmark 法で次の加速度を求める。

    Args:
        displacement_increment: ステップ内の変位増分。
        velocity: ステップ開始時の速度。
        acceleration: ステップ開始時の加速度。
        dt: 正の時間刻み [s]。

    Returns:
        ステップ終了時の加速度。
    """
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be finite and positive')
    return 4 * (np.asarray(displacement_increment) / dt - np.asarray(velocity)) / dt - np.asarray(acceleration)


def solve_flexible(mass, stiffness, time, motion_acceleration, *, fixed_dofs=(), nodal_load=None,
                   gravity=(0., 0., -9.81), rayleigh=(0., 0.),
                   initial_displacement=None, initial_velocity=None) -> FlexibleResult:
    """固定参照配置の弾性運動方程式を解く。

    Args:
        mass: 固定参照座標系における全体質量行列。
        stiffness: ``mass`` と同じ座標系と自由度順の全体剛性行列。
        time: 厳密に増加する時刻列 [s]。
        motion_acceleration: 目標運動の加速度。形状は (time, nodes, 6)。
            各節点で並進成分、回転成分の順。
        fixed_dofs: 弾性変形をゼロに固定する節点自由度の添字。
        nodal_load: 任意指定の節点外力。[力, モーメント] の順。
        gravity: 世界座標系における重力加速度。
        rayleigh: 質量比例、剛性比例の減衰係数。
        initial_displacement: 任意指定の節点の初期弾性変位。
        initial_velocity: 任意指定の節点の初期弾性速度。

    Returns:
        弾性応答と節点力の残差。拘束自由度の残差は支点反力、自由自由度の残差はゼロ。
    """
    time = np.asarray(time, dtype=float)
    if time.ndim != 1 or not time.size or not np.isfinite(time).all() or (np.diff(time) <= 0).any():
        raise ValueError('time must be finite and strictly increasing')
    motion = np.asarray(motion_acceleration, dtype=float)
    if (motion.ndim != 3 or motion.shape[0] != len(time) or motion.shape[2] != 6
            or not motion.shape[1] or not np.isfinite(motion).all()):
        raise ValueError('motion_acceleration must be finite with shape (time, nodes, 6)')
    dofs = 6 * motion.shape[1]
    mass = _array(mass, (dofs, dofs), 'mass')
    stiffness = _array(stiffness, (dofs, dofs), 'stiffness')
    for name, matrix in (('mass', mass), ('stiffness', stiffness)):
        if not np.allclose(matrix, matrix.T):
            raise ValueError(f'{name} matrix must be symmetric')
    a, b = _array(rayleigh, (2,), 'rayleigh')
    if a < 0 or b < 0:
        raise ValueError('Rayleigh coefficients must be nonnegative')
    damping = a * mass + b * stiffness
    gravity = np.tile(np.r_[_array(gravity, (3,), 'gravity'), np.zeros(3)], motion.shape[1])
    applied = np.zeros_like(motion) if nodal_load is None else np.broadcast_to(nodal_load, motion.shape)
    if not np.isfinite(applied).all():
        raise ValueError('nodal_load must be finite')
    reference = motion.reshape(len(time), dofs) - gravity
    forcing = applied.reshape(len(time), dofs) - reference @ mass.T

    fixed = tuple(fixed_dofs)
    if not all(isinstance(i, (int, np.integer)) and 0 <= i < dofs for i in fixed):
        raise ValueError('fixed_dofs must contain valid flat DOF indices')
    free = np.ones(dofs, dtype=bool)
    free[list(fixed)] = False
    idx = np.ix_(free, free)
    displacement = np.zeros_like(forcing)
    velocity = np.zeros_like(forcing)
    acceleration = np.zeros_like(forcing)
    for name, initial, state in (('initial_displacement', initial_displacement, displacement),
                                 ('initial_velocity', initial_velocity, velocity)):
        if initial is not None:
            state[0] = _array(initial, motion.shape[1:], name).ravel()
            if (state[0, ~free] != 0).any():
                raise ValueError(f'{name} must be zero at fixed DOFs')

    if free.any():
        mf, cf, kf = mass[idx], damping[idx], stiffness[idx]
        # A massless free DOF requires a different (DAE) integrator.
        try:
            np.linalg.cholesky(mf)
        except np.linalg.LinAlgError as error:
            raise ValueError('free DOFs require a positive definite mass matrix') from error
        acceleration[0, free] = np.linalg.solve(
            mf, forcing[0, free] - cf @ velocity[0, free] - kf @ displacement[0, free]
        )
        for i, dt in enumerate(np.diff(time), 1):
            u0, v0, a0 = displacement[i-1, free], velocity[i-1, free], acceleration[i-1, free]
            u_pred = u0 + dt*v0 + dt**2*a0/4
            v_pred = v0 + dt*a0/2
            effective_mass = mf + dt*cf/2 + dt**2*kf/4
            acceleration[i, free] = np.linalg.solve(effective_mass, forcing[i, free] - cf @ v_pred - kf @ u_pred)
            displacement[i, free] = u_pred + dt**2*acceleration[i, free]/4
            velocity[i, free] = v_pred + dt*acceleration[i, free]/2

    inertia = (reference + acceleration) @ mass.T
    residual = inertia + velocity @ damping.T + displacement @ stiffness.T - applied.reshape(len(time), dofs)
    return FlexibleResult(displacement.reshape(motion.shape), velocity.reshape(motion.shape),
                          acceleration.reshape(motion.shape), inertia.reshape(motion.shape),
                          residual.reshape(motion.shape))
