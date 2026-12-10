"""Linear elastic beam assembly and constant-average-acceleration Newmark."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ..model import _array
from .beam import BeamSection, _beam_frame, beam_matrices


@dataclass(frozen=True)
class BeamElement:
    """Beam segment connecting two mesh nodes.

    Attributes:
        start: Start node index.
        end: End node index.
        section: Section and material properties.
        transverse_axis: Optional reference direction for the section y axis.
    """

    start: int
    end: int
    section: BeamSection
    transverse_axis: ArrayLike | None = None


@dataclass(frozen=True)
class FlexibleResult:
    """Linear elastic nodal response.

    Attributes:
        displacement: Elastic nodal displacement over time.
        velocity: Elastic nodal velocity over time.
        acceleration: Elastic nodal acceleration over time.
        inertial_nodal_forces: Total inertial loads with gravity compensation.
        nodal_residual: Force imbalance, including support reactions.
    """

    displacement: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    inertial_nodal_forces: np.ndarray
    nodal_residual: np.ndarray


def assemble_beams(nodes, elements):
    """Assemble a fixed-reference beam mesh.

    Args:
        nodes: World node positions with shape (nodes, 3).
        elements: Beam segments connecting pairs of nodes.

    Returns:
        Dense global mass and stiffness matrices in nodal DOF order.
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
    """Recover the next acceleration, with beta=1/4 and gamma=1/2.

    Args:
        displacement_increment: Change in displacement over the step.
        velocity: Previous velocity.
        acceleration: Previous acceleration.
        dt: Positive time step in seconds.

    Returns:
        Acceleration at the end of the step.
    """
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be finite and positive')
    return 4 * (np.asarray(displacement_increment) / dt - np.asarray(velocity)) / dt - np.asarray(acceleration)


def solve_flexible(mass, stiffness, time, motion_acceleration, *, fixed_dofs=(), nodal_load=None,
                   gravity=(0., 0., -9.81), rayleigh=(0., 0.),
                   initial_displacement=None, initial_velocity=None) -> FlexibleResult:
    """Solve M u_dd + C u_d + K u = f_ext - M(a_reference - g).

    Args:
        mass: Global mass matrix in fixed reference axes.
        stiffness: Global stiffness matrix in the same axes and DOF order.
        time: Strictly increasing sample times in seconds.
        motion_acceleration: Reference accelerations (time, nodes, 6), with
            translations before rotations at each node.
        fixed_dofs: Flat nodal indices with zero elastic motion.
        nodal_load: Optional applied nodal loads in [force, moment] order.
        gravity: World gravity vector.
        rayleigh: Mass and stiffness damping coefficients.
        initial_displacement: Optional initial elastic nodal displacement.
        initial_velocity: Optional initial elastic nodal velocity.

    Returns:
        Elastic response and nodal residual, which equals the support reaction
        on constrained DOFs and vanishes on free DOFs.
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
