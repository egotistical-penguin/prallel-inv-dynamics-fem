"""Incremental flexible-link framework of Isobe and Kato (2007), §§2–3."""

from dataclasses import dataclass

import numpy as np

from ..model import _array
from .flexible import newmark_acceleration
from .inverse import project_nodal_effort


@dataclass(frozen=True)
class IsobeStep:
    """Configuration supplied to an assembly callback.

    Attributes:
        index: Current sample index.
        time: Current sample time in seconds.
        motion: Current prescribed nodal displacement.
        previous_motion: Prescribed nodal displacement at the preceding step.
        previous_elastic: Elastic nodal displacement at the preceding step.
    """

    index: int
    time: float
    motion: np.ndarray
    previous_motion: np.ndarray
    previous_elastic: np.ndarray


@dataclass(frozen=True)
class IsobeAssembly:
    """System coefficients in flat nodal DOF order.

    Attributes:
        mass: Assembled mass matrix.
        stiffness: Assembled tangent stiffness matrix.
        damping: Assembled damping matrix.
        previous_internal_force: Flat internal-load vector at the preceding step.
    """

    mass: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray
    previous_internal_force: np.ndarray


@dataclass(frozen=True)
class IsobeResult:
    """Trajectory, nodal forces, and projected joint efforts.

    Attributes:
        displacement: Prescribed plus elastic nodal displacement.
        velocity: Prescribed plus elastic nodal velocity.
        acceleration: Prescribed plus elastic nodal acceleration.
        motion_acceleration: Prescribed nodal acceleration.
        elastic_displacement: Elastic nodal displacement.
        elastic_velocity: Elastic nodal velocity.
        elastic_acceleration: Elastic nodal acceleration.
        inertial_nodal_forces: Inertial nodal forces with gravity compensation.
        nodal_force_increments: Differences between successive inertial forces.
        required_nodal_forces: Inertial nodal forces minus known external loads.
        balance_residual: Incremental equilibrium residual in all nodal DOFs.
        tau: Joint efforts in the nodal Jacobian's column order.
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
    time, motion, assemble, nodal_jacobian, *, fixed_dofs=(), elastic_basis=None,
    external_loads=None, gravity=(0., 0., -9.81), initial_motion_velocity=None,
    initial_motion_acceleration=None, initial_elastic_displacement=None,
    initial_elastic_velocity=None, motion_velocity=None, motion_acceleration=None,
) -> IsobeResult:
    """Solve Eq. (15) with Newmark, then recover nodal forces and joint efforts.

    Args:
        time: Strictly increasing sample times in seconds.
        motion: Prescribed displacement (time, nodes, 6), translation first.
        assemble: Callback returning IsobeAssembly for the current IsobeStep.
        nodal_jacobian: Array or callback evaluated at the total displacement.
        fixed_dofs: Flat nodal indices with zero elastic motion.
        elastic_basis: Optional constant basis or callback mapping a sample
            index to a basis of admissible elastic displacements.
        external_loads: Known world nodal loads in [force, moment] order.
        gravity: World gravity vector in meters per second squared.
        initial_motion_velocity: Initial prescribed nodal velocity.
        initial_motion_acceleration: Initial prescribed nodal acceleration.
        initial_elastic_displacement: Initial elastic displacement.
        initial_elastic_velocity: Initial elastic velocity.
        motion_velocity: Optional known prescribed velocity series.
        motion_acceleration: Optional known prescribed acceleration series.
            Supply both derivative series together to use analytical motion
            derivatives while retaining Newmark for the elastic response.

    Returns:
        IsobeResult containing the combined trajectory and its joint efforts.

    Raises:
        ValueError: Inputs are inconsistent or the elastic basis is invalid.
    """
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
    jacobian = nodal_jacobian(total) if callable(nodal_jacobian) else nodal_jacobian
    required = (inertial - loads).reshape(motion.shape)
    tau = project_nodal_effort(required, jacobian)
    return IsobeResult(total, (prescribed_v + velocity).reshape(motion.shape),
                       (prescribed_a + acceleration).reshape(motion.shape),
                       prescribed_a.reshape(motion.shape), displacement, velocity.reshape(motion.shape),
                       acceleration.reshape(motion.shape), inertial.reshape(motion.shape),
                       np.diff(inertial, axis=0).reshape(count - 1, *nodal_shape), required,
                       balance.reshape(motion.shape), tau)
