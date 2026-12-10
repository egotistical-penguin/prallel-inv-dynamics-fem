"""Batched recursive Newton–Euler inverse dynamics."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike

from .model import Model, _skew


@dataclass(frozen=True)
class InverseDynamicsResult:
    """Joint efforts and required base wrench.

    Attributes:
        tau: Joint efforts in model joint order.
        base_wrench: [moment, force] at the base origin, in base axes.
    """

    tau: np.ndarray
    base_wrench: np.ndarray


def _matvec(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _transpose(matrix):
    return np.swapaxes(matrix, -1, -2)


def _joint_poses(model, q):
    rotation = np.broadcast_to(model._rotation, (len(q), model.nlinks, 3, 3)).copy()
    offset = np.broadcast_to(model._translation, (len(q), model.nlinks, 3)).copy()

    rotating = model._joints[model._revolute]
    angles = q[:, model._revolute, None, None]
    axis = _skew(model._motion[rotating, :3])
    rotation[:, rotating] = rotation[:, rotating] @ (
        np.eye(3) + np.sin(angles) * axis + (1 - np.cos(angles)) * (axis @ axis)
    )

    sliding = model._joints[model._prismatic]
    direction = _matvec(model._rotation[sliding], model._motion[sliding, 3:])
    offset[:, sliding] += q[:, model._prismatic, None] * direction
    return rotation, offset


def _transforms(model, q):
    rotation, offset = _joint_poses(model, q)
    child_from_parent = _transpose(rotation)
    transform = np.zeros((len(q), model.nlinks, 6, 6))
    transform[..., :3, :3] = child_from_parent
    transform[..., 3:, 3:] = child_from_parent
    transform[..., 3:, :3] = -child_from_parent @ _skew(offset)
    return transform


def _motion_cross(v, u):
    angular = np.cross(v[..., :3], u[..., :3])
    linear = np.cross(v[..., :3], u[..., 3:]) + np.cross(v[..., 3:], u[..., :3])
    return np.concatenate((angular, linear), axis=-1)


def _force_cross(v, f):
    moment = np.cross(v[..., :3], f[..., :3]) + np.cross(v[..., 3:], f[..., 3:])
    force = np.cross(v[..., :3], f[..., 3:])
    return np.concatenate((moment, force), axis=-1)


def _local_force(model, velocity, acceleration, external):
    momentum = _matvec(model._inertia, velocity)
    return _matvec(model._inertia, acceleration) + _force_cross(velocity, momentum) - external


def _sequential(model, transform, joint_v, joint_a, base_v, base_a, external):
    velocity = joint_v.copy()
    acceleration = joint_a.copy()
    for link in model._order:
        parent = model._parents[link]
        parent_v = base_v if parent == -1 else velocity[:, parent]
        parent_a = base_a if parent == -1 else acceleration[:, parent]
        velocity[:, link] += _matvec(transform[:, link], parent_v)
        acceleration[:, link] += (
            _matvec(transform[:, link], parent_a) + _motion_cross(velocity[:, link], joint_v[:, link])
        )

    force = _local_force(model, velocity, acceleration, external)
    for link in reversed(model._order[1:]):
        force[:, model._parents[link]] += _matvec(_transpose(transform[:, link]), force[:, link])
    return force


def _prefix(model, local, jump_transforms):
    for step, jump in zip(model._rounds, jump_transforms):
        local[:, step.links] += _matvec(jump, local[:, step.ancestors])
    return local


def _parallel(model, transform, joint_v, joint_a, base_v, base_a, external):
    root = model._order[0]
    jump_transforms = []
    composed = transform.copy()
    for step in model._rounds:
        jump_transforms.append(composed[:, step.links])
        links = step.extended_links
        composed[:, links] = composed[:, links] @ composed[:, step.intermediate]

    velocity = joint_v.copy()
    velocity[:, root] += _matvec(transform[:, root], base_v)
    _prefix(model, velocity, jump_transforms)
    acceleration = joint_a + _motion_cross(velocity, joint_v)
    acceleration[:, root] += _matvec(transform[:, root], base_a)
    _prefix(model, acceleration, jump_transforms)

    force = _local_force(model, velocity, acceleration, external)
    for step, jump in zip(model._rounds, jump_transforms):
        # All contributions in a round use the same force snapshot. Group by
        # ancestor before summing so siblings can share a destination safely.
        contribution = _matvec(_transpose(jump), force[:, step.links])
        force[:, step.force_targets] += np.add.reduceat(
            contribution[:, step.force_order], step.force_starts, axis=1
        )
    return force


def _broadcast(value, batch_shape, item_shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim < len(item_shape) or array.shape[-len(item_shape):] != item_shape:
        raise ValueError(f'{name} must end with shape {item_shape}')
    if not np.isfinite(array).all():
        raise ValueError(f'{name} must contain only finite values')
    try:
        return np.broadcast_to(array, batch_shape + item_shape)
    except ValueError as error:
        raise ValueError(f'{name} does not broadcast to the state batch shape') from error


def inverse_dynamics(
    model: Model, q: ArrayLike, qd: ArrayLike, qdd: ArrayLike, *,
    gravity: ArrayLike = (0.0, 0.0, -9.81), base_rotation: ArrayLike | None = None,
    base_velocity: ArrayLike | None = None, base_acceleration: ArrayLike | None = None,
    external_wrenches: ArrayLike | None = None, method: str = 'parallel', workers: int = 1,
) -> InverseDynamicsResult:
    """Compute joint forces and the residual wrench at the base origin.

    Args:
        model: Compiled rigid-body tree.
        q: Joint positions with shape (..., model.ndof).
        qd: Joint velocities with the same shape as ``q``.
        qdd: Joint accelerations with the same shape as ``q``.
        gravity: World gravity vector.
        base_rotation: Rotation from base axes to world axes.
        base_velocity: Base velocity in base axes, angular components first.
        base_acceleration: Base spatial acceleration in the same axes and order.
        external_wrenches: Link-local [moment, force] at link origins, with
            shape (..., model.nlinks, 6).
        method: ``parallel`` for tree doubling or ``sequential`` for RNEA.
        workers: Maximum number of CPU threads used over the batch.

    Returns:
        Joint efforts and the wrench required at the base origin.

    Raises:
        ValueError: Input shape, rotation, method, or worker count is invalid.
    """
    if method not in ('parallel', 'sequential'):
        raise ValueError("method must be 'parallel' or 'sequential'")
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ValueError('workers must be a positive integer')

    q = np.asarray(q, dtype=np.float64)
    if q.ndim == 0 or q.shape[-1] != model.ndof or not np.isfinite(q).all():
        raise ValueError('q must be finite with shape (..., model.ndof)')
    qd = np.asarray(qd, dtype=np.float64)
    qdd = np.asarray(qdd, dtype=np.float64)
    for name, state in (('qd', qd), ('qdd', qdd)):
        if state.shape != q.shape or not np.isfinite(state).all():
            raise ValueError(f'{name} must be finite and have the same shape as q')

    batch = q.shape[:-1]
    count = int(np.prod(batch, dtype=np.intp))
    q, qd, qdd = (state.reshape(count, model.ndof) for state in (q, qd, qdd))
    gravity = _broadcast(gravity, batch, (3,), 'gravity')
    if base_rotation is not None:
        rotation = _broadcast(base_rotation, batch, (3, 3), 'base_rotation')
        if (not np.allclose(_transpose(rotation) @ rotation, np.eye(3), rtol=0, atol=1e-9)
                or (np.linalg.det(rotation) <= 0).any()):
            raise ValueError('base_rotation must contain proper rotations')
        gravity = _matvec(_transpose(rotation), gravity)

    base_v = _broadcast(np.zeros(6) if base_velocity is None else base_velocity,
                        batch, (6,), 'base_velocity').reshape(count, 6)
    base_a = _broadcast(np.zeros(6) if base_acceleration is None else base_acceleration,
                        batch, (6,), 'base_acceleration').reshape(count, 6).copy()
    base_a[:, 3:] -= gravity.reshape(count, 3)
    external_shape = (model.nlinks, 6)
    external = _broadcast(np.zeros(external_shape) if external_wrenches is None else external_wrenches,
                          batch, external_shape, 'external_wrenches').reshape(count, *external_shape)

    solve = _parallel if method == 'parallel' else _sequential
    root = model._order[0]
    joint_axes = model._motion[model._joints]

    def evaluate(chunk):
        transform = _transforms(model, q[chunk])
        joint_v = np.zeros((len(q[chunk]), *external_shape))
        joint_a = np.zeros_like(joint_v)
        joint_v[:, model._joints] = joint_axes * qd[chunk, :, None]
        joint_a[:, model._joints] = joint_axes * qdd[chunk, :, None]
        force = solve(model, transform, joint_v, joint_a, base_v[chunk], base_a[chunk], external[chunk])
        tau = np.sum(joint_axes * force[:, model._joints], axis=-1) + model._armature * qdd[chunk]
        wrench = _matvec(_transpose(transform[:, root]), force[:, root])
        return tau, wrench

    actual_workers = min(workers, count)
    if actual_workers <= 1:
        tau, wrench = evaluate(slice(None))
    else:
        chunks = [slice(i * count // actual_workers, (i + 1) * count // actual_workers)
                  for i in range(actual_workers)]
        with ThreadPoolExecutor(max_workers=actual_workers) as executor:
            torques, wrenches = zip(*executor.map(evaluate, chunks))
        tau, wrench = np.concatenate(torques), np.concatenate(wrenches)
    return InverseDynamicsResult(tau.reshape(*batch, model.ndof), wrench.reshape(*batch, 6))
