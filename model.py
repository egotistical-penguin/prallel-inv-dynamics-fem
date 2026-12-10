"""Rigid-link geometry and compiled tree topology."""

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Link:
    """Rigid link and its parent joint.

    Attributes:
        name: Unique link name.
        parent: Parent link index, or -1 for the root.
        mass: Link mass in kilograms.
        com: Center of mass in link axes, measured from the link origin.
        inertia: Inertia tensor about the center of mass, in link axes.
        joint: Joint type, either fixed, revolute, or prismatic.
        axis: Joint axis in link coordinates.
        translation: Zero-position link origin in parent coordinates.
        rotation: Zero-position rotation from link axes to parent axes.
        armature: Joint-side equivalent rotor inertia.
    """

    name: str
    parent: int
    mass: float
    com: ArrayLike
    inertia: ArrayLike
    joint: str = 'fixed'
    axis: ArrayLike = (0.0, 0.0, 1.0)
    translation: ArrayLike = (0.0, 0.0, 0.0)
    rotation: ArrayLike | None = None
    armature: float = 0.0


@dataclass(frozen=True)
class _Round:
    links: np.ndarray
    ancestors: np.ndarray
    extended_links: np.ndarray
    intermediate: np.ndarray
    force_order: np.ndarray
    force_targets: np.ndarray
    force_starts: np.ndarray


def _array(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'{name} must be finite with shape {shape}')
    return array


def _skew(vector):
    vector = np.asarray(vector)
    x, y, z = np.moveaxis(vector, -1, 0)
    zero = np.zeros_like(x)
    return np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(
        *vector.shape[:-1], 3, 3
    )


def _tree_order(parents):
    roots = np.flatnonzero(parents == -1)
    if roots.size != 1 or (parents < -1).any() or (parents >= len(parents)).any():
        raise ValueError('model must have exactly one root and valid parent indices')
    children = [[] for _ in parents]
    for link, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(link)
    order = [int(roots[0])]
    for link in order:
        order.extend(children[link])
    if len(order) != len(parents):
        raise ValueError('model must be a connected, acyclic tree')
    return tuple(order)


def _doubling_rounds(parents):
    ancestor = parents.copy()
    while (links := np.flatnonzero(ancestor >= 0)).size:
        targets = ancestor[links]
        extended = ancestor[targets] >= 0
        order = np.argsort(targets, kind='stable')
        unique, starts = np.unique(targets[order], return_index=True)
        yield _Round(links, targets, links[extended], targets[extended], order, unique, starts)
        ancestor[links] = ancestor[targets]


class Model:
    """Compiled rooted tree with input-order links and joints.

    Args:
        links: Link definitions forming a single connected tree.

    Raises:
        ValueError: The topology, joint, or inertial properties are invalid.
    """

    def __init__(self, links: Iterable[Link]):
        links = tuple(links)
        self._names = tuple(link.name for link in links)
        if (not all(isinstance(name, str) and name for name in self._names)
                or len(set(self._names)) != len(links)):
            raise ValueError('link names must be nonempty and unique')
        if not all(isinstance(link.parent, (int, np.integer)) for link in links):
            raise ValueError('parent indices must be integers')

        n = len(links)
        self._parents = np.array([link.parent for link in links], dtype=np.intp)
        self._order = _tree_order(self._parents)
        self._rounds = tuple(_doubling_rounds(self._parents))
        self._motion = np.zeros((n, 6))
        self._rotation = np.empty((n, 3, 3))
        self._translation = np.empty((n, 3))
        self._inertia = np.empty((n, 6, 6))
        joints = []
        armatures = []
        rotating = []
        sliding = []

        for i, link in enumerate(links):
            name = link.name
            mass = float(link.mass)
            if not np.isfinite(mass) or mass < 0:
                raise ValueError(f'{name}: mass must be finite and nonnegative')
            com = _array(link.com, (3,), f'{name}.com')
            inertia = _array(link.inertia, (3, 3), f'{name}.inertia')
            if not np.allclose(inertia, inertia.T, rtol=0, atol=1e-12):
                raise ValueError(f'{name}: inertia must be symmetric')
            inertia = (inertia + inertia.T) / 2
            if np.linalg.eigvalsh(inertia).min() < -1e-12:
                raise ValueError(f'{name}: inertia must be positive semidefinite')
            offset = _skew(com)
            self._inertia[i, :3, :3] = inertia + mass * (offset @ offset.T)
            self._inertia[i, :3, 3:] = mass * offset
            self._inertia[i, 3:, :3] = mass * offset.T
            self._inertia[i, 3:, 3:] = mass * np.eye(3)

            rotation = np.eye(3) if link.rotation is None else _array(
                link.rotation, (3, 3), f'{name}.rotation'
            )
            if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-9)
                    or np.linalg.det(rotation) <= 0):
                raise ValueError(f'{name}: rotation must be a proper rotation')
            self._rotation[i] = rotation
            self._translation[i] = _array(link.translation, (3,), f'{name}.translation')

            armature = float(link.armature)
            if not np.isfinite(armature) or armature < 0:
                raise ValueError(f'{name}: armature must be finite and nonnegative')
            if link.joint == 'fixed':
                if armature:
                    raise ValueError(f'{name}: a fixed joint cannot have armature')
                continue
            if link.joint not in ('revolute', 'prismatic'):
                raise ValueError(f'{name}: unsupported joint type {link.joint!r}')
            axis = _array(link.axis, (3,), f'{name}.axis')
            norm = np.linalg.norm(axis)
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError(f'{name}: axis must have nonzero, finite length')
            if link.joint == 'revolute':
                self._motion[i, :3] = axis / norm
                rotating.append(len(joints))
            else:
                self._motion[i, 3:] = axis / norm
                sliding.append(len(joints))
            joints.append(i)
            armatures.append(armature)

        self._joints = np.array(joints, dtype=np.intp)
        self._armature = np.asarray(armatures, dtype=np.float64)
        self._revolute = np.array(rotating, dtype=np.intp)
        self._prismatic = np.array(sliding, dtype=np.intp)

    @property
    def link_names(self) -> tuple[str, ...]:
        """Names in the model's link order."""
        return self._names

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Names of links with a joint coordinate, in joint order."""
        return tuple(self._names[index] for index in self._joints)

    @property
    def nlinks(self) -> int:
        """Number of links, including the root and fixed links."""
        return len(self._names)

    @property
    def ndof(self) -> int:
        """Number of revolute and prismatic joint coordinates."""
        return self._joints.size
