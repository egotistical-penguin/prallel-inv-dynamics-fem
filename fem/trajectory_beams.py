"""Bernoulli–Euler assembly for the incremental Isobe trajectory solver."""

import numpy as np

from ..model import _array, _skew
from .beam import _beam_frame, beam_matrices
from .isobe import IsobeAssembly


def _rotation_vectors(angles):
    magnitude = np.linalg.norm(angles, axis=-1)[..., None, None]
    cross = _skew(angles)
    return (np.eye(3) + np.sinc(magnitude / np.pi) * cross
            + 0.5 * np.sinc(magnitude / (2 * np.pi))**2 * (cross @ cross))


def _spatial_rotation_increments(rotations):
    """Accumulate small world-axis angular increments between sampled poses."""
    relative = rotations[1:] @ rotations[:-1].swapaxes(-1, -2)
    axial = (relative[..., [2, 0, 1], [1, 2, 0]] -
             relative[..., [1, 2, 0], [2, 0, 1]]) / 2
    sine = np.linalg.norm(axial, axis=-1)
    cosine = (np.trace(relative, axis1=-2, axis2=-1) - 1) / 2
    angles = np.arctan2(sine, cosine)
    if (angles > np.pi / 2).any():
        raise ValueError('sample the trajectory more finely for spatial rotation increments')
    increments = axial / np.sinc(angles[..., None] / np.pi)
    return np.concatenate((np.zeros_like(rotations[:1, ..., 0]), np.cumsum(increments, axis=0)))


class BeamTrajectoryAssembly:
    """Moving element frames with a small elastic strain law.

    Use coincident nodes for the two sides of a prescribed joint. Couple
    their elastic descriptors through the solver's elastic_basis. The
    unstrained beam lengths and section matrices come from the reference mesh.

    Args:
        reference_positions: World positions of nodes in the reference mesh.
        elements: Beam elements referencing those nodes.
        rayleigh: Mass and stiffness damping coefficients, optionally per element.
        nodal_mass: Optional point masses at the mesh nodes.
        nodal_rotary_inertia: Optional nodal inertias in the reference axes.
        nodal_rotations: Optional rotations from the reference axes to the
            current world frame for each sample and node.
    """

    def __init__(self, reference_positions, elements, *, rayleigh=(0., 0.),
                 nodal_mass=None, nodal_rotary_inertia=None, nodal_rotations=None):
        positions = np.asarray(reference_positions, dtype=float)
        if (positions.ndim != 2 or positions.shape[1] != 3 or not len(positions)
                or not np.isfinite(positions).all()):
            raise ValueError('reference_positions must be finite with shape (nodes, 3)')
        self._reference_positions = positions.copy()
        size = len(positions)
        self._rotations = None
        if nodal_rotations is not None:
            rotations = np.asarray(nodal_rotations, dtype=float)
            if (rotations.ndim != 4 or rotations.shape[1:] != (size, 3, 3) or not len(rotations)
                    or not np.isfinite(rotations).all()
                    or not np.allclose(rotations.swapaxes(-1, -2) @ rotations, np.eye(3), rtol=0, atol=1e-9)
                    or (np.linalg.det(rotations) <= 0).any()):
                raise ValueError('nodal_rotations must have shape (time, nodes, 3, 3) and be proper rotations')
            self._rotations = rotations.copy()
        elements = tuple(elements)
        damping = np.broadcast_to(np.asarray(rayleigh, dtype=float), (len(elements), 2))
        if not np.isfinite(damping).all() or (damping < 0).any():
            raise ValueError('rayleigh must supply nonnegative (mass, stiffness) coefficients')
        self._mass = (np.zeros(size) if nodal_mass is None else
                      _array(nodal_mass, (size,), 'nodal_mass').copy())
        if (self._mass < 0).any():
            raise ValueError('nodal_mass must be nonnegative')
        self._rotary = (np.zeros((size, 3, 3)) if nodal_rotary_inertia is None else
                        _array(nodal_rotary_inertia, (size, 3, 3), 'nodal_rotary_inertia').copy())
        if (not np.allclose(self._rotary, self._rotary.swapaxes(-1, -2), rtol=0, atol=1e-12)
                or (np.linalg.eigvalsh(self._rotary) < -1e-12).any()):
            raise ValueError('nodal_rotary_inertia must be symmetric positive semidefinite')

        self._elements = []
        for element, (a, b) in zip(elements, damping):
            start, end = element.start, element.end
            if not all(isinstance(i, (int, np.integer)) and 0 <= i < size for i in (start, end)):
                raise ValueError('beam node indices must be valid integers')
            transverse = (None if element.transverse_axis is None else
                          _array(element.transverse_axis, (3,), 'transverse axis'))
            frame, length = _beam_frame(positions[end] - positions[start], transverse)
            mass, stiffness = beam_matrices(length, element.section)
            indices = np.r_[6 * start + np.arange(6), 6 * end + np.arange(6)]
            self._elements.append((start, end, frame[:, 1], np.ix_(indices, indices),
                                   mass, stiffness, a * mass + b * stiffness))

    def __call__(self, state) -> IsobeAssembly:
        nodes = len(self._reference_positions)
        motion = _array(state.motion, (nodes, 6), 'step motion')
        deformation = _array(state.previous_elastic, (nodes, 6), 'previous elastic displacement')
        # Hold the nominal moving frame while solving for a small elastic
        # increment. Using the deformed chord with this linear strain law
        # would incorrectly convert part of transverse bending into extension.
        positions = self._reference_positions + motion[:, :3]
        if self._rotations is None:
            rotations = _rotation_vectors(motion[:, 3:])
        else:
            if not 0 <= state.index < len(self._rotations):
                raise ValueError('nodal_rotations must cover every time sample')
            rotations = self._rotations[state.index]
        mass = np.diag(np.repeat(self._mass, 6) * np.tile([1., 1., 1., 0., 0., 0.], nodes))
        nodal_rotary = rotations @ self._rotary @ rotations.swapaxes(-1, -2)
        for i, rotary in enumerate(nodal_rotary):
            block = slice(6*i + 3, 6*i + 6)
            mass[block, block] = rotary
        stiffness = np.zeros_like(mass)
        damping = np.zeros_like(mass)
        internal = np.zeros(6 * nodes)
        flat = deformation.ravel()
        for start, end, reference_y, indices, local_m, local_k, local_c in self._elements:
            transverse = (rotations[start] + rotations[end]) @ reference_y / 2
            frame, _ = _beam_frame(positions[end] - positions[start], transverse)
            mapping = np.kron(np.eye(4), frame)
            tangent = mapping @ local_k @ mapping.T
            mass[indices] += mapping @ local_m @ mapping.T
            stiffness[indices] += tangent
            damping[indices] += mapping @ local_c @ mapping.T
            dofs = indices[0].ravel()
            # Eq. (16) for sigma = D B u_d in the frame held for this step.
            internal[dofs] += tangent @ flat[dofs]
        return IsobeAssembly(mass, stiffness, damping, internal)
