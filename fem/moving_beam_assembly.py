"""磯部の増分法で使う Euler–Bernoulli はりの行列組み立て。"""

import numpy as np

from ..rigid_dynamics.rigid_link_model import _array, _skew
from .beam_element import _beam_frame, beam_matrices
from .geometric_stiffness import BeamGeometricStiffness
from .isobe_trajectory_solver import IsobeAssembly


def _rotation_vectors(angles):
    magnitude = np.linalg.norm(angles, axis=-1)[..., None, None]
    cross = _skew(angles)
    return (np.eye(3) + np.sinc(magnitude / np.pi) * cross
            + 0.5 * np.sinc(magnitude / (2 * np.pi))**2 * (cross @ cross))


def _spatial_rotation_increments(rotations):
    """時刻間の微小回転増分を世界座標系で累積する。"""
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
    """運動する要素座標系と微小弾性ひずみを用いた行列組み立て。

    回転関節の両側には、同じ位置に別々の節点を置く。弾性自由度は
    ソルバーの ``elastic_basis`` で結合できる。無変形時のはり長さと
    断面行列は参照メッシュから求める。前ステップの断面力による幾何剛性を
    材料剛性に加え、現在の目標姿勢で接線剛性を組み立てる。

    Args:
        reference_positions: 参照メッシュの世界座標系における節点位置。
        elements: 参照節点を結ぶはり要素。
        rayleigh: 質量比例、剛性比例の減衰係数。要素ごとの指定も可。
        nodal_mass: 任意指定の節点集中質量。
        nodal_rotary_inertia: 任意指定の参照座標系の節点慣性。
        nodal_rotations: 各時刻・節点の参照座標系から世界座標系への回転。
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
            initial_stress = BeamGeometricStiffness(length, element.section)
            self._elements.append((start, end, frame[:, 1], indices, mass, stiffness, a, b, initial_stress))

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
        for start, end, reference_y, dofs, local_m, local_k, alpha, beta, initial_stress in self._elements:
            transverse = (rotations[start] + rotations[end]) @ reference_y / 2
            frame, _ = _beam_frame(positions[end] - positions[start], transverse)
            mapping = np.kron(np.eye(4), frame)
            elastic = mapping.T @ flat[dofs]
            local_tangent = local_k + initial_stress(elastic)
            indices = np.ix_(dofs, dofs)
            world_mass = mapping @ local_m @ mapping.T
            world_tangent = mapping @ local_tangent @ mapping.T
            mass[indices] += world_mass
            stiffness[indices] += world_tangent
            damping[indices] += alpha * world_mass + beta * world_tangent
            # 式(16)の内力は材料の断面力から求め、幾何剛性は変形増分の接線に使う。
            internal[dofs] += mapping @ (local_k @ elastic)
        return IsobeAssembly(mass, stiffness, damping, internal)
