"""Build an Isobe beam mesh from a Choreonoid Body tree and section data."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from ..choreonoid import from_choreonoid_body
from ..model import _array, _skew
from ..solver import _broadcast, _matvec, _transpose
from .beam import BeamSection
from .flexible import BeamElement
from .inverse import _world_kinematics
from .isobe import IsobeResult, IsobeStep, solve_isobe_trajectory
from .trajectory_beams import BeamTrajectoryAssembly, _rotation_vectors, _spatial_rotation_increments


_GEOMETRY_TOLERANCE = 1.e-9


@dataclass(frozen=True)
class BodyBeam:
    """A beam starting at a Body link origin.

    Attributes:
        section: Cross-section and material properties in SI units.
        end_link: Direct child whose zero-displacement offset locates the tip.
        tip: Explicit endpoint in the beam link's local axes, in meters.
        transverse_axis: Optional local direction for the section y axis.
    """

    section: BeamSection
    end_link: str | None = None
    tip: ArrayLike | None = None
    transverse_axis: ArrayLike | None = None


@dataclass(frozen=True)
class BodyFEMResult:
    """Responses for the same prescribed Body trajectory.

    Attributes:
        rigid: Solution with all elastic coordinates constrained.
        flexible: Solution with the assembled elastic coordinates.
        nominal_node_positions: World node positions with shape (time, nodes, 3).
    """

    rigid: IsobeResult
    flexible: IsobeResult
    nominal_node_positions: np.ndarray


class ChoreonoidFEM:
    """Prescribed motion of a rooted Body tree with optional flexible beams.

    Beam sections supply distributed inertia in place of the corresponding
    link's Body inertia. Remaining links supply their Body mass and inertia
    at their centers of mass. Joint origins and attachment geometry come
    from the loaded Body. The base pose is fixed.

    Args:
        body: Loaded ``cnoid.Body.Body`` model.
        beams: Mapping from each flexible link name to its beam specification.

    Raises:
        ValueError: The Body topology or a beam endpoint is unsupported.
    """

    @classmethod
    def load(cls, path, beams):
        """Load a Body and compile its beam mesh.

        Args:
            path: Choreonoid Body file path.
            beams: Mapping from flexible link names to beam specifications.

        Returns:
            Compiled ChoreonoidFEM model.

        Raises:
            ImportError: The Choreonoid Python bindings are unavailable.
            ValueError: The Body file or a beam specification is invalid.
        """
        from cnoid import Body

        body = Body.BodyLoader().load(str(path))
        if body is None:
            raise ValueError(f'could not load Choreonoid Body {path}')
        return cls(body, beams)

    def __init__(self, body, beams):
        self.model = model = from_choreonoid_body(body)
        names = model.link_names
        unknown = set(beams) - set(names)
        if unknown:
            raise ValueError(f'unknown beam links: {sorted(unknown)}')
        zeros = np.zeros((1, model.ndof))
        rotation, position, *_ = self._link_kinematics(zeros, zeros, zeros)
        reference_rot = rotation[0]
        self._beam_lengths = {}
        self._segments = []
        children = [[] for _ in names]
        for index, parent in enumerate(model._parents):
            if parent >= 0:
                children[parent].append(index)

        # The first nodes are the Body link origins, used for joint axes and loads.
        owners = list(range(model.nlinks))
        offsets = [np.zeros(3) for _ in names]
        stations = [-1] * model.nlinks
        mass = [0.] * model.nlinks
        inertia = [np.zeros((3, 3)) for _ in names]
        anchors = []
        volume_mass = 0.

        def append_node(owner, offset, station, node_mass=0., node_inertia=None):
            node = len(owners)
            owners.append(owner)
            offsets.append(offset)
            stations.append(station)
            mass.append(node_mass)
            inertia.append(np.zeros((3, 3)) if node_inertia is None else node_inertia)
            return node

        for i in model._order:
            name = names[i]
            if name not in beams:
                for child in children[i]:
                    stations[child] = stations[i]
                spatial = model._inertia[i]
                node_mass = spatial[3, 3]
                first_moment = spatial[[2, 0, 1], [4, 5, 3]]
                com = first_moment / node_mass if node_mass else np.zeros(3)
                offset = _skew(com)
                local_inertia = spatial[:3, :3] - node_mass * (offset @ offset.T)
                if node_mass or np.any(local_inertia):
                    frame = reference_rot[i]
                    append_node(i, com, stations[i], node_mass, frame @ local_inertia @ frame.T)
                continue

            beam = beams[name]
            tip = _beam_tip(beam, name, children[i], names, model._translation)
            length = float(np.linalg.norm(tip))
            if length <= _GEOMETRY_TOLERANCE:
                raise ValueError(f'{name}: beam must have positive length')
            self._beam_lengths[name] = length
            volume_mass += beam.section.density * beam.section.area * length
            direction = tip / length
            offsets_along = {child: float(np.clip(model._translation[child] @ direction, 0., length))
                             for child in children[i]}
            cuts = [0.]
            for distance in sorted((*offsets_along.values(), length)):
                if distance - cuts[-1] > _GEOMETRY_TOLERANCE:
                    cuts.append(distance)
            cuts[-1] = length
            nodes = [i]
            groups = [stations[i]]
            for distance in cuts[1:]:
                group = len(anchors)
                node = append_node(i, direction * distance, group)
                nodes.append(node)
                groups.append(group)
                anchors.append(node)
            for child, distance in offsets_along.items():
                stations[child] = groups[int(np.argmin(np.abs(np.asarray(cuts) - distance)))]
            transverse = beam.transverse_axis
            if transverse is not None:
                transverse = reference_rot[i] @ _array(transverse, (3,), f'{name}.transverse_axis')
            self._segments.extend(BeamElement(start, end, beam.section, transverse)
                                  for start, end in zip(nodes, nodes[1:]))

        self._owners = np.asarray(owners, dtype=np.intp)
        self._offsets = np.asarray(offsets)
        self._station = np.asarray(stations, dtype=np.intp)
        self._anchors = np.asarray(anchors, dtype=np.intp)
        self._node_mass = np.asarray(mass)
        self._node_inertia = np.asarray(inertia)
        self._mass = float(np.sum(self._node_mass) + volume_mass)
        self._reference_frames = reference_rot[self._owners]
        self._reference_positions = position[0, self._owners] + _matvec(self._reference_frames, self._offsets)
        path = np.eye(model.nlinks, dtype=bool)
        for link in model._order[1:]:
            path[link] |= path[model._parents[link]]
        self._influences = path[self._owners][:, model._joints]

    @property
    def joint_names(self):
        """Joint names in the order used for state and effort arrays."""
        return self.model.joint_names

    @property
    def beam_lengths(self):
        """Copy of the selected beam lengths by Body link name, in meters."""
        return self._beam_lengths.copy()

    @property
    def mass(self):
        """Modeled beam and attached rigid mass, including fixed links."""
        return self._mass

    @property
    def beam_segments(self):
        """Pairs of node indices into BodyFEMResult.nominal_node_positions."""
        return tuple((element.start, element.end) for element in self._segments)

    def _link_kinematics(self, q, qd, qdd):
        zeros = np.zeros((len(q), 6))
        eye = np.broadcast_to(np.eye(3), (len(q), 3, 3))
        return _world_kinematics(self.model, q, qd, qdd, zeros[:, :3], eye, zeros, zeros)

    def _basis(self, positions):
        # Each elastic station supplies a twist. A rigid mount at an offset
        # inherits its station rotation and the associated translation.
        basis = np.zeros((6 * len(self._owners), 6 * len(self._anchors)))
        for node, group in enumerate(self._station):
            if group >= 0:
                anchor = self._anchors[group]
                arm = positions[node] - positions[anchor]
                block = basis[6*node:6*(node+1), 6*group:6*(group+1)]
                block[:] = np.eye(6)
                block[:3, 3:] = -_skew(arm)
        return basis

    def compare(self, time, q, qd, qdd, *, gravity=(0., 0., -9.81), rayleigh=(0., 0.),
                external_wrenches=None, static_initial=False) -> BodyFEMResult:
        """Compare identical prescribed trajectories with and without elasticity.

        Args:
            time: Strictly increasing sample times in seconds.
            q: Joint positions with shape (time, joints), in ``joint_names`` order.
            qd: Joint velocities with the same shape and order as ``q``.
            qdd: Joint accelerations with the same shape and order as ``q``.
            gravity: World gravity vector in meters per second squared.
            rayleigh: Mass and stiffness damping coefficients.
            external_wrenches: Optional known link-local [moment, force] at
                Body link origins, in Body link order.
            static_initial: Start from elastic equilibrium under the initial loads.

        Returns:
            Rigid and flexible trajectories and their nominal node positions.

        Raises:
            ValueError: Time, joint states, or external wrenches are invalid.
        """
        time = np.asarray(time, dtype=float)
        if (time.ndim != 1 or not len(time) or not np.isfinite(time).all()
                or (np.diff(time) <= 0).any()):
            raise ValueError('time must be nonempty, finite and strictly increasing')
        model = self.model
        shape = (len(time), model.ndof)
        q, qd, qdd = (_array(value, shape, name) for value, name in zip((q, qd, qdd), ('q', 'qd', 'qdd')))
        rotation, position, omega, alpha, acceleration = self._link_kinematics(q, qd, qdd)
        nodes = self._owners
        frames = rotation[:, nodes]
        arm = _matvec(frames, self._offsets)
        positions = position[:, nodes] + arm
        relative_frames = frames @ _transpose(self._reference_frames)
        angular_coords = _spatial_rotation_increments(relative_frames)
        motion = np.concatenate((positions - self._reference_positions, angular_coords), axis=-1)
        joint_rotation = rotation[:, model._joints]
        angular = _matvec(joint_rotation, model._motion[model._joints, :3])
        linear = _matvec(joint_rotation, model._motion[model._joints, 3:])

        def jacobian(total):
            deformed = self._reference_positions + total[..., :3]
            correction = _rotation_vectors(total[:, model._joints, 3:] - angular_coords[:, model._joints])
            w = _matvec(correction, angular)[:, None]
            v = _matvec(correction, linear)[:, None]
            lever = deformed[:, :, None] - deformed[:, None, model._joints]
            v_nodes = v + np.cross(w, lever)
            w_nodes = np.broadcast_to(w, v_nodes.shape)
            return _transpose(np.concatenate((v_nodes, w_nodes), axis=-1) * self._influences[..., None])

        motion_v = np.einsum('tnki,ti->tnk', jacobian(motion), qd)
        w, dw = omega[:, nodes], alpha[:, nodes]
        linear_a = acceleration[:, nodes] + np.cross(dw, arm) + np.cross(w, np.cross(w, arm))
        motion_a = np.concatenate((linear_a, dw), axis=-1)
        assemble = BeamTrajectoryAssembly(self._reference_positions, self._segments, rayleigh=rayleigh,
                                          nodal_mass=self._node_mass, nodal_rotary_inertia=self._node_inertia,
                                          nodal_rotations=relative_frames)
        loads = np.zeros_like(motion)
        if external_wrenches is not None:
            local = _broadcast(external_wrenches, (len(time),), (model.nlinks, 6), 'external_wrenches')
            loads[:, :model.nlinks, :3] = _matvec(rotation, local[..., 3:])
            loads[:, :model.nlinks, 3:] = _matvec(rotation, local[..., :3])

        initial_basis = self._basis(positions[0])
        active = np.flatnonzero(self._station >= 0)
        anchors = self._anchors[self._station[active]]
        has_offsets = np.any(np.abs(positions[:, active] - positions[:, anchors]) > _GEOMETRY_TOLERANCE)
        basis = (lambda i: self._basis(positions[i])) if has_offsets else initial_basis
        initial = None
        if static_initial and initial_basis.shape[1]:
            first = assemble(IsobeStep(0, float(time[0]), motion[0], motion[0], np.zeros_like(motion[0])))
            gravity_dof = np.tile(np.r_[_array(gravity, (3,), 'gravity'), np.zeros(3)], len(nodes))
            load = loads[0].ravel() - first.mass @ (motion_a[0].ravel() - gravity_dof)
            initial = initial_basis @ np.linalg.solve(initial_basis.T @ first.stiffness @ initial_basis,
                                                       initial_basis.T @ load)
            initial = initial.reshape(motion[0].shape)
        options = dict(gravity=gravity, external_loads=loads, motion_velocity=motion_v, motion_acceleration=motion_a)
        rigid = solve_isobe_trajectory(time, motion, assemble, jacobian, fixed_dofs=range(6*len(nodes)), **options)
        flexible = solve_isobe_trajectory(time, motion, assemble, jacobian, elastic_basis=basis,
                                         initial_elastic_displacement=initial, **options)
        armature = model._armature * qdd
        return BodyFEMResult(replace(rigid, tau=rigid.tau + armature),
                             replace(flexible, tau=flexible.tau + armature), positions)


def _beam_tip(beam, name, children, names, translations):
    if beam.tip is not None:
        if beam.end_link is not None:
            raise ValueError(f'{name}: choose either tip or end_link')
        return _array(beam.tip, (3,), f'{name}.tip')
    if beam.end_link is not None:
        matches = [i for i in children if names[i] == beam.end_link]
        if not matches:
            raise ValueError(f'{name}: end_link must be a direct child link')
        return translations[matches[0]]
    distinct = []
    for index in children:
        point = translations[index]
        if (np.linalg.norm(point) > _GEOMETRY_TOLERANCE
                and not any(np.linalg.norm(point - value) <= _GEOMETRY_TOLERANCE for value in distinct)):
            distinct.append(point)
    if len(distinct) != 1:
        raise ValueError(f'{name}: beam tip is ambiguous; specify end_link or tip')
    return distinct[0]
