"""Choreonoid Body と断面物性から、磯部の方法で使うはりメッシュを作る。"""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from ..rigid_dynamics import from_choreonoid_body
from ..rigid_dynamics.rigid_link_model import _array, _skew
from ..rigid_dynamics.rigid_inverse_dynamics import _broadcast, _matvec, _transpose
from .beam_element import BeamSection
from .flexible_beam_solver import BeamElement
from .nodal_inverse_dynamics import _world_kinematics
from .isobe_trajectory_solver import IsobeResult, IsobeStep, solve_isobe_trajectory
from .ltp_projection import project_ltp_effort
from .moving_beam_assembly import BeamTrajectoryAssembly, _rotation_vectors, _spatial_rotation_increments


_GEOMETRY_TOLERANCE = 1.e-9


@dataclass(frozen=True)
class BodyBeam:
    """Body のリンク原点から始まるはりの設定。

    Attributes:
        section: SI 単位系の断面・材料物性。
        end_link: 関節変位ゼロでの取付位置を先端とする直属の子リンク。
        tip: リンク座標系による先端位置の直接指定 [m]。
        transverse_axis: 任意指定の断面 y 軸の局所方向。
    """

    section: BeamSection
    end_link: str | None = None
    tip: ArrayLike | None = None
    transverse_axis: ArrayLike | None = None


@dataclass(frozen=True)
class BodyFEMResult:
    """同じ目標軌道に対する Body の剛体応答と柔軟応答。

    Attributes:
        rigid: 弾性自由度をすべて拘束した解。
        flexible: 組み立てた弾性自由度を用いた解。
        nominal_node_positions: 世界座標系の目標節点位置 (time, nodes, 3)。
            各時刻の先頭には、Body のリンク順でリンク原点が並ぶ。
    """

    rigid: IsobeResult
    flexible: IsobeResult
    nominal_node_positions: np.ndarray


class ChoreonoidFEM:
    """根付き Body ツリーの目標運動を、任意の柔軟はりを含めて計算する。

    はりとしたリンクの慣性は断面物性から求める。それ以外のリンクには
    Body に記録された質量と重心まわりの慣性を用いる。関節原点と取付位置は
    読み込んだ Body から取得する。基底姿勢は固定する。

    Args:
        body: 読み込み済みの ``cnoid.Body.Body`` モデル。
        beams: 柔軟リンク名とそのはり設定の対応表。

    Raises:
        ValueError: Body の接続形態または、はりの先端設定が不正。
    """

    @classmethod
    def load(cls, path, beams):
        """Body ファイルを読み込み、対応するはりメッシュを作る。

        Args:
            path: Choreonoid Body ファイルのパス。
            beams: 柔軟リンク名とそのはり設定の対応表。

        Returns:
            はりメッシュを組み立て済みの ChoreonoidFEM モデル。

        Raises:
            ImportError: Choreonoid の Python バインディングを読み込めない。
            ValueError: Body ファイルまたははりの設定が不正。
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
        """関節状態と関節駆動力の配列で使う順序の関節名。"""
        return self.model.joint_names

    @property
    def beam_lengths(self):
        """Body リンク名ごとのはり長さ [m] のコピー。"""
        return self._beam_lengths.copy()

    @property
    def mass(self):
        """固定リンクを含む、はりと剛体付加物の総質量 [kg]。"""
        return self._mass

    @property
    def beam_segments(self):
        """BodyFEMResult.nominal_node_positions を参照する両端の節点番号。"""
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
        """同じ目標軌道を剛体条件と柔軟条件で比較する。

        Args:
            time: 厳密に増加する時刻列 [s]。
            q: 関節変位 (time, joints)。関節の並びは ``joint_names`` に従う。
            qd: 関節速度。形状と並び順は ``q`` と同じ。
            qdd: 関節加速度。形状と並び順は ``q`` と同じ。
            gravity: 世界座標系における重力加速度 [m/s²]。
            rayleigh: 質量比例、剛性比例の減衰係数。
            external_wrenches: 既知の [モーメント, 力] の任意指定。
                Body のリンク順で、各リンク原点・リンク座標系で与える。
            static_initial: 最初の時刻の荷重に対する弾性平衡から計算を始める。

        Returns:
            剛体条件と柔軟条件の結果、および目標節点位置。

        Raises:
            ValueError: 時刻列、関節状態、または外力レンチが不正。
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

        lever = positions[:, :, None] - positions[:, None, model._joints]
        v_nodes = linear[:, None] + np.cross(angular[:, None], lever)
        w_nodes = np.broadcast_to(angular[:, None], v_nodes.shape)
        velocity_map = np.concatenate((v_nodes, w_nodes), axis=-1) * self._influences[..., None]
        motion_v = np.einsum('tnik,ti->tnk', velocity_map, qd)

        def project_effort(total, required):
            deformed = self._reference_positions + total[..., :3]
            elastic_rotation = total[:, :model.nlinks, 3:] - angular_coords[:, :model.nlinks]
            deformed_rotation = _rotation_vectors(elastic_rotation) @ rotation
            return project_ltp_effort(model, nodes, deformed, deformed_rotation, required)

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
        options = dict(gravity=gravity, external_loads=loads, motion_velocity=motion_v,
                       motion_acceleration=motion_a, joint_projection=project_effort)
        rigid = solve_isobe_trajectory(time, motion, assemble, fixed_dofs=range(6*len(nodes)), **options)
        flexible = solve_isobe_trajectory(time, motion, assemble, elastic_basis=basis,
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
