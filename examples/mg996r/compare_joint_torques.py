"""Choreonoid の Body を入力とする MG996R 5関節アームの比較デモ。"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from parallel_inverse_dynamics import inverse_dynamics
from parallel_inverse_dynamics.fem import BeamSection, BodyBeam, BodyFEMResult, ChoreonoidFEM


DATA_DIR = Path(__file__).resolve().parent
GRAVITY = (0., 0., -9.81)


@dataclass(frozen=True)
class TabletopRun:
    """直接読み込んだモデルの計算結果と描画データ。

    Attributes:
        model: 部材情報を取り込んだ Body ベースの FEM モデル。
        result: 剛体・柔軟条件の計算結果。
        body_file: 使用した入力 Body ファイル。
        time: 時刻列 [s]。
        q: 目標関節角 [rad]。
        tip: 手先リンク原点の節点番号。
        target: 世界座標系で表した手先の目標位置 [m]。
        rigid_body_rnea: Body に記録した慣性値を使った独立照合用トルク。
    """

    model: ChoreonoidFEM
    result: BodyFEMResult
    body_file: Path
    time: np.ndarray
    q: np.ndarray
    tip: int
    target: np.ndarray
    rigid_body_rnea: np.ndarray


def read_sections(path):
    """材質・角パイプ断面・減衰を JSON から読み込む。

    Args:
        path: 材質と断面を設定する JSON ファイル。

    Returns:
        リンク別の BodyBeam と Rayleigh 減衰係数の組。

    Raises:
        ValueError: 肉厚、部材寸法、ポアソン比などの設定が不正。
    """
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'materials' in config:
        materials_config = config['materials']
        default_material = None
    else:
        materials_config = {'default': config['material']}
        default_material = 'default'
    materials = {}
    for name, material in materials_config.items():
        density, young, poisson = (float(material[key]) for key in ('density_kg_m3', 'young_pa', 'poisson'))
        if not np.isfinite([density, young, poisson]).all() or density <= 0. or young <= 0. or not -1. < poisson < 0.5:
            raise ValueError(f'{name}: 密度・ヤング率は正、ポアソン比は -1 < ν < 0.5 としてください。')
        materials[name] = density, young, young / (2 * (1 + poisson))
    sections = {}
    for name, geometry in config['sections'].items():
        outer = float(geometry['outer_mm']) / 1000.
        wall = float(geometry['wall_mm']) / 1000.
        if not 0. < 2 * wall < outer or not np.isfinite([outer, wall]).all():
            raise ValueError(f'{name}: 正方形中空断面は 0 < 2×肉厚 < 外寸 としてください。')
        inner = outer - 2 * wall
        second = (outer**4 - inner**4) / 12.
        sections[name] = outer**2 - inner**2, second, wall * (outer - wall)**3
    beams = {}
    for name, item in config['beams'].items():
        material_name = item.get('material', default_material)
        if material_name not in materials or item.get('section') not in sections:
            raise ValueError(f'{name}: 定義済みの材質名と断面名を指定してください。')
        density, young, shear = materials[material_name]
        area, second, torsion = sections[item['section']]
        section = BeamSection(density, area, second, second, torsion, young, shear)
        beams[name] = BodyBeam(section, end_link=item.get('end_link'), tip=item.get('tip'))
    damping = config['rayleigh']
    return beams, (float(damping['mass_per_s']), float(damping['stiffness_s']))


def _angles(settings, key, joint_names):
    angles = settings[key]
    if set(angles) != set(joint_names):
        raise ValueError(f'{key}: Body の関節名と設定の関節名を一致させてください。')
    values = np.asarray([angles[name] for name in joint_names], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f'{key}: 関節角は有限値にしてください。')
    return values


def _set_pose(body, joints, angles):
    for joint, angle in zip(joints, angles):
        joint.q = angle
    body.calcForwardKinematics()


def _position_jacobian(drivers, point):
    return np.column_stack([np.cross(joint.R @ joint.jointAxis, point - joint.p) for joint in drivers])


def _solve_position_ik(body, tip, joints, active, drivers, target, guess):
    """周辺の解を初期値にして、指定位置に対する関節角を求める。"""
    q = guess.copy()
    _set_pose(body, joints, q)
    for _ in range(100):
        point = np.asarray(tip.p).copy()
        error = target - point
        distance = np.linalg.norm(error)
        if distance < 2e-14:
            return q
        step = np.linalg.lstsq(_position_jacobian(drivers, point), error, rcond=1e-10)[0]
        for scale in (1., 0.5, 0.25, 0.125, 0.0625):
            candidate = q.copy()
            candidate[active] += scale * step
            _set_pose(body, joints, candidate)
            if np.linalg.norm(target - tip.p) < distance:
                q = candidate
                break
        else:
            break
    raise ValueError('手先位置に到達できません。直線経路、使用関節、または IK 初期角を確認してください。')


def _line_progress(time, ramp):
    """直線上の進行度と、その時間に関する一階・二階微分を返す。"""
    duration = time[-1]
    if not 0. < ramp <= duration / 2.:
        raise ValueError('ramp_s は正で、動作時間の半分以下にしてください。')
    scale = 1. / (duration - ramp)
    position = (time - ramp / 2) * scale
    velocity = np.full_like(time, scale)
    acceleration = np.zeros_like(time)
    for mask, remaining, sign in ((time < ramp, time, 1.), (time > duration-ramp, duration-time, -1.)):
        s = remaining[mask] / ramp
        distance = ramp * scale * s**5 * (7 - 14*s + 10*s**2 - 2.5*s**3)
        position[mask] = distance if sign > 0. else 1. - distance
        velocity[mask] = scale * s**4 * (35 - 84*s + 70*s**2 - 20*s**3)
        acceleration[mask] = sign * scale * 140 * s**3 * (1-s)**3 / ramp
    return position, velocity, acceleration


def _cartesian_trajectory(body, tip, joint_names, time, start, target, settings):
    """手先を始点から終点まで直線上で動かすための関節状態を求める。"""
    active_names = tuple(settings['position_joints'])
    if not active_names or len(set(active_names)) != len(active_names) or not set(active_names) <= set(joint_names):
        raise ValueError('position_joints は Body にある重複しない関節名にしてください。')
    ancestors = set()
    link = tip
    while link is not None:
        ancestors.add(link.name)
        link = link.parent
    joints = [body.link(name) for name in joint_names]
    active = np.asarray([joint_names.index(name) for name in active_names], dtype=np.intp)
    drivers = [joints[i] for i in active]
    if any(joint.name not in ancestors or joint.jointType != joint.RevoluteJoint for joint in drivers):
        raise ValueError('位置 IK に使う関節は手先までの経路上にある回転関節にしてください。')
    seed = settings.get('ik_seed_rad', {})
    if not set(seed) <= set(active_names):
        raise ValueError('ik_seed_rad は position_joints に含まれる関節にだけ指定できます。')
    guess = start.copy()
    for name, angle in seed.items():
        guess[joint_names.index(name)] = angle
    if not np.isfinite(guess).all():
        raise ValueError('IK の初期角は有限値にしてください。')
    _set_pose(body, joints, start)
    first = np.asarray(tip.p).copy()
    goal = _solve_position_ik(body, tip, joints, active, drivers, target, guess)
    prealign = tuple(settings.get('prealign_joints', ()))
    if not set(prealign) <= set(active_names):
        raise ValueError('prealign_joints は position_joints に含まれる関節にしてください。')
    align_indices = [joint_names.index(name) for name in prealign]
    start[align_indices] = goal[align_indices]
    _set_pose(body, joints, start)
    if np.linalg.norm(tip.p - first) > 1e-10:
        raise ValueError('基部の事前整列で手先の始点が動きます。prealign_joints を確認してください。')

    fraction, speed, acceleration = _line_progress(time, float(settings.get('ramp_s', 0.5)))
    segment = target - first
    points = first + fraction[:, None] * segment
    q = np.empty((len(time), len(joints)))
    q[0], q[-1] = start, goal
    qd = np.zeros_like(q)
    qdd = np.zeros_like(q)
    # 終点から戻る順序で同じ肘の解を追い、直立特異点に近づける。
    for i in range(len(time)-2, 0, -1):
        q[i] = _solve_position_ik(body, tip, joints, active, drivers, points[i], q[i+1])
        jacobian = _position_jacobian(drivers, tip.p)
        qd[i, active] = np.linalg.lstsq(jacobian, speed[i] * segment, rcond=1e-10)[0]
        for joint, rate in zip(joints, qd[i]):
            joint.dq = rate
            joint.ddq = 0.
        body.calcForwardKinematics(True, True)
        # qdd=0 での手先加速度が、角速度に起因する Jdot qdot に当たる。
        qdd[i, active] = np.linalg.lstsq(jacobian, acceleration[i] * segment - tip.dv, rcond=1e-10)[0]
    return q, qd, qdd


def _joint_trajectory(settings, body, tip, joint_names, samples):
    duration = float(settings['duration_s'])
    if samples < 2 or not np.isfinite(duration) or duration <= 0.:
        raise ValueError('サンプル数は2以上、動作時間は正の有限値にしてください。')
    start = _angles(settings, 'start_rad', joint_names)
    time = np.linspace(0., duration, samples)
    if 'target_m' in settings:
        target = np.asarray(settings['target_m'], dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError('target_m は世界座標系の有限な [x, y, z] にしてください。')
        q, qd, qdd = _cartesian_trajectory(body, tip, joint_names, time, start, target, settings)
        return time, q, qd, qdd, target

    # 旧形式の関節目標を指定した設定は、従来の7次補間を使う。
    goal = _angles(settings, 'goal_rad', joint_names)
    _set_pose(body, [body.link(name) for name in joint_names], goal)
    target = np.asarray(tip.p).copy()
    s = time[:, None] / duration
    change = goal - start
    q = start + s**4 * (35 - 84*s + 70*s**2 - 20*s**3) * change
    qd = 140*s**3 * (1-s)**3 * change / duration
    qdd = 420*s**2 * (1-s)**2 * (1-2*s) * change / duration**2
    return time, q, qd, qdd, target


def compare_realistic(samples=4001, *, body_file=DATA_DIR / 'MG996R_Tabletop_5DOF.body',
                      section_file=DATA_DIR / 'link_materials_and_sections.json',
                      motion_file=DATA_DIR / 'cartesian_line_trajectory.json'):
    """入力 Body と同じ目標軌道で剛体・柔軟トルクを比較する。

    Args:
        samples: 軌道のサンプル数。
        body_file: 関節配置と付加質量を記録した Choreonoid Body。
        section_file: FEM 用の材質、断面、減衰の JSON。
        motion_file: 開始関節角、手先の目標座標、動作時間の JSON。

    Returns:
        Body を使った計算結果と、CSV・GUI の生成に必要な軌道。
    """
    from cnoid import Body

    body_file = Path(body_file).resolve()
    beams, rayleigh = read_sections(section_file)
    body = Body.BodyLoader().load(str(body_file))
    if body is None:
        raise ValueError(f'Body モデルを読み込めません: {body_file}')
    arm = ChoreonoidFEM(body, beams)
    body.rootLink.p = np.zeros(3)
    body.rootLink.R = np.eye(3)
    motion = json.loads(Path(motion_file).read_text(encoding='utf-8'))
    tip = arm.model.link_names.index(motion['tip_link'])
    time, q, qd, qdd, target = _joint_trajectory(motion, body, body.link(motion['tip_link']), arm.joint_names, samples)
    result = arm.compare(time, q, qd, qdd, gravity=GRAVITY, rayleigh=rayleigh, static_initial=True)
    reference = inverse_dynamics(arm.model, q, qd, qdd, gravity=GRAVITY, method='sequential').tau
    return TabletopRun(arm, result, body_file, time, q, tip, target, reference)


def _plot(run, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = run.model.joint_names
    fig, axes = plt.subplots(len(names), 2, figsize=(10.8, 8.1), sharex=True, sharey='row',
                             layout='constrained', squeeze=False)
    fig.suptitle('MG996R joint torques under gravity', x=0.02, ha='left', fontsize=18, weight='bold')
    rigid, flexible = run.result.rigid.tau, run.result.flexible.tau
    axes[0, 0].set_title('Rigid links', loc='left', fontsize=11, weight='bold', y=1.13)
    axes[0, 1].set_title('Flexible links', loc='left', fontsize=11, weight='bold', y=1.13)
    for i, (name, row) in enumerate(zip(names, axes)):
        row[0].plot(run.time, rigid[:, i], color='#193a54', lw=1.7)
        row[1].plot(run.time, flexible[:, i], color='#007d72', lw=1.7)
        row[1].tick_params(labelleft=True)
        row[0].set_ylabel(f'{name}\n[N·m]', rotation=0, labelpad=22, weight='bold', fontsize=9)
        if max(np.max(np.abs(rigid[:, i])), np.max(np.abs(flexible[:, i]))) < 1e-6:
            row[0].set_ylim(-1e-6, 1e-6)
        for axis in row:
            axis.axhline(0., color='#71818e', alpha=0.5, lw=0.6)
            axis.grid(alpha=0.2, linewidth=0.6)
            axis.spines[['top', 'right']].set_visible(False)
            axis.tick_params(labelsize=8)
            axis.margins(x=0.015)
    fig.supxlabel('Time [s]  |  Rigid and flexible plots share a torque scale within each row.',
                  fontsize=9, color='#284050')
    fig.savefig(target, dpi=170, facecolor='white')
    plt.close(fig)


def main():
    """計算条件を読み込み、トルクと GUI 再生データを保存する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=4001)
    parser.add_argument('--body', type=Path, default=DATA_DIR / 'MG996R_Tabletop_5DOF.body')
    parser.add_argument('--sections', type=Path, default=DATA_DIR / 'link_materials_and_sections.json')
    parser.add_argument('--motion', type=Path, default=DATA_DIR / 'cartesian_line_trajectory.json')
    parser.add_argument('--output', type=Path, default=DATA_DIR / 'results')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run = compare_realistic(args.samples, body_file=args.body, section_file=args.sections, motion_file=args.motion)
    rigid, flexible = run.result.rigid, run.result.flexible
    displacement = flexible.elastic_displacement[:, run.tip, :3]
    print('Body から取得した部材長 [m]', run.model.beam_lengths)
    print(f'FEM の総質量 [kg] {run.model.mass:.8f}')
    print(f'手先の最大たわみ [mm] {1000*np.linalg.norm(displacement, axis=-1).max():.8f}')
    print('関節        剛体ピーク           柔軟ピーク        同時刻の最大差 [N m]')
    for i, name in enumerate(run.model.joint_names):
        curves = (rigid.tau[:, i], flexible.tau[:, i], flexible.tau[:, i] - rigid.tau[:, i])
        print(f'{name:4s}' + ''.join(f'{np.max(np.abs(curve)):21.10g}' for curve in curves))
    header = ['time_s'] + [f'{mode}_{joint}_Nm' for mode in ('rigid_isobe', 'flexible_isobe', 'rigid_rnea')
                          for joint in run.model.joint_names] + ['tip_elastic_x_m', 'tip_elastic_y_m', 'tip_elastic_z_m']
    data = np.column_stack((run.time, rigid.tau, flexible.tau, run.rigid_body_rnea, displacement))
    np.savetxt(args.output / 'mg996r_joint_torques.csv', data,
               delimiter=',', header=','.join(header), comments='')
    indices = np.asarray(run.model.beam_segments, dtype=np.intp).ravel()
    nominal = run.result.nominal_node_positions
    np.savez_compressed(args.output / 'mg996r_choreonoid_replay.npz',
                        time=run.time, q=run.q, nodes=nominal[:, indices],
                        elastic=flexible.elastic_displacement[:, indices], target=run.target,
                        tip_elastic=displacement, body_file=str(run.body_file), joint_names=run.model.joint_names)
    if args.plot:
        _plot(run, args.output / 'mg996r_joint_torque_comparison.png')


if __name__ == '__main__':
    main()
