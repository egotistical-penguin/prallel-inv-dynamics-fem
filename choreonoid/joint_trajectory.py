"""Choreonoid Body 上で目標位置を通る関節軌道を生成する。"""

from dataclasses import dataclass

import numpy as np

from ..time_grid import DEFAULT_DT_S, make_time_grid


@dataclass(frozen=True)
class JointTrajectory:
    """同じ時刻列に並んだ関節の目標状態と手先の目標位置。

    Attributes:
        time: 時刻列 (samples,) [s]。
        q: 関節変位 (samples, joints) [rad または m]。
        qd: 関節速度 (samples, joints) [rad/s または m/s]。
        qdd: 関節加速度 (samples, joints) [rad/s² または m/s²]。
        target: 世界座標系での手先目標位置 (3,) [m]。
    """

    time: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray
    target: np.ndarray


def plan_joint_trajectory(body, joint_names, settings):
    """手先の直線軌道または関節補間から、各時刻の関節状態を求める。

    Args:
        body: Choreonoid の Body。基底姿勢は固定し、計算には複製を使う。
        joint_names: 結果の配列で使う関節名の並び。
        settings: tip_link、duration_s、start_rad を含む設定辞書。
            手先位置を目標にする場合は target_m と、IK で使う position_joints を指定する。
            interpolation が joint の場合は終点の関節角へ各関節を等速で補間する。
            cartesian（既定値）の場合は手先の直線上の各時刻で IK を解く。
            直線軌道では prealign_joints の向きをそろえる時間を prealign_s [s] で指定できる。
            正の値を指定すると、手先を始点に保ったまま、動作時間の冒頭で整列する。
            関節補間では goal_rad に全関節の目標変位を指定する。
            dt_s で時刻の刻み [s] を指定する。省略時は 0.01 秒。終点は duration_s にそろえる。

    Returns:
        時刻、関節状態、手先の終点を格納した JointTrajectory。

    Raises:
        ValueError: 軌道設定が不正、または手先が指定位置に到達できない。
    """
    body = body.clone()
    tip = body.link(settings['tip_link'])
    if tip is None:
        raise ValueError(f"手先リンク {settings['tip_link']} が Body にありません。")
    time = make_time_grid(settings['duration_s'], settings.get('dt_s', DEFAULT_DT_S))
    duration = float(time[-1])
    start = _angles(settings, 'start_rad', joint_names)
    if 'target_m' in settings:
        target = np.asarray(settings['target_m'], dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError('target_m は世界座標系の有限な [x, y, z] にしてください。')
        q, qd, qdd = _trajectory_to_target(body, tip, joint_names, time, start, target, settings)
        return JointTrajectory(time, q, qd, qdd, target)

    # 旧形式の関節目標を指定した設定は、従来の7次補間を使う。
    goal = _angles(settings, 'goal_rad', joint_names)
    _set_pose(body, [body.link(name) for name in joint_names], goal)
    target = np.asarray(tip.p).copy()
    q, qd, qdd = _smooth_joint_motion(time, duration, start, goal)
    return JointTrajectory(time, q, qd, qdd, target)


def _smooth_joint_motion(time, duration, start, goal):
    """両端の速度・加速度がゼロになる7次補間で関節軌道を求める。"""
    s = time[:, None] / duration
    change = goal - start
    q = start + s**4 * (35 - 84*s + 70*s**2 - 20*s**3) * change
    qd = 140*s**3 * (1-s)**3 * change / duration
    qdd = 420*s**2 * (1-s)**2 * (1-2*s) * change / duration**2
    return q, qd, qdd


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
    raise ValueError('手先位置に到達できません。目標軌道、使用関節、または IK 初期角を確認してください。')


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


def _trajectory_to_target(body, tip, joint_names, time, start, target, settings):
    """手先の終点を満たす関節軌道を、指定した補間方法で求める。"""
    interpolation = settings.get('interpolation', 'cartesian')
    if interpolation not in ('cartesian', 'joint'):
        raise ValueError('interpolation は cartesian または joint にしてください。')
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
    goal = _solve_position_ik(body, tip, joints, active, drivers, target, guess)
    if interpolation == 'joint':
        speed = (goal - start) / time[-1]
        q = start + time[:, None] * speed
        q[-1] = goal
        return q, np.broadcast_to(speed, q.shape).copy(), np.zeros_like(q)

    _set_pose(body, joints, start)
    first = np.asarray(tip.p).copy()
    prealign = tuple(settings.get('prealign_joints', ()))
    if not set(prealign) <= set(active_names):
        raise ValueError('prealign_joints は position_joints に含まれる関節にしてください。')
    prealign_s = float(settings.get('prealign_s', 0.))
    if not 0. <= prealign_s < time[-1] or (prealign_s > 0. and not prealign):
        raise ValueError('prealign_s は動作時間未満とし、正の場合は prealign_joints を指定してください。')
    align_indices = [joint_names.index(name) for name in prealign]
    aligned = start.copy()
    aligned[align_indices] = goal[align_indices]
    _set_pose(body, joints, aligned)
    if np.linalg.norm(tip.p - first) > 1e-10:
        raise ValueError('基部の事前整列で手先の始点が動きます。prealign_joints を確認してください。')

    motion_time = np.maximum(time - prealign_s, 0.)
    fraction, speed, acceleration = _line_progress(motion_time, float(settings.get('ramp_s', 0.5)))
    segment = target - first
    points = first + fraction[:, None] * segment
    q = np.empty((len(time), len(joints)))
    q[0], q[-1] = aligned, goal
    qd = np.zeros_like(q)
    qdd = np.zeros_like(q)
    first_motion = np.searchsorted(time, prealign_s, side='right')
    if prealign_s > 0.:
        turning = slice(0, first_motion)
        q[turning], qd[turning], qdd[turning] = _smooth_joint_motion(time[turning], prealign_s, start, aligned)
        for angles in q[turning]:
            _set_pose(body, joints, angles)
            if np.linalg.norm(tip.p - first) > 1e-10:
                raise ValueError('事前整列の途中で手先が移動します。prealign_joints を確認してください。')

    # 終点から戻る順序で同じ肘の解を追い、直立特異点に近づける。
    for i in range(len(time)-2, first_motion-1, -1):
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
