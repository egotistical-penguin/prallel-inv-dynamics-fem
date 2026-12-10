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
        rigid_body_rnea: Body に記録した慣性値を使った独立照合用トルク。
    """

    model: ChoreonoidFEM
    result: BodyFEMResult
    body_file: Path
    time: np.ndarray
    q: np.ndarray
    tip: int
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
    material = config['material']
    density, young, poisson = (float(material[key]) for key in ('density_kg_m3', 'young_pa', 'poisson'))
    if not -1. < poisson < 0.5:
        raise ValueError('ポアソン比は -1 より大きく 0.5 より小さくしてください。')
    sections = {}
    for name, geometry in config['sections'].items():
        outer = float(geometry['outer_mm']) / 1000.
        wall = float(geometry['wall_mm']) / 1000.
        if not 0. < 2 * wall < outer or not np.isfinite([outer, wall]).all():
            raise ValueError(f'{name}: 正方形中空断面は 0 < 2×肉厚 < 外寸 としてください。')
        inner = outer - 2 * wall
        second = (outer**4 - inner**4) / 12.
        sections[name] = BeamSection(density, outer**2 - inner**2, second, second,
                                     wall * (outer - wall)**3, young, young / (2 * (1 + poisson)))
    beams = {name: BodyBeam(sections[item['section']], end_link=item.get('end_link'), tip=item.get('tip'))
             for name, item in config['beams'].items()}
    damping = config['rayleigh']
    return beams, (float(damping['mass_per_s']), float(damping['stiffness_s']))


def _joint_trajectory(settings, joint_names, samples):
    duration = float(settings['duration_s'])
    if samples < 2 or not np.isfinite(duration) or duration <= 0.:
        raise ValueError('サンプル数は2以上、動作時間は正の有限値にしてください。')
    endpoints = []
    for field in ('start_rad', 'goal_rad'):
        angles = settings[field]
        if set(angles) != set(joint_names):
            raise ValueError(f'{field}: Body の関節名と設定の関節名を一致させてください。')
        endpoints.append(np.array([angles[name] for name in joint_names], dtype=float))
    start, goal = endpoints
    time = np.linspace(0., duration, samples)
    s = time[:, None] / duration
    change = goal - start
    q = start + s**4 * (35 - 84*s + 70*s**2 - 20*s**3) * change
    qd = 140*s**3 * (1-s)**3 * change / duration
    qdd = 420*s**2 * (1-s)**2 * (1-2*s) * change / duration**2
    return time, q, qd, qdd


def compare_realistic(samples=4001, *, body_file=DATA_DIR / 'MG996R_Tabletop.body',
                      section_file=DATA_DIR / 'fem_sections.json', motion_file=DATA_DIR / 'trajectory.json'):
    """入力 Body と同じ目標軌道で剛体・柔軟トルクを比較する。

    Args:
        samples: 軌道のサンプル数。
        body_file: 関節配置と付加質量を記録した Choreonoid Body。
        section_file: FEM 用の材質、断面、減衰の JSON。
        motion_file: 関節の開始角度、目標角度、動作時間の JSON。

    Returns:
        Body を使った計算結果と、CSV・GUI の生成に必要な軌道。
    """
    body_file = Path(body_file).resolve()
    beams, rayleigh = read_sections(section_file)
    arm = ChoreonoidFEM.load(body_file, beams)
    motion = json.loads(Path(motion_file).read_text(encoding='utf-8'))
    tip = arm.model.link_names.index(motion['tip_link'])
    time, q, qd, qdd = _joint_trajectory(motion, arm.joint_names, samples)
    result = arm.compare(time, q, qd, qdd, gravity=GRAVITY, rayleigh=rayleigh, static_initial=True)
    reference = inverse_dynamics(arm.model, q, qd, qdd, gravity=GRAVITY, method='sequential').tau
    return TabletopRun(arm, result, body_file, time, q, tip, reference)


def _plot(run, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = run.model.joint_names
    fig, axes = plt.subplots(len(names), 2, figsize=(10.8, 8.1), sharex=True, layout='constrained', squeeze=False)
    fig.suptitle('Tabletop MG996R arm under gravity', x=0.02, ha='left', fontsize=18, weight='bold')
    rigid, flexible = run.result.rigid.tau, run.result.flexible.tau
    axes[0, 0].set_title('Joint torque [N·m]', loc='left', fontsize=11, weight='bold')
    axes[0, 1].set_title('Flexible minus rigid [mN·m]', loc='left', fontsize=11, weight='bold')
    for i, (name, row) in enumerate(zip(names, axes)):
        row[0].plot(run.time, rigid[:, i], color='#193a54', lw=1.7, label='Rigid')
        row[0].plot(run.time, flexible[:, i], '--', color='#007d72', lw=1.2, label='Flexible')
        row[1].plot(run.time, 1000 * (flexible[:, i] - rigid[:, i]), color='#a14d20', lw=1.45)
        row[0].set_ylabel(name, rotation=0, labelpad=16, weight='bold')
        for axis in row:
            axis.axhline(0., color='#71818e', alpha=0.5, lw=0.6)
            axis.grid(alpha=0.2, linewidth=0.6)
            axis.spines[['top', 'right']].set_visible(False)
            axis.tick_params(labelsize=8)
            axis.margins(x=0.015)
    axes[0, 0].legend(loc='best', frameon=False, fontsize=8, ncol=2)
    fig.supxlabel('Time [s]  |  Geometry and rigid attachments from Body; beam sections from JSON.',
                  fontsize=9, color='#284050')
    fig.savefig(target, dpi=170, facecolor='white')
    plt.close(fig)


def main():
    """計算条件を読み込み、トルクと GUI 再生データを保存する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=4001)
    parser.add_argument('--body', type=Path, default=DATA_DIR / 'MG996R_Tabletop.body')
    parser.add_argument('--sections', type=Path, default=DATA_DIR / 'fem_sections.json')
    parser.add_argument('--motion', type=Path, default=DATA_DIR / 'trajectory.json')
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
    np.savetxt(args.output / 'mg996r_gravity_torque.csv', data, delimiter=',', header=','.join(header), comments='')
    indices = np.asarray(run.model.beam_segments, dtype=np.intp).ravel()
    nominal = run.result.nominal_node_positions
    np.savez_compressed(args.output / 'mg996r_motion.npz', time=run.time, q=run.q, nodes=nominal[:, indices],
                        elastic=flexible.elastic_displacement[:, indices], target=nominal[-1, run.tip],
                        tip_elastic=displacement, body_file=str(run.body_file), joint_names=run.model.joint_names)
    if args.plot:
        _plot(run, args.output / 'mg996r_gravity_torque.png')


if __name__ == '__main__':
    main()
