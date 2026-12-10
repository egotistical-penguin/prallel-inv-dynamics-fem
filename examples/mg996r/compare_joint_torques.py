"""MG996R 5関節アームの剛体・柔軟トルクを比較する。"""

import argparse
from pathlib import Path

import numpy as np

from parallel_inverse_dynamics.choreonoid import compare_body_motion
from parallel_inverse_dynamics.choreonoid.comparison_output import (
    plot_joint_torques, save_replay_data, save_torque_csv,
)


DATA_DIR = Path(__file__).resolve().parent


def main():
    """入力を選び、ライブラリで比較を実行して結果を保存する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=8001, help='始点と終点を含むサンプル数 (既定値 8001)')
    parser.add_argument('--body', type=Path, default=DATA_DIR / 'MG996R_Tabletop_5DOF.body',
                        help='Choreonoid の Body ファイル')
    parser.add_argument('--sections', type=Path, default=DATA_DIR / 'link_materials_and_sections.json',
                        help='リンク別の材質・はり断面・減衰の JSON')
    parser.add_argument('--motion', type=Path, default=DATA_DIR / 'cartesian_line_trajectory.json',
                        help='手先の始点・目標・動作時間の JSON')
    parser.add_argument('--output', type=Path, default=DATA_DIR / 'results', help='CSV と再生データの保存先')
    parser.add_argument('--plot', action='store_true', help='トルク比較グラフも PNG で保存')
    args = parser.parse_args()

    try:
        run = compare_body_motion(args.body, args.sections, args.motion, samples=args.samples)
    except ImportError as error:
        parser.error(f'Choreonoid の Python バインディングを確認してください。 {error}')
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    args.output.mkdir(parents=True, exist_ok=True)
    save_torque_csv(run, args.output / 'mg996r_joint_torques.csv')
    save_replay_data(run, args.output / 'mg996r_choreonoid_replay.npz')
    if args.plot:
        plot_joint_torques(run, args.output / 'mg996r_joint_torque_comparison.png',
                           title='MG996R joint torques under gravity')

    print('Body から取得した部材長 [m]', run.model.beam_lengths)
    print(f'FEM の総質量 [kg] {run.model.mass:.8f}')
    print(f'手先の最大たわみ [mm] {1000*np.linalg.norm(run.tip_displacement, axis=-1).max():.8f}')
    rigid, flexible = run.result.rigid.tau, run.result.flexible.tau
    peaks = np.max(np.abs((rigid, flexible, flexible - rigid)), axis=1)
    print('関節        剛体ピーク           柔軟ピーク        同時刻の最大差 [N m]')
    for name, values in zip(run.model.joint_names, peaks.T):
        print(f'{name:4s}' + ''.join(f'{value:21.10g}' for value in values))
    print(f'出力先 {args.output.resolve()}')


if __name__ == '__main__':
    main()
