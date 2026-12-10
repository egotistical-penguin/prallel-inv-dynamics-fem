"""Body の比較結果を CSV、Choreonoid 再生用 NPZ、トルク画像に保存する。"""

import numpy as np


def save_torque_csv(run, path):
    """時刻、関節別トルク・力、手先弾性変位を CSV に保存する。

    Args:
        run: Body と軌道の比較結果。
        path: 出力する CSV ファイルのパス。
    """
    rigid, flexible = run.result.rigid, run.result.flexible
    header = ['time_s'] + [f'{mode}_{joint}_{unit}' for mode in ('rigid_isobe', 'flexible_isobe', 'rigid_rnea')
                          for joint, unit in zip(run.model.joint_names, run.joint_units)]
    header += ['tip_elastic_x_m', 'tip_elastic_y_m', 'tip_elastic_z_m']
    data = np.column_stack((run.trajectory.time, rigid.tau, flexible.tau,
                            run.rigid_body_rnea, run.tip_displacement))
    np.savetxt(path, data, delimiter=',', header=','.join(header), comments='')


def save_replay_data(run, path):
    """剛体姿勢と柔軟リンク中心線の再生に必要なデータを NPZ に保存する。

    Args:
        run: Body と軌道の比較結果。
        path: 出力する NPZ ファイルのパス。
    """
    trajectory = run.trajectory
    indices = np.asarray(run.model.beam_segments, dtype=np.intp).ravel()
    np.savez_compressed(path, time=trajectory.time, q=trajectory.q,
                        nodes=run.result.nominal_node_positions[:, indices],
                        elastic=run.result.flexible.elastic_displacement[:, indices],
                        target=trajectory.target, tip_elastic=run.tip_displacement,
                        body_file=str(run.body_file), joint_names=run.model.joint_names)


def plot_joint_torques(run, path, *, title='Joint effort comparison'):
    """左に剛体、右に柔軟条件を並べ、関節ごとに同じ縦軸で画像を保存する。

    Args:
        run: Body と軌道の比較結果。
        path: 画像の保存先。拡張子で画像形式を選ぶ。
        title: グラフのタイトル。
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    names = run.model.joint_names
    fig = Figure(figsize=(10.8, 8.1), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(names), 2, sharex=True, sharey='row', squeeze=False)
    fig.suptitle(title, x=0.02, ha='left', fontsize=18, weight='bold')
    rigid, flexible = run.result.rigid.tau, run.result.flexible.tau
    axes[0, 0].set_title('Rigid links', loc='left', fontsize=11, weight='bold', y=1.13)
    axes[0, 1].set_title('Flexible links', loc='left', fontsize=11, weight='bold', y=1.13)
    for i, (name, unit, row) in enumerate(zip(names, run.joint_units, axes)):
        unit = 'N·m' if unit == 'Nm' else unit
        row[0].plot(run.trajectory.time, rigid[:, i], color='#193a54', lw=1.7)
        row[1].plot(run.trajectory.time, flexible[:, i], color='#007d72', lw=1.7)
        row[1].tick_params(labelleft=True)
        row[0].set_ylabel(f'{name}\n[{unit}]', rotation=0, labelpad=22, weight='bold', fontsize=9)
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
    fig.savefig(path, dpi=170, facecolor='white')
