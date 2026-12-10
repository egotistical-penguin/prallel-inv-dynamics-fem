"""MG996R の比較結果を Choreonoid のタイムバーで再生する。"""

import os
import sys
from pathlib import Path

import numpy as np


def main():
    """MG996R の再生データを開き、卓上アームにカメラを合わせる。"""
    script = Path(__file__).resolve()
    if not __package__:
        # Choreonoid から直接開いた場合も、リポジトリの親から読み込む。
        sys.path.insert(0, str(script.parents[3]))
    from parallel_inverse_dynamics.motion_comparison.flexible_replay import FlexibleBodyReplay

    directory = Path(os.environ.get('MG996R_ARM_DATA', script.parent / 'results'))
    path = directory / 'mg996r_choreonoid_replay.npz'
    if not path.is_file():
        legacy = directory / 'mg996r_motion.npz'
        if not legacy.is_file():
            raise FileNotFoundError(f'{path} がありません。先に compare_joint_torques を実行してください。')
        path = legacy
    playback = FlexibleBodyReplay(path, name='MG996R', fallback_body=directory / 'MG996R_Tabletop.body')
    eye = np.array([0.79, -0.57, 0.62])
    focus = np.array([0.05, 0.12, 0.25])
    playback.scene.setCameraPosition(eye, focus-eye, (0., 0., 1.))
    playback.scene.setBackgroundColor((0.94, 0.96, 0.98))

    capture = os.environ.get('MG996R_GUI_CAPTURE')
    if capture:
        from cnoid import Base

        def save_view():
            playback.scene.renderScene()
            print(f'MG996R scene image saved: {playback.scene.saveImage(capture)}', flush=True)

        Base.callLater(save_view)
    print(f'MG996R view ready; peak FEM tip deflection is {playback.peak_deflection_mm:.3f} mm.', flush=True)
    return playback


if __name__ == '__main__':
    replay = main()
