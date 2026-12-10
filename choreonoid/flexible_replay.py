"""剛体姿勢と実寸の FEM 中心線を Choreonoid で再生する。"""

from pathlib import Path

import numpy as np


class FlexibleBodyReplay:
    """保存済みの目標姿勢、中心線、目標点をタイムバーで再生する。

    Choreonoid の Python スクリプト内で生成し、タイムバーとの接続を保つため
    インスタンスを保持する。柔軟リンクの中心線はアイテム一覧から表示できる。

    Args:
        path: save_replay_data() で出力した NPZ のパス。
        name: アームのアイテム名とウィンドウタイトルに使う名称。
        fallback_body: Body パスを持たない旧形式の再生データに使う Body。

    Attributes:
        arm: 剛体姿勢を表示する Choreonoid の BodyItem。
        overlay: 柔軟リンクの中心線を表示する SceneItem。
        scene: カメラや背景を設定する Choreonoid のシーンウィジェット。
        peak_deflection_mm: 目標軌道中の手先たわみの最大値 [mm]。
    """

    def __init__(self, path, *, name='Arm', fallback_body=None):
        from cnoid import Base, BodyPlugin

        with np.load(path) as data:
            self._time = data['time']
            self._q = data['q']
            self._nominal = data['nodes']
            self._elastic = data['elastic']
            tip = data['tip_elastic'] if 'tip_elastic' in data else self._elastic[:, -1, :3]
            target = data['target']
            body_file = Path(data['body_file'].item()) if 'body_file' in data else fallback_body
            names = data['joint_names'].tolist() if 'joint_names' in data else None
        if body_file is None:
            raise ValueError('再生データに Body パスがありません。fallback_body を指定してください。')
        self._name = name
        self._tip_deflection_mm = 1000 * np.linalg.norm(tip, axis=-1)
        peak = int(self._tip_deflection_mm.argmax())
        self.peak_deflection_mm = float(self._tip_deflection_mm[peak])

        self.arm = arm = BodyPlugin.BodyItem()
        if not arm.load(str(body_file)):
            raise RuntimeError(f'Body モデルを読み込めません: {body_file}')
        self._joints = ([arm.body.link(joint) for joint in names] if names is not None else
                        [arm.body.joint(i) for i in range(arm.body.numJoints)])
        if len(self._joints) != self._q.shape[1] or any(joint is None for joint in self._joints):
            raise ValueError('再生データの関節名が入力 Body と一致しません。')
        root = Base.RootItem.instance
        arm.name = f'{name} | rigid pose'
        root.addChildItem(arm)
        arm.setChecked(True)

        self.overlay = Base.SceneItem()
        self.overlay.name = 'FEM flexible centerline (actual scale)'
        self._centerline = _line_style((1., 0.37, 0.10), 4.)
        self._subdivisions = 17
        element_count = self._nominal.shape[1] // 2
        self._centerline.setVertices(np.zeros((element_count * self._subdivisions, 3), dtype=np.float32))
        for element in range(element_count):
            first = element * self._subdivisions
            for i in range(1, self._subdivisions):
                self._centerline.addLine(first + i - 1, first + i)
        self.overlay.getTopNode().addChild(self._centerline)
        root.addChildItem(self.overlay)
        self.overlay.setChecked(False)

        marker = Base.SceneItem()
        marker.name = 'Target point'
        cross = _line_style((0.12, 0.67, 0.48), 2.5)
        cross.setVertices(np.asarray([target + sign * 0.012 * axis for axis in np.eye(3) for sign in (-1, 1)],
                                     dtype=np.float32))
        for axis in range(3):
            cross.addLine(2*axis, 2*axis + 1)
        marker.getTopNode().addChild(cross)
        root.addChildItem(marker)
        marker.setChecked(True)

        self._window = Base.MainWindow.instance
        self.scene = Base.SceneView.instance.sceneWidget
        bar = Base.TimeBar.instance
        bar.setTimeRange(float(self._time[0]), float(self._time[-1]))
        bar.setFrameRate(100.)
        self._connection = bar.sigTimeChanged.connect(self._update)
        bar.setTime(float(self._time[peak]))
        self._update(bar.time)

    def _update(self, time):
        frame = int(np.clip(np.searchsorted(self._time, time), 0, len(self._time)-1))
        for joint, angle in zip(self._joints, self._q[frame]):
            joint.q = angle
        self.arm.notifyKinematicStateChange(True)
        points = _center_points(self._nominal[frame], self._elastic[frame], self._subdivisions)
        self._centerline.setVertices(np.asarray(points, dtype=np.float32).reshape(-1, 3))
        self._centerline.notifyUpdate()
        self._window.setWindowTitle(f'{self._name} | FEM tip deflection {self._tip_deflection_mm[frame]:.3f} mm '
                                    f'(peak {self.peak_deflection_mm:.3f} mm) | t = {self._time[frame]:.2f} s')
        return True


def _line_style(color, width):
    from cnoid import Util

    lines = Util.SgLineSet()
    lines.getOrCreateMaterial().setDiffuseColor(color)
    lines.lineWidth = width
    return lines


def _center_points(nominal, elastic, subdivisions):
    """各はりの中心線に、補間した実寸の弾性変位を足す。"""
    s = np.linspace(0., 1., subdivisions)[:, None]
    h1, h2 = 1 - 3*s*s + 2*s**3, s - 2*s*s + s**3
    h3, h4 = 3*s*s - 2*s**3, -s*s + s**3
    points = []
    for i in range(0, len(nominal), 2):
        start, end = nominal[i:i+2]
        start_elastic, end_elastic = elastic[i:i+2]
        chord = end - start
        axis = chord / np.linalg.norm(chord)
        first, last = start_elastic[:3], end_elastic[:3]
        axial_first = np.dot(first, axis) * axis
        axial_last = np.dot(last, axis) * axis
        displacement = ((1-s)*axial_first + s*axial_last + h1*(first-axial_first) + h3*(last-axial_last)
                        + h2*np.cross(start_elastic[3:], chord) + h4*np.cross(end_elastic[3:], chord))
        points.extend(start + s*chord + displacement)
    return points
