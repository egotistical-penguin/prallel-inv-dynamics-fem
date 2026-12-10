"""MG996R の剛体姿勢と FEM 中心線を Choreonoid で再生する。"""

import os
from pathlib import Path

import numpy as np
from cnoid import Base, BodyPlugin, Util


directory = Path(os.environ.get('MG996R_ARM_DATA', Path(__file__).resolve().parent / 'results'))
trajectory_file = directory / 'mg996r_choreonoid_replay.npz'
if not trajectory_file.is_file():
    trajectory_file = directory / 'mg996r_motion.npz'
with np.load(trajectory_file) as trajectory:
    time = trajectory['time']
    q = trajectory['q']
    nominal = trajectory['nodes']
    elastic = trajectory['elastic']
    target = trajectory['target']
    tip_elastic = trajectory['tip_elastic'] if 'tip_elastic' in trajectory else elastic[:, -1, :3]
    body_file = Path(trajectory['body_file'].item()) if 'body_file' in trajectory else directory / 'MG996R_Tabletop.body'
    joint_names = trajectory['joint_names'].tolist() if 'joint_names' in trajectory else None

root = Base.RootItem.instance
arm = BodyPlugin.BodyItem()
if not arm.load(str(body_file)):
    raise RuntimeError(f'Body モデルを読み込めません: {body_file}')
arm.name = 'MG996R arm | rigid pose'
root.addChildItem(arm)
arm.setChecked(True)
joints = ([arm.body.link(name) for name in joint_names] if joint_names is not None else
          [arm.body.joint(i) for i in range(arm.body.numJoints)])
if len(joints) != q.shape[1] or any(joint is None for joint in joints):
    raise ValueError('再生データの関節名が入力 Body と一致しません。')
window = Base.MainWindow.instance
tip_deflection_mm = 1000 * np.linalg.norm(tip_elastic, axis=-1)
peak = int(tip_deflection_mm.argmax())


def line_style(color, width):
    """指定色と線幅のシーングラフ用線セットを作る。"""
    lines = Util.SgLineSet()
    lines.getOrCreateMaterial().setDiffuseColor(color)
    lines.lineWidth = width
    return lines


overlay = Base.SceneItem()
overlay.name = 'FEM flexible centerline (actual scale)'
centerline = line_style((1., 0.37, 0.10), 4.)
subdivisions = 17
element_count = nominal.shape[1] // 2
centerline.setVertices(np.zeros((element_count * subdivisions, 3), dtype=np.float32))
for element in range(element_count):
    first = element * subdivisions
    for i in range(1, subdivisions):
        centerline.addLine(first + i - 1, first + i)
overlay.getTopNode().addChild(centerline)
root.addChildItem(overlay)
overlay.setChecked(False)

marker = Base.SceneItem()
marker.name = 'Target point'
cross = line_style((0.12, 0.67, 0.48), 2.5)
cross.setVertices(np.asarray([target + sign * 0.012 * direction for direction in np.eye(3)
                              for sign in (-1, 1)], dtype=np.float32))
for axis in range(3):
    cross.addLine(2*axis, 2*axis + 1)
marker.getTopNode().addChild(cross)
root.addChildItem(marker)
marker.setChecked(True)

s = np.linspace(0., 1., subdivisions)[:, None]
h1, h2 = 1 - 3*s*s + 2*s**3, s - 2*s*s + s**3
h3, h4 = 3*s*s - 2*s**3, -s*s + s**3


def center_points(frame):
    """各はりの中心線上の点に、補間した実寸の弾性変位を足す。"""
    points = []
    for i in range(0, len(nominal[frame]), 2):
        start, end = nominal[frame, i:i+2]
        start_elastic, end_elastic = elastic[frame, i:i+2]
        chord = end - start
        axis = chord / np.linalg.norm(chord)
        first, last = start_elastic[:3], end_elastic[:3]
        axial_first = np.dot(first, axis) * axis
        axial_last = np.dot(last, axis) * axis
        displacement = ((1-s)*axial_first + s*axial_last + h1*(first-axial_first) + h3*(last-axial_last)
                        + h2*np.cross(start_elastic[3:], chord) + h4*np.cross(end_elastic[3:], chord))
        points.extend(start + s*chord + displacement)
    return points


def update(t):
    """タイムバーの時刻に合わせて姿勢、中心線、たわみ表示を更新する。"""
    frame = int(np.clip(np.searchsorted(time, t), 0, len(time)-1))
    for joint, angle in zip(joints, q[frame]):
        joint.q = angle
    arm.notifyKinematicStateChange(True)
    centerline.setVertices(np.asarray(center_points(frame), dtype=np.float32))
    centerline.notifyUpdate()
    window.setWindowTitle(f'MG996R | FEM tip deflection {tip_deflection_mm[frame]:.3f} mm '
                          f'(peak {tip_deflection_mm[peak]:.3f} mm) | t = {time[frame]:.2f} s')
    return True


bar = Base.TimeBar.instance
bar.setTimeRange(float(time[0]), float(time[-1]))
bar.setFrameRate(100.)
connection = bar.sigTimeChanged.connect(update)
bar.setTime(float(time[peak]))
update(bar.time)

scene = Base.SceneView.instance.sceneWidget
eye = np.array([0.79, -0.57, 0.62])
focus = np.array([0.05, 0.12, 0.25])
scene.setCameraPosition(eye, focus-eye, (0., 0., 1.))
scene.setBackgroundColor((0.94, 0.96, 0.98))
capture = os.environ.get('MG996R_GUI_CAPTURE')
if capture:
    def save_view():
        """指定された出力先に現在のシーンを保存する。"""
        scene.renderScene()
        print(f'MG996R scene image saved: {scene.saveImage(capture)}', flush=True)

    Base.callLater(save_view)
print(f'MG996R view ready; peak FEM tip deflection is {tip_deflection_mm[peak]:.3f} mm.', flush=True)
