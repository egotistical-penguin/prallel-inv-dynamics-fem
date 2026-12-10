"""Body と設定ファイルから、同一軌道の剛体・柔軟トルクを比較する。"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..fem.choreonoid_fem_model import BodyFEMResult, ChoreonoidFEM
from ..rigid_inverse_dynamics import inverse_dynamics
from .beam_section_config import read_beam_config
from .joint_trajectory import JointTrajectory, plan_joint_trajectory


@dataclass(frozen=True)
class BodyMotionComparison:
    """同一の Body と目標軌道に対する逆動力学の比較結果。

    Attributes:
        model: はりを組み立てたモデル。joint_names で関節の並びを取得する。
        result: 弾性を拘束した結果と、弾性を考慮した結果。
        body_file: 計算に使った Body ファイルの絶対パス。
        trajectory: 目標時刻、関節状態と手先の目標位置。
        tip_node: 手先リンク原点に対応する節点の番号。
        joint_units: 関節順の駆動力の単位。回転は Nm、直動は N。
        rigid_body_rnea: 照合用の剛体 Newton–Euler トルク・力 (samples, joints)。
    """

    model: ChoreonoidFEM
    result: BodyFEMResult
    body_file: Path
    trajectory: JointTrajectory
    tip_node: int
    joint_units: tuple[str, ...]
    rigid_body_rnea: np.ndarray

    @property
    def tip_displacement(self):
        """世界座標での手先弾性変位 (samples, 3) [m] を返す。"""
        return self.result.flexible.elastic_displacement[:, self.tip_node, :3]


def compare_body_motion(body_file, section_file, motion_file, *, samples=None, gravity=(0., 0., -9.81)):
    """Body と2つの JSON を読み、剛体と柔軟リンクのトルク・力を計算する。

    基底は世界原点で固定し、柔軟条件は初期姿勢の静的平衡から計算する。

    Args:
        body_file: 部品質量、慣性、取付位置を持つ Choreonoid Body のパス。
        section_file: リンク別の材質・断面・減衰を指定する JSON のパス。
        motion_file: 手先リンク、始点、目標、動作時間を指定する JSON のパス。
        samples: 軌道設定の dt_s に優先するサンプル数。両方省略した場合は 4001 点。
        gravity: 世界座標系の重力加速度 (3,) [m/s²]。

    Returns:
        目標軌道、比較結果と、ファイル出力に必要なモデル情報。

    Raises:
        ImportError: Choreonoid の Python バインディングを読み込めない。
        ValueError: Body、断面設定または軌道の条件が不正。
    """
    from cnoid import Body

    body_file = Path(body_file).resolve()
    beams, rayleigh = read_beam_config(section_file)
    body = Body.BodyLoader().load(str(body_file))
    if body is None:
        raise ValueError(f'Body モデルを読み込めません: {body_file}')
    arm = ChoreonoidFEM(body, beams)
    body.rootLink.p = np.zeros(3)
    body.rootLink.R = np.eye(3)
    motion = json.loads(Path(motion_file).read_text(encoding='utf-8'))
    trajectory = plan_joint_trajectory(body, arm.joint_names, motion, samples=samples)
    tip_node = arm.model.link_names.index(motion['tip_link'])
    time, q, qd, qdd = trajectory.time, trajectory.q, trajectory.qd, trajectory.qdd
    result = arm.compare(time, q, qd, qdd, gravity=gravity, rayleigh=rayleigh, static_initial=True)
    reference = inverse_dynamics(arm.model, q, qd, qdd, gravity=gravity, method='sequential').tau
    joint_units = tuple('N' if body.link(name).jointType == Body.Link.PrismaticJoint else 'Nm'
                        for name in arm.joint_names)
    return BodyMotionComparison(arm, result, body_file, trajectory, tip_node, joint_units, reference)
