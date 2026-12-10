"""軸力と曲げモーメントを用いて、はりの初期応力剛性を求める。"""

import numpy as np

from .beam_element import _interpolation


_STRESS_POINTS = (1. + np.array([-1., 1.]) / np.sqrt(3.)) / 2.
_STRESS_WEIGHTS = np.ones(2)


class BeamGeometricStiffness:
    """磯部の公開付録に沿う、軸力と曲げ・ねじり連成の接線剛性。

    2点積分で Gᵀ S G を評価する。G は局所 y・z 方向の変位勾配と
    ねじり角の勾配を返す。S の断面力は、前ステップの弾性変位を現在の
    要素座標系で線形弾性則に代入して求める。

    Args:
        length: 参照配置での要素長 [m]。
        section: はりの断面と材料の物性。
    """

    def __init__(self, length, section):
        shape, strain, self._weights = _interpolation(length, _STRESS_POINTS, _STRESS_WEIGHTS)
        # theta_z = v'、theta_y = -w'。形状関数の微分を材料剛性と共用する。
        self._gradient = np.stack((shape[:, 5], -shape[:, 4], strain[:, 1]), axis=1)
        elastic_constants = section.young * np.array([section.area, section.iy, section.iz])
        self._section_effort = elastic_constants[None, :, None] * strain[:, [0, 2, 3], :]
        self._radius_squared = (section.iy + section.iz) / section.area

    def __call__(self, elastic):
        """前ステップの局所弾性変位 (12,) に対する幾何剛性 (12, 12) を返す。"""
        axial, moment_y, moment_z = (self._section_effort @ elastic).T
        stress_matrix = np.zeros((len(self._weights), 3, 3))
        stress_matrix[:, 0, 0] = stress_matrix[:, 1, 1] = axial
        stress_matrix[:, 2, 2] = self._radius_squared * axial
        # 局所 x 軸を長手方向とし、曲げモーメントごとの連成を対称に置く。
        stress_matrix[:, 0, 2] = stress_matrix[:, 2, 0] = -moment_y
        stress_matrix[:, 1, 2] = stress_matrix[:, 2, 1] = -moment_z
        return np.einsum('g,gki,gkl,glj->ij', self._weights, self._gradient,
                         stress_matrix, self._gradient)
