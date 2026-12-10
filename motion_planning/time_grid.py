"""指定した時間刻みで、始点と終点を含む時刻列を作る。"""

from math import isclose

import numpy as np


DEFAULT_DT_S = 0.01


def make_time_grid(duration_s, dt_s=DEFAULT_DT_S):
    """動作時間を指定の刻みで区切り、動作の終点を含める。

    Args:
        duration_s: 0 秒から終点までの動作時間 [s]。
        dt_s: 時刻間の刻み [s]。既定値は 0.01 秒。

    Returns:
        0 秒から duration_s までの時刻列 [s]。割り切れない場合は最終区間が短くなる。

    Raises:
        ValueError: 動作時間または時間刻みが正の有限値でない。
    """
    duration = float(duration_s)
    if not np.isfinite(duration) or duration <= 0.:
        raise ValueError('動作時間は正の有限値にしてください。')
    try:
        dt = float(dt_s)
    except (TypeError, ValueError) as error:
        raise ValueError('dt_s は正の有限値にしてください。') from error
    if not np.isfinite(dt) or dt <= 0.:
        raise ValueError('dt_s は正の有限値にしてください。')
    intervals = duration / dt
    if not np.isfinite(intervals):
        raise ValueError('動作時間に対して dt_s が小さすぎます。')
    nearest = round(intervals)
    if nearest >= 1 and isclose(intervals, nearest, rel_tol=1e-12):
        return np.linspace(0., duration, nearest + 1)
    return np.append(np.arange(0., duration, dt), duration)
