"""節点力を P・T・L の順に変換し、Body の関節駆動力を求める。"""

import numpy as np

from ..rigid_dynamics.rigid_inverse_dynamics import _matvec, _transpose


def project_ltp_effort(model, owners, positions, rotation, wrenches):
    """節点力・モーメントをリンクの木構造に沿って関節軸へ換算する。

    Args:
        model: リンクの親子関係と、局所座標系での関節軸を持つ Model。
        owners: 各節点を持つリンクの番号。
        positions: 世界座標系の節点位置 (time, nodes, 3) [m]。
            各時刻の先頭 nlinks 点はリンク原点。
        rotation: リンク局所座標系から世界座標系への回転 (time, links, 3, 3)。
        wrenches: 世界座標系の節点力・モーメント (time, nodes, 6) [N, N·m]。

    Returns:
        model.joint_names 順の駆動力 (time, joints)。回転は N·m、直動は N。
    """
    links = positions[:, :model.nlinks]
    forces, moments = wrenches[..., :3], wrenches[..., 3:]
    descendants_first = tuple(reversed(model._order[1:]))

    # P。各リンクが持つ節点のレンチを原点へ集約し、力は子孫分も足す。
    subtree_force = np.zeros_like(links)
    origin_moment = np.zeros_like(links)
    owners_at_each_time = (slice(None), owners)
    np.add.at(subtree_force, owners_at_each_time, forces)
    np.add.at(origin_moment, owners_at_each_time,
              moments + np.cross(positions - links[:, owners], forces))
    for child in descendants_first:
        subtree_force[:, model._parents[child]] += subtree_force[:, child]

    # T。合力とリンク原点まわりのモーメントをリンク座標系へ変換する。
    to_link = _transpose(rotation)
    force = _matvec(to_link, subtree_force)
    moment = _matvec(to_link, origin_moment)

    # L。子のモーメントを親の軸へ回し、取付位置までの力の腕を加える。
    for child in descendants_first:
        parent = model._parents[child]
        to_parent = to_link[:, parent] @ rotation[:, child]
        lever = _matvec(to_link[:, parent], links[:, child] - links[:, parent])
        moment[:, parent] += (_matvec(to_parent, moment[:, child])
                              + np.cross(lever, _matvec(to_parent, force[:, child])))

    joints = model._joints
    axes = model._motion[joints]
    return (np.einsum('tji,ji->tj', moment[:, joints], axes[:, :3])
            + np.einsum('tji,ji->tj', force[:, joints], axes[:, 3:]))
