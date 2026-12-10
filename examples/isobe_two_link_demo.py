"""磯部・加藤の増分式を用いた2リンク柔軟機構の実行例。"""

import argparse

import numpy as np

from parallel_inverse_dynamics.fem import (
    BeamElement, BeamSection, BeamTrajectoryAssembly, revolute_nodal_jacobian, solve_isobe_trajectory,
)

from parallel_inverse_dynamics.motion_planning import DEFAULT_DT_S, make_time_grid


def demo(dt_s=DEFAULT_DT_S):
    """2リンクの目標運動を弾性あり・なしで解く。

    Args:
        dt_s: 軌道と Newmark 積分の時間刻み [s]。

    Returns:
        時刻列、弾性自由度の基底、柔軟条件の結果、剛体条件の結果。
    """
    l1, l2 = 0.40, 0.28
    reference = np.array([[0, 0, 0], [l1, 0, 0], [l1, 0, 0], [l1 + l2, 0, 0]])
    # Example sections with different in-plane bending stiffnesses.
    first = BeamSection(2700., 1.2e-4, 3.6e-9, 4.e-10, 1.4e-9, 69.e9, 26.e9)
    second = BeamSection(2700., 8.e-5, 1.6e-9, 1.5e-10, 5.e-10, 69.e9, 26.e9)
    elements = [BeamElement(0, 1, first), BeamElement(2, 3, second)]
    assembly = BeamTrajectoryAssembly(reference, elements, nodal_mass=[0., 0., 0.08, 0.04],
                                      rayleigh=((0.2, 0.00015), (0.25, 0.00025)))

    time = make_time_grid(2., dt_s)
    s = time / time[-1]
    # Zero velocity, acceleration and jerk at both endpoints reduce ringing
    # when Newmark reconstructs derivatives from prescribed samples.
    blend = 35*s**4 - 84*s**5 + 70*s**6 - 20*s**7
    q1 = 0.8 * blend
    q12 = q1 - 1.0 * blend
    elbow = l1 * np.column_stack((np.cos(q1), np.sin(q1)))
    tip = elbow + l2 * np.column_stack((np.cos(q12), np.sin(q12)))
    motion = np.zeros((len(time), 4, 6))
    motion[:, 1, :2] = motion[:, 2, :2] = elbow - reference[1, :2]
    motion[:, 3, :2] = tip - reference[3, :2]
    motion[:, :2, 5] = q1[:, None]
    motion[:, 2:, 5] = q12[:, None]

    # Root pose is prescribed; the two sides of the elbow share elastic
    # translation and rotation while retaining distinct prescribed angles.
    basis = np.zeros((24, 12))
    basis[6:12, :6] = basis[12:18, :6] = np.eye(6)
    basis[18:, 6:] = np.eye(6)
    influences = [[1, 0], [1, 0], [1, 1], [1, 1]]

    def jacobian(total):
        return revolute_nodal_jacobian(reference + total[..., :3], (0, 2),
                                      ((0, 0, 1), (0, 0, 1)), influences)

    flexible = solve_isobe_trajectory(time, motion, assembly, jacobian, elastic_basis=basis, gravity=(0, 0, 0))
    rigid = solve_isobe_trajectory(time, motion, assembly, jacobian, fixed_dofs=range(24), gravity=(0, 0, 0))
    return time, basis, flexible, rigid


def main():
    """先端たわみ、トルク差、増分型運動方程式の残差を表示する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dt-s', type=float, default=DEFAULT_DT_S, help='時間刻み [秒]')
    args = parser.parse_args()
    try:
        time, basis, flexible, rigid = demo(args.dt_s)
    except ValueError as error:
        parser.error(str(error))
    deflection = np.linalg.norm(flexible.elastic_displacement[:, 3, :3], axis=-1)
    torque_difference = np.max(np.abs(flexible.tau - rigid.tau), axis=0)
    residual = flexible.balance_residual.reshape(len(time), -1) @ basis
    print(f'Maximum tip elastic displacement: {1000 * deflection.max():.6g} mm')
    print('Maximum flexible/rigid torque differences [N m]:', torque_difference)
    print(f'Maximum projected equation (15) residual: {np.max(np.abs(residual)):.3g}')


if __name__ == '__main__':
    main()
