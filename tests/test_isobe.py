import unittest

import numpy as np
from numpy.testing import assert_allclose

from parallel_inverse_dynamics.fem import (
    BeamElement, BeamSection, BeamTrajectoryAssembly, IsobeAssembly, assemble_beams,
    revolute_nodal_jacobian, solve_isobe_trajectory,
)
from parallel_inverse_dynamics.fem.isobe_demo import demo


SECTION = BeamSection(7800., 1e-4, 2e-9, 1e-9, 1e-9, 200e9, 79e9)


class IsobeTests(unittest.TestCase):
    def test_manufactured_solution_with_nonuniform_steps_and_varying_assembly(self):
        t = np.array([0., .03, .08, .11, .18, .23, .39])
        motion = np.zeros((len(t), 1, 6))
        motion[:, 0, 0] = 0.3 * t**2
        u = 0.2 * t**2 + 0.1 * t + 0.01
        v = 0.4 * t + 0.1
        node_selector = np.eye(6)[0].reshape(1, 6, 1)
        loads = np.zeros_like(motion)
        mass = 2. + t
        stiffness = 17. + t
        damping = 1.2 + 0.3*t
        loads[:, 0, 0] = mass + damping*v + stiffness*u

        def assemble(step):
            i = step.index
            previous_internal = stiffness[i] * step.previous_elastic.ravel()
            return IsobeAssembly(mass[i]*np.eye(6), stiffness[i]*np.eye(6),
                                 damping[i]*np.eye(6), previous_internal)

        result = solve_isobe_trajectory(
            t, motion, assemble, node_selector, fixed_dofs=range(1, 6), external_loads=loads,
            gravity=(0, 0, 0), initial_motion_acceleration=[[0.6, 0, 0, 0, 0, 0]],
            initial_elastic_displacement=[[u[0], 0, 0, 0, 0, 0]],
            initial_elastic_velocity=[[v[0], 0, 0, 0, 0, 0]],
        )
        assert_allclose(result.elastic_displacement[:, 0, 0], u, atol=2e-13)
        assert_allclose(result.elastic_velocity[:, 0, 0], v, atol=2e-13)
        assert_allclose(result.displacement[:, 0, 0], motion[:, 0, 0] + u, atol=2e-13)
        assert_allclose(result.motion_acceleration[:, 0, 0], 0.6, atol=2e-12)
        assert_allclose(result.acceleration[:, 0, 0], 1., atol=2e-12)
        assert_allclose(result.inertial_nodal_forces[:, 0, 0], mass, atol=2e-12)
        assert_allclose(result.nodal_force_increments[:, 0, 0], np.diff(mass), atol=2e-12)
        assert_allclose(result.tau[:, 0], -damping*v - stiffness*u, atol=2e-12)
        assert_allclose(result.balance_residual, 0., atol=2e-12)

    def test_cantilever_static_deflection_and_required_torque(self):
        l, f = 0.8, 10.
        positions = np.array([[0, 0, 0], [l, 0, 0]])
        elements = [BeamElement(0, 1, SECTION)]
        assembly = BeamTrajectoryAssembly(positions, elements)
        _, stiffness = assemble_beams(positions, elements)
        load = np.zeros((2, 6))
        load[1, 1] = f
        initial = np.zeros(12)
        initial[6:] = np.linalg.solve(stiffness[6:, 6:], load.ravel()[6:])
        jac = revolute_nodal_jacobian(positions, [0], [[0, 0, 1]], [[1], [1]])
        result = solve_isobe_trajectory([0., .01, .03], np.zeros((3, 2, 6)), assembly, jac, fixed_dofs=range(6),
                                        gravity=(0, 0, 0), external_loads=load,
                                        initial_elastic_displacement=initial.reshape(2, 6))
        expected = f*l**3/(3*SECTION.young*SECTION.iz)
        assert_allclose(result.elastic_displacement[:, 1, 1], expected, atol=1e-12)
        assert_allclose(result.tau, np.full((3, 1), -f*l), atol=1e-9)
        assert_allclose(result.balance_residual[:, 1], 0., atol=5e-10)

    def test_gravity_in_flat_trajectory_and_known_load_sign(self):
        length = 0.8
        positions = np.array([[0, 0, 0], [length, 0, 0]])
        assembly = BeamTrajectoryAssembly(positions, [BeamElement(0, 1, SECTION)])
        jac = revolute_nodal_jacobian(positions, [0], [[0, 1, 0]], [[1], [1]])
        load = np.zeros((2, 6))
        load[1, 2] = 2.
        result = solve_isobe_trajectory([0., .01], np.zeros((2, 2, 6)), assembly, jac,
                                        fixed_dofs=range(12), external_loads=load)
        weight = SECTION.density * SECTION.area * length * 9.81
        assert_allclose(result.tau, np.full((2, 1), -weight * length / 2 + 2 * length), atol=1e-12)
        assert_allclose(result.nodal_force_increments, 0., atol=1e-12)

    def test_two_link_motion_couples_elastic_joint_and_changes_torque(self):
        t, basis, flexible, rigid = demo(samples=181)
        assert_allclose(flexible.elastic_displacement[:, 1], flexible.elastic_displacement[:, 2], atol=1e-13)
        assert_allclose(flexible.elastic_displacement[:, 0], 0., atol=1e-13)
        assert_allclose(rigid.elastic_displacement, 0., atol=1e-13)
        assert_allclose(flexible.balance_residual.reshape(len(t), -1) @ basis, 0., atol=1e-8)
        self.assertGreater(np.max(np.abs(flexible.elastic_displacement[:, 3, 1])), 1e-4)
        self.assertGreater(np.max(np.abs(flexible.tau - rigid.tau)), 1e-4)

if __name__ == '__main__':
    unittest.main()
