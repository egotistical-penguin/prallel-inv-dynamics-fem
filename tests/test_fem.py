import unittest

import numpy as np
from numpy.testing import assert_allclose

from parallel_inverse_dynamics import Link, Model, inverse_dynamics
from parallel_inverse_dynamics.fem import (
    BeamElement, BeamLink, BeamSection, FEMModel, assemble_beams, beam_matrices,
    newmark_acceleration, project_nodal_effort, solve_flexible,
)


SECTION = BeamSection(7800., 1.e-4, 2.e-9, 1.e-9, 1.e-9, 200.e9, 79.e9)
ZERO = np.zeros((3, 3))


class BeamElementTests(unittest.TestCase):
    def test_bending_stiffness_and_rigid_energy(self):
        length = 0.8
        mass, stiffness = beam_matrices(length, SECTION)
        l = length
        indices = [1, 5, 7, 11]
        expected = SECTION.young * SECTION.iz / l**3 * np.array([
            [12, 6*l, -12, 6*l], [6*l, 4*l*l, -6*l, 2*l*l],
            [-12, -6*l, 12, -6*l], [6*l, 2*l*l, -6*l, 4*l*l],
        ])
        assert_allclose(stiffness[np.ix_(indices, indices)], expected, atol=1e-11)
        assert_allclose(mass, mass.T, atol=1e-14)
        self.assertGreater(np.linalg.eigvalsh(mass).min(), 0.)
        rigid_rotation = np.array([0, 0, 0, 0, 0, 1, 0, l, 0, 0, 0, 1])
        assert_allclose(stiffness @ rigid_rotation, 0., atol=2e-11)
        expected_inertia = SECTION.density * (SECTION.area*l**3/3 + SECTION.iz*l)
        assert_allclose(rigid_rotation @ mass @ rigid_rotation, expected_inertia, atol=1e-14)

    def test_rotated_cantilever_and_support_reaction(self):
        length, tip_force = 0.8, 10.
        mass, stiffness = assemble_beams([[0., 0., 0.], [0., length, 0.]],
                                        [BeamElement(0, 1, SECTION, (0., 0., 1.))])
        tip = np.array([[0., 0., 0., 0., 0., 0.], [0., 0., tip_force, 0., 0., 0.]])
        initial = np.zeros(12)
        initial[6:] = np.linalg.solve(stiffness[6:, 6:], tip.ravel()[6:])
        result = solve_flexible(mass, stiffness, [0., 0.01, 0.03], np.zeros((3, 2, 6)),
                                fixed_dofs=range(6), initial_displacement=initial.reshape(2, 6),
                                nodal_load=tip, gravity=(0., 0., 0.))
        expected = tip_force * length**3 / (3 * SECTION.young * SECTION.iz)
        assert_allclose(result.displacement[:, 1, 2], expected, atol=1e-12)
        assert_allclose(result.nodal_residual[:, 1], 0., atol=1e-9)
        assert_allclose(result.nodal_residual[:, 0, 2], -tip_force, atol=1e-9)
        jacobian = np.zeros((2, 6, 1))
        jacobian[0, 3, 0] = 1.
        assert_allclose(project_nodal_effort(result.nodal_residual, jacobian),
                        np.full((3, 1), -tip_force * length), atol=1e-9)

    def test_prescribed_acceleration_drives_elastic_response(self):
        mass, stiffness = assemble_beams([[0, 0, 0], [0.8, 0, 0]], [BeamElement(0, 1, SECTION)])
        time = np.linspace(0., 0.1, 301)
        drive = np.zeros((len(time), 2, 6))
        drive[..., 2] = 5. * np.sin(40. * time[:, None])
        result = solve_flexible(mass, stiffness, time, drive, fixed_dofs=range(6),
                                gravity=(0., 0., 0.), rayleigh=(0.15, 0.0001))
        self.assertGreater(np.max(np.abs(result.displacement[:, 1, 2])), 1e-4)
        self.assertGreater(np.max(np.abs(result.nodal_residual[:, 0, 2])), 0.5)
        assert_allclose(result.nodal_residual[:, 1], 0., atol=1e-9)

    def test_newmark_kinematics_and_undamped_oscillator(self):
        dt, v0, a0, a1 = 0.2, 3., 4., -1.
        increment = dt*v0 + dt**2*(a0 + a1)/4
        assert_allclose(newmark_acceleration(increment, v0, a0, dt), a1)
        t = np.linspace(0., 2., 2001)
        initial = np.array([[1., 0., 0., 0., 0., 0.]])
        response = solve_flexible(np.eye(6), 4 * np.eye(6), t, np.zeros((len(t), 1, 6)),
                                  initial_displacement=initial, gravity=(0., 0., 0.))
        u, v = response.displacement[:, 0, 0], response.velocity[:, 0, 0]
        assert_allclose(u, np.cos(2*t), atol=2.e-6)
        assert_allclose(2*u*u + v*v/2, 2., atol=2.e-11)


class FEMInverseTests(unittest.TestCase):
    def test_static_bar_nodal_wrenches_and_torque(self):
        model = Model([Link('rod', -1, 0., (0, 0, 0), ZERO, joint='revolute', axis=(0, 1, 0))])
        result = FEMModel(model, {'rod': BeamLink(1., SECTION)}).inverse_dynamics([0.], [0.], [0.])
        mass = SECTION.density * SECTION.area
        assert_allclose(result.tau, [-mass * 9.81/2], atol=1e-12)
        assert_allclose(result.beam_nodal_forces[0, :, 2], [mass * 9.81/2] * 2, atol=1e-12)
        assert_allclose(result.beam_nodal_forces[0, :, 4], [-mass * 9.81/12, mass * 9.81/12], atol=1e-12)

    def test_branched_floating_base_with_prismatic_joint_and_external_loads(self):
        model = Model([
            Link('slide', 2, 1., (0.3, 0, 0.1), np.diag([.1, .2, .3]), joint='prismatic',
                 axis=(1, 0, 0), translation=(0.2, 0.3, -1), armature=0.12),
            Link('hinge', 2, 2., (0.3, 0.4, 0), np.diag([.2, .3, .4]), joint='revolute',
                 axis=(1, 2, 0), rotation=((0, -1, 0), (1, 0, 0), (0, 0, 1))),
            Link('base', -1, 4., (0, 0.2, 0), np.diag([1., 2., 3.]), translation=(0, 0, 0.3)),
            Link('tip', 1, 0.3, (0, 0.2, 0.1), ZERO, joint='prismatic', axis=(0, 2, 1)),
        ])
        rng = np.random.default_rng(7)
        states = rng.normal(size=(3, 2, 9, model.ndof))
        kwargs = dict(base_velocity=rng.normal(size=(2, 1, 6)), base_acceleration=rng.normal(size=(9, 6)),
                      base_rotation=[[1, 0, 0], [0, 0, -1], [0, 1, 0]],
                      external_wrenches=rng.normal(size=(9, model.nlinks, 6)))
        fem = FEMModel(model).inverse_dynamics(*states, base_position=(1, 2, 3), **kwargs)
        rnea = inverse_dynamics(model, *states, method='sequential', **kwargs)
        assert_allclose(fem.tau, rnea.tau, atol=1e-11)
        assert_allclose(fem.base_wrench, rnea.base_wrench, atol=1e-11)

if __name__ == '__main__':
    unittest.main()
