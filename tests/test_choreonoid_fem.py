import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from parallel_inverse_dynamics import from_choreonoid_body, inverse_dynamics
from parallel_inverse_dynamics.fem import BeamSection, BodyBeam, ChoreonoidFEM, FEMModel

try:
    from cnoid import Body
except ImportError:
    Body = None


def _write_branch(path):
    def link(name, parent=None, offset=(0., 0., 0.), axis=None, joint_id=None, mass=0., com=(0., 0., 0.)):
        item = dict(name=name, joint_type='fixed', translation=offset, mass=mass,
                    center_of_mass=com, inertia=(mass * np.diag((0.02, 0.025, 0.03))).ravel().tolist())
        if parent is not None:
            item['parent'] = parent
        if joint_id is not None:
            item.update(joint_type='revolute', joint_axis=axis, joint_id=joint_id)
        return item

    links = [link('Base'),
             link('Upper', 'Base', axis=(0., 1., 0.), joint_id=0, mass=1., com=(0.4, 0., 0.)),
             link('Left', 'Upper', (1., 0.15, 0.), (0., 1., 0.), 1, mass=0.3, com=(0.15, 0., 0.)),
             link('Right', 'Upper', (0.45, -0.2, 0.), (1., 0., 0.), 2, mass=0.25, com=(0.1, 0., 0.)),
             link('LeftTip', 'Left', (0.3, 0., 0.), mass=0.5, com=(0.08, 0., 0.)),
             link('RightTip', 'Right', (0.24, 0., 0.))]
    path.write_text(json.dumps(dict(format='ChoreonoidBody', format_version=2.0, angle_unit='degree',
                                    name='Branch benchmark', root_link='Base', links=links)), encoding='utf-8')


@unittest.skipIf(Body is None, 'Choreonoid Python bindings are unavailable')
class ChoreonoidFEMTests(unittest.TestCase):
    def test_rigid_solvers_agree_with_choreonoid_on_a_branched_body(self):
        with tempfile.TemporaryDirectory() as directory:
            body_path = Path(directory) / 'branch.body'
            _write_branch(body_path)
            body = Body.BodyLoader().load(str(body_path))
            model = from_choreonoid_body(body)

        rng = np.random.default_rng(31)
        q, qd, qdd = rng.normal(size=(3, 31, model.ndof))
        gravity = np.array([0., 0., -9.81])
        joints = [body.link(name) for name in model.joint_names]
        torques, wrenches = [], []
        body.rootLink.dv = -gravity
        for angles, rates, accelerations in zip(q, qd, qdd):
            for joint, angle, rate, acceleration in zip(joints, angles, rates, accelerations):
                joint.q, joint.dq, joint.ddq = angle, rate, acceleration
            body.calcForwardKinematics(True, True)
            force, moment = np.asarray(body.calcInverseDynamics()).reshape(2, 3)
            wrenches.append(np.r_[moment, force])
            torques.append([joint.u for joint in joints])

        for result in (inverse_dynamics(model, q, qd, qdd, workers=3), FEMModel(model).inverse_dynamics(q, qd, qdd)):
            assert_allclose(result.tau, torques, atol=1e-11)
            assert_allclose(result.base_wrench, wrenches, atol=1e-11)

    def test_a_branched_body_uses_one_assembly_and_transports_offset_mounts(self):
        section = BeamSection(7800., 1.e-4, 2.e-9, 1.e-9, 1.e-9, 200.e9, 79.e9)
        with tempfile.TemporaryDirectory() as directory:
            body_path = Path(directory) / 'branch.body'
            _write_branch(body_path)
            with self.assertRaisesRegex(ValueError, 'tip is ambiguous'):
                ChoreonoidFEM.load(body_path, {'Upper': BodyBeam(section)})
            model = ChoreonoidFEM.load(body_path, {
                'Upper': BodyBeam(section, tip=(1., 0., 0.)),
                'Left': BodyBeam(section),
                'Right': BodyBeam(section, end_link='RightTip'),
            })
        self.assertEqual(len(model.beam_segments), 4)  # Interior right mount splits Upper.
        assert_allclose(list(model.beam_lengths.values()), [1., 0.3, 0.24])
        time = np.linspace(0., 0.2, 17)
        q = np.zeros((len(time), 3))
        qd, qdd = q.copy(), q.copy()
        result = model.compare(time, q, qd, qdd, static_initial=True)
        mass_per_length = section.density * section.area
        expected_upper = -9.81 * (mass_per_length * (0.5 + 0.3*1.15 + 0.24*0.57) + 0.5*1.38)
        expected_left = -9.81 * (mass_per_length * 0.3*0.15 + 0.5*0.38)
        assert_allclose(result.rigid.tau[0], [expected_upper, expected_left, 0.], atol=1e-12)
        self.assertGreater(np.max(np.abs(result.flexible.elastic_displacement)), 1e-4)

        q[:, 0] = 0.5 * time**2
        qd[:, 0] = time
        qdd[:, 0] = 1.
        dynamic = model.compare(time, q, qd, qdd, static_initial=True)
        displacement = dynamic.flexible.elastic_displacement.reshape(len(time), -1)
        residual = dynamic.flexible.balance_residual.reshape(len(time), -1)
        for pose, value, balance in zip(dynamic.nominal_node_positions, displacement, residual):
            space = model._basis(pose)
            assert_allclose(space @ np.linalg.lstsq(space, value, rcond=None)[0], value, atol=1e-11)
            assert_allclose(balance @ space, 0., atol=1e-8)


if __name__ == '__main__':
    unittest.main()
