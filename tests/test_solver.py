import unittest

import numpy as np
from numpy.testing import assert_allclose

from parallel_inverse_dynamics import Link, Model, inverse_dynamics


ZERO = np.zeros((3, 3))
ROTATE_X = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
ROTATE_Z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])


class InverseDynamicsTests(unittest.TestCase):
    def test_pendulum_with_external_force(self):
        model = Model([
            Link('base', -1, 0, (0, 0, 0), ZERO),
            Link('pendulum', 0, 2, (0.4, 0, 0), np.diag([0.1, 0.2, 0.3]),
                 joint='revolute', axis=(0, 1, 0)),
        ])
        load = np.zeros((2, 6))
        load[1, 1] = 0.5
        for method in ('sequential', 'parallel'):
            result = inverse_dynamics(model, [0.4], [1.1], [0.7], method=method,
                                      external_wrenches=load)
            expected = (0.2 + 2 * 0.4**2) * 0.7 - 2 * 9.81 * 0.4 * np.cos(0.4) - 0.5
            assert_allclose(result.tau, [expected], atol=1e-12)
            assert_allclose(result.base_wrench[1], expected, atol=1e-12)

    def test_prismatic_with_rotated_joint_and_offset(self):
        model = Model([
            Link('base', -1, 0, (0, 0, 0), ZERO),
            Link('slider', 0, 3, (0, 0, 0), ZERO, joint='prismatic', axis=(1, 0, 0),
                 rotation=ROTATE_Z, translation=(2, 0, 0), armature=0.5),
        ])
        result = inverse_dynamics(model, [0.8], [1], [4], gravity=(0, 0, 0))
        assert_allclose(result.tau, [14], atol=1e-12)
        assert_allclose(result.base_wrench, [0, 0, 24, 0, 12, 0], atol=1e-12)

    def test_branching_wrench_transport(self):
        model = Model([
            Link('left-tip', 1, 0, (0, 0, 0), ZERO, translation=(0, 1, 0)),
            Link('left', 3, 0, (0, 0, 0), ZERO, translation=(1, 0, 0)),
            Link('right-tip', 4, 0, (0, 0, 0), ZERO, translation=(0, 2, 0)),
            Link('root', -1, 0, (0, 0, 0), ZERO),
            Link('right', 3, 0, (0, 0, 0), ZERO, translation=(-1, 0, 0)),
        ])
        loads = np.zeros((5, 6))
        loads[[0, 2], 5] = [4, 6]
        result = inverse_dynamics(model, [], [], [], external_wrenches=loads)
        assert_allclose(result.base_wrench, [-16, -2, 0, 0, 0, -10], atol=1e-12)
        self.assertEqual(result.tau.shape, (0,))

    def test_floating_body(self):
        model = Model([Link('base', -1, 2.0, (0, 0, 0), np.diag([3, 4, 5]))])
        result = inverse_dynamics(model, [], [], [], base_rotation=ROTATE_X,
                                  base_velocity=(1, 2, 3, 4, 5, 6),
                                  base_acceleration=(2, 3, 4, 5, 6, 7), gravity=(0, 0, -10))
        # I alpha + omega x I omega; m (a_linear + omega x v_linear - g_body).
        assert_allclose(result.base_wrench, [12, 6, 22, 4, 44, 8], atol=1e-12)

    def test_batched_parallel_matches_sequential_and_single_state(self):
        rng = np.random.default_rng(821)
        parents = [-1, 0, 0, 0, 2, 2, 4, 6, 5, 7, 9, 7, 8, 10, 13, 14, 15, 12, 17]
        order = rng.permutation(len(parents))
        inverse_order = np.argsort(order)
        links = []
        for i in order:
            parent = -1 if parents[i] < 0 else int(inverse_order[parents[i]])
            joint = ('fixed', 'revolute', 'prismatic')[i % 3]
            matrix = rng.normal(size=(3, 3))
            inertia = matrix @ matrix.T
            links.append(Link(str(i), parent, 0.1 + rng.random(), rng.normal(size=3), inertia,
                              joint=joint, axis=rng.normal(size=3), translation=rng.normal(size=3),
                              rotation=ROTATE_Z if i % 2 else ROTATE_X))
        model = Model(links)
        q, qd, qdd = rng.normal(size=(3, 2, 5, model.ndof))
        loads = rng.normal(size=(2, 5, model.nlinks, 6))
        base_v = rng.normal(size=(2, 1, 6))
        base_a = rng.normal(size=(6,))
        kwargs = dict(external_wrenches=loads, base_rotation=ROTATE_X,
                      base_velocity=base_v, base_acceleration=base_a)
        sequential = inverse_dynamics(model, q, qd, qdd, method='sequential', **kwargs)
        for workers in (1, 3):
            parallel = inverse_dynamics(model, q, qd, qdd, workers=workers, **kwargs)
            assert_allclose(parallel.tau, sequential.tau, rtol=1e-12, atol=1e-11)
            assert_allclose(parallel.base_wrench, sequential.base_wrench, rtol=1e-12, atol=1e-11)
        single = inverse_dynamics(model, q[1, 3], qd[1, 3], qdd[1, 3],
                                  external_wrenches=loads[1, 3], base_rotation=ROTATE_X,
                                  base_velocity=base_v[1, 0], base_acceleration=base_a)
        assert_allclose(single.base_wrench, sequential.base_wrench[1, 3], atol=1e-11)

    def test_validation_and_empty_batch(self):
        root = Link('root', -1, 1, (0, 0, 0), ZERO)
        orphan = Link('orphan', 1, 1, (0, 0, 0), ZERO)
        with self.assertRaisesRegex(ValueError, 'acyclic'):
            Model([root, orphan])
        model = Model([root])
        with self.assertRaisesRegex(ValueError, 'same shape'):
            inverse_dynamics(model, [], [[]], [])
        with self.assertRaisesRegex(ValueError, 'proper rotations'):
            inverse_dynamics(model, [], [], [], base_rotation=ZERO)
        state = np.empty((0, 0))
        result = inverse_dynamics(model, state, state, state, workers=3)
        self.assertEqual(result.tau.shape, (0, 0))
        self.assertEqual(result.base_wrench.shape, (0, 6))


if __name__ == '__main__':
    unittest.main()
