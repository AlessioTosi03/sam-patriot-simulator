import unittest

import numpy as np

from patriot.sim.guidance import compute_los


class TestGuidance(unittest.TestCase):

    def test_los_computation_basic(self):
        """Verifies collinear closing kinematics (range, unit vector, closing speed, zero LOS rate)."""
        target_state = np.array([1000.0, 0.0, 0.0, -200.0, 0.0, 0.0])
        missile_state = np.array([0.0, 0.0, 0.0, 500.0, 0.0, 0.0])

        los = compute_los(target_state, missile_state)

        self.assertAlmostEqual(los.range, 1000.0)
        np.testing.assert_allclose(los.u_r, np.array([1.0, 0.0, 0.0]), atol=1e-5)
        np.testing.assert_allclose(los.v_rel, np.array([-700.0, 0.0, 0.0]), atol=1e-5)
        self.assertAlmostEqual(los.v_closing, 700.0)
        np.testing.assert_allclose(los.omega_los, np.zeros(3), atol=1e-5)

    def test_los_angular_rate(self):
        """Verifies non-zero cross-line angular rate calculation."""
        target_state = np.array([1000.0, 0.0, 0.0, 0.0, 200.0, 0.0])
        missile_state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        los = compute_los(target_state, missile_state)

        expected_omega = np.array([0.0, 0.0, 0.2])
        np.testing.assert_allclose(los.omega_los, expected_omega, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
