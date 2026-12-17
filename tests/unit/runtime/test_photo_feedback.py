"""Regression checks for the optional Basilisk photography path."""
from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np


@skipUnless(find_spec("Basilisk") and find_spec("scipy"), "requires attitude extra")
class PhotoFeedbackTests(TestCase):
    def setUp(self):
        from astermind.engine.state.photo_feedback import Servo, replay
        from scipy.spatial.transform import Rotation
        self.R = Rotation
        self.replay = replay
        self.servo = Servo((12., 10., 8.), 15., .2, 1.8, 4.2, .35, 4., .02, .005, 2.)

    def trajectory(self, angle, step=.2, spin=-.0011):
        rotation = self.R.from_euler('x', angle, degrees=True)
        return self.replay(replace(self.servo, step_s=step), self.R.identity(),
                           [0, spin, 0], rotation, [0, spin, 0], 91.)

    def test_equilibrium_and_dynamics(self):
        steady = self.trajectory(0, spin=0.)
        np.testing.assert_allclose(steady.torque, 0, atol=1e-12)
        h = self.trajectory(30, spin=0.)
        self.assertAlmostEqual(h.error_deg[0], 30.)
        self.assertGreater(h.torque[0, 0], 0.)
        self.assertLess(h.torque[:, 0].min(), 0.)
        # Principal-axis motion: the previous tick's torque determines delta omega.
        np.testing.assert_allclose(np.diff(h.omega[:, 0]), h.torque[:-1, 0] * .2 / 12., atol=1e-10)
        self.assertLess(h.error_deg[-1], 1e-4)

    def test_exposure_and_limits(self):
        h = self.trajectory(30)
        self.assertIsNone(h.verify(90., 90.01))
        self.assertEqual(h.verify(4., 4.01), "pointing_error")
        for field, failure in [("torque_limit_nm", "torque_limit"), ("max_rate_deg_s", "slew_rate")]:
            low = replace(h, servo=replace(h.servo, **{field: .01}))
            self.assertEqual(low.verify(90., 90.01), failure)
        with self.assertRaises(ValueError):
            h.verify(90., 92.)
        with self.assertRaises(ValueError):
            h.verify(90., 90.)
        # Violations inside an exposure cannot be hidden by good endpoints.
        err = h.error_deg.copy()
        err[-3] = 1.
        self.assertEqual(replace(h, error_deg=err).verify(90., 91.), "pointing_error")

    def test_second_maneuver_uses_previous_state(self):
        h = self.trajectory(16, spin=0.)
        second = self.replay(self.servo, h.body[-1], h.omega[-1],
                             self.R.from_euler("x", -14, degrees=True), np.zeros(3), 91.)
        self.assertAlmostEqual(second.error_deg[0], 30, places=3)
        np.testing.assert_allclose(second.omega[0], h.omega[-1], atol=1e-10)
        self.assertIsNone(second.verify(90., 91.))

    def test_halving_step(self):
        a, b = self.trajectory(30), self.trajectory(30, step=.1)
        self.assertIsNone(b.verify(90., 90.2))
        self.assertLess(np.degrees((a.body[-1].inv() * b.body[-1]).magnitude()), .008)
        self.assertLess(abs(a.torque[0, 0] - b.torque[0, 0]), 1e-10)

    def test_actual_body_history_roundtrip(self):
        from types import SimpleNamespace
        from astermind.engine.state.pointing import PointingModel

        h = self.trajectory(30)
        orbit = self.R.from_rotvec(h.time[:, None] * np.array([0., -.0011, 0.]))
        seq = h.as_attitude(orbit)
        node = SimpleNamespace(model_copy=lambda update: SimpleNamespace(**update))
        model = SimpleNamespace(relative={}, command_times={}, platforms={"s":node},
                                attitude_versions={}, sequence_samples=lambda a: a.samples)
        PointingModel.set_sequence(model, "s", seq)
        actual = orbit * model.relative["s"](h.time)
        np.testing.assert_allclose(actual.as_matrix(), h.body.as_matrix(), atol=1e-12)
        self.assertEqual(model.attitude_versions["s"], 1)
        with self.assertRaises(ValueError):
            h.as_attitude(orbit[:-1])

    def test_bad_parameters(self):
        with self.assertRaises(ValueError):
            replace(self.servo, inertia_kg_m2=(20, 1, 1))
        with self.assertRaises(ValueError):
            replace(self.servo, step_s=0)

    def test_longitude_precision_and_antimeridian(self):
        from astermind.engine.photo_coverage import Area

        area = Area.__new__(Area)
        area.lon = -89.5
        x = np.array([-89.069497, -89.06949699999997])
        np.testing.assert_array_equal(area.unwrap(x, np.zeros(2))[0], x)
        area.lon = 179.
        np.testing.assert_allclose(area.unwrap(np.array([-179., 178.]), np.zeros(2))[0],
                                   [181., 178.])
