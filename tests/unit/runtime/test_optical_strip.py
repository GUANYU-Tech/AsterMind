"""Independent equatorial scan and region-intersection checks."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from astermind.builder.config.observation import GroundRegion, StripObservation
from astermind.builder.config.platform import OpticalCamera
from astermind.builder.orbit import WGS84_SEMI_MAJOR_AXIS_KM
from astermind.engine.optical_strip import collect_strip, intersects_region


class EquatorialPass:
    command_times = {}
    platforms = {"A": SimpleNamespace(body_radius_m=0.)}

    @staticmethod
    def pose(node, t):
        lon = np.radians(t * .06)
        radial = np.array([np.cos(lon), np.sin(lon), 0.])
        east = np.array([-np.sin(lon), np.cos(lon), 0.])
        return (WGS84_SEMI_MAJOR_AXIS_KM + 550)*radial, np.column_stack((east, [0, 0, -1], -radial))


class StripTests(TestCase):
    def setUp(self):
        self.region = GroundRegion(name="test", west_deg=-.1, east_deg=.1, south_deg=-.1, north_deg=.1)
        self.task = StripObservation(id="scan", satellite="A", camera="cam", ground_station="g",
                                     target=self.region, start_s=0, end_s=10, line_rate_hz=2)
        self.camera = OpticalCamera(id="cam")
        self.axis = np.array([0., 0., 1.])
        self.across = np.array([0., 1., 0.])

    def test_equatorial_length_width_timing_and_attitude(self):
        product, reason = collect_strip(EquatorialPass(), self.task, self.camera, self.axis, self.across)
        self.assertIsNone(reason)
        self.assertAlmostEqual(product["length_km"], WGS84_SEMI_MAJOR_AXIS_KM * np.radians(.6), places=7)
        geo = product["geometry"]
        lines = np.asarray(geo["left_center_right_lon_lat_deg"])
        times = np.array(geo["times_s"])
        np.testing.assert_allclose(lines[:, 1, 0], times * .06, atol=1e-10)
        np.testing.assert_allclose(lines[:, 1, 1], 0., atol=1e-10)
        np.testing.assert_allclose(lines[:, 0, 1], -lines[:, 2, 1], atol=1e-10)
        np.testing.assert_allclose(geo["widths_km"], 2*550*np.tan(np.radians(4)), rtol=.001)
        np.testing.assert_allclose(times[geo["scanline_indices"]], np.arange(.25, 10, .5))
        from scipy.spatial.transform import Rotation
        np.testing.assert_allclose(Rotation.from_quat(geo["body_to_itrs_xyzw"]).as_matrix()[-1],
                                   EquatorialPass.pose("A", 10)[1], atol=1e-12)
        self.assertEqual((product["width_pixels"], product["height_pixels"], product["bytes"]),
                         (1024, 20, 1024*20*3))

    def test_missed_region_sky_and_hull_do_not_produce_data(self):
        far = self.region.model_copy(update={"south_deg": 30., "north_deg": 31.})
        task = self.task.model_copy(update={"target": far})
        for model, t, forward, expected in [
            (EquatorialPass(), task, self.axis, "strip_misses_region"),
            (EquatorialPass(), self.task, -self.axis, "strip_off_earth"),
            (SimpleNamespace(pose=EquatorialPass.pose, command_times={},
                             platforms={"A": SimpleNamespace(body_radius_m=1.)}),
             self.task, self.axis, "body_occluded"),
        ]:
            self.assertEqual(collect_strip(model, t, self.camera, forward, self.across), (None, expected))

    def test_spacecraft_roll_moves_the_strip_to_a_different_region(self):
        from scipy.spatial.transform import Rotation
        roll = Rotation.from_euler("x", 15, degrees=True).as_matrix()

        def rolled_pose(node, t):
            position, basis = EquatorialPass.pose(node, t)
            return position, basis @ roll

        model = SimpleNamespace(platforms=EquatorialPass.platforms, command_times={}, pose=rolled_pose)
        self.assertEqual(collect_strip(model, self.task, self.camera, self.axis, self.across),
                         (None, "strip_misses_region"))
        northern = self.region.model_copy(update={"south_deg": 1., "north_deg": 2.})
        result, reason = collect_strip(model, self.task.model_copy(update={"target": northern}),
                                       self.camera, self.axis, self.across)
        self.assertIsNone(reason)
        lat = np.asarray(result["geometry"]["left_center_right_lon_lat_deg"])[:, 1, 1]
        self.assertTrue(np.all((lat > 1) & (lat < 2)))

    def test_swept_interior_and_antimeridian(self):
        lines = np.array([[[179.4, -1], [179.9, -1], [-179.6, -1]],
                          [[179.4,  1], [179.9,  1], [-179.6,  1]]])
        crossing = self.region.model_copy(update={"west_deg": 179.95, "east_deg": -179.95})
        self.assertTrue(intersects_region(lines, crossing))
        self.assertFalse(intersects_region(lines, self.region))

    def test_partial_last_line_is_sampled_inside_the_interval(self):
        task = self.task.model_copy(update={"end_s": 1.1})
        product, reason = collect_strip(EquatorialPass(), task, self.camera, self.axis, self.across)
        self.assertIsNone(reason)
        geo = product["geometry"]
        np.testing.assert_allclose(np.array(geo["times_s"])[geo["scanline_indices"]], [.25, .75, 1.05])
