"""Regress the complete zero-Cell optical pass through the workbench API implementation."""

import base64
import copy
import hashlib
import io
import unittest
from importlib.util import find_spec

import numpy as np
from astermind.builder.config.platform import Attitude, OpticalCamera


class DetectorTests(unittest.TestCase):
    def test_transfer_uses_declared_endpoints_for_custom_platforms(self):
        from types import SimpleNamespace
        from astermind.builder.config.resources import NetworkEndpoint
        from astermind.engine.observation import ObservationRuntime

        endpoints = {
            name: NetworkEndpoint(
                id=name, satellite="sat", kind="terminal", device_id=local, external_access=True
            )
            for name, local in [("Ku.17", "radio"), ("OISL.1", "laser")]
        }
        runtime = ObservationRuntime(SimpleNamespace(topology=SimpleNamespace(devices=endpoints)))
        self.assertEqual(runtime.terminal("sat", "radio"), "Ku.17")
        with self.assertRaisesRegex(ValueError, "select"):
            runtime.terminal("sat", None)
        endpoints.pop("OISL.1")
        self.assertEqual(runtime.terminal("sat", None), "Ku.17")
        self.assertIsNone(runtime.terminal("other", None))

    def test_head_transports_image_roll_through_a_quarter_turn(self):
        from astermind.engine.observation import detector_axes
        from astermind.engine.state.pointing import head_axis_body

        camera = OpticalCamera(
            id="camera", mount={"axis": (0, 0, 1)}, gimbal={"elevation_pole_body": (0, 1, 0)}
        )
        angles = [(89, 0), (90, 0), (91, 0), (90, 25)]
        forward, right, up = detector_axes(camera, angles)
        np.testing.assert_allclose(forward, head_axis_body(camera, angles), atol=1e-12)
        np.testing.assert_allclose(right[1], [0, 0, -1], atol=1e-12)
        np.testing.assert_allclose(np.cross(right, up), forward, atol=1e-12)
        self.assertGreater(np.dot(right[0], right[2]), 0.999)

    def test_sequence_requires_unit_quaternions_and_increasing_time(self):
        for times, end in [([0, 0], [0, 0, 0, 1]), ([0, 1], [0, 0, 0, 2])]:
            with self.subTest(times=times, end=end), self.assertRaises(ValueError):
                Attitude(
                    mode="sequence",
                    samples=[dict(time_s=t, quaternion_xyzw=q) for t, q in zip(times, [[0, 0, 0, 1], end])],
                )


@unittest.skipUnless(
    find_spec("Basilisk") and find_spec("PIL"), "requires the attitude visualization extra"
)
class ObservationPassTests(unittest.TestCase):
    def test_late_receipt_fails_even_when_the_original_reaches_ground(self):
        from viz.observation_lab import simulate
        task = dict(id="late", satellite="SW-EO-01", camera="PAN-1", ground_station="Shanghai-RX",
                    capture_s=100, delivery_deadline_s=101, yaw_pitch_roll_deg=[0,0,0])
        row = simulate(dict(fixed_photo=task))["observation"]
        self.assertEqual(row["status"], "failed")
        self.assertIn("received_late", [e["stage"] for e in row["events"]])
        self.assertIn("delivery_deadline_missed", [e.get("reason") for e in row["events"]])
        self.assertIn("image_unlocked", [e["stage"] for e in row["events"]])

    def test_contiguous_pointing_local_crop_then_remote_result(self):
        from viz.observation_lab import COMPUTE_ID, simulate
        from scipy.spatial.transform import Rotation

        a = dict(id="crop-a", satellite="SW-EO-01", camera="PAN-1", ground_station="Shanghai-RX",
                 capture_s=100, yaw_pitch_roll_deg=[0,0,15], processing="crop")
        b = dict(a, id="compute-b", capture_s=112, yaw_pitch_roll_deg=[0,0,25],
                 processing="remote", compute_satellite=COMPUTE_ID)
        run = simulate(dict(fixed_photo=a, next_photo=b))
        first, second = (m["observation"] for m in run["missions"])
        for row, size, owner in ((first, (1536**2 + 4)//5, a["satellite"]), (second, 1536**2//2, COMPUTE_ID)):
            self.assertEqual(row["status"], "received", row["events"])
            self.assertEqual(row["original"]["metadata"]["data_bytes"], 1536**2)
            self.assertEqual((row["product"]["metadata"]["data_bytes"], row["product"]["satellite"]), (size, owner))
            self.assertEqual(row["product"]["original_image_id"], row["original"]["id"])
            self.assertAlmostEqual(sum(s["bytes"] for s in row["downlink_segments"]), size + row["product"]["metadata_bytes"])
        events = {e["stage"]:e for e in second["events"]}
        for stage1, stage2 in zip(("captured","offload","input_received","processing","processed","downlink"),
                                  ("offload","input_received","processing","processed","downlink","received")):
            self.assertLessEqual(events[stage1]["time_s"], events[stage2]["time_s"])
        self.assertEqual(events["offload"]["path"], [a["satellite"]+"/terminal", COMPUTE_ID+"/terminal"])
        self.assertEqual(events["downlink"]["path"], [COMPUTE_ID+"/terminal", a["ground_station"]+"/terminal"])
        self.assertAlmostEqual(sum(s["bytes"] for s in second["offload_segments"]), second["original"]["bytes"])
        self.assertAlmostEqual(events["processed"]["time_s"]-events["processing"]["time_s"], 1536**2/2e6)
        self.assertNotIn("returning", [e["stage"] for e in first["events"]])
        self.assertEqual((events["slewing"]["time_s"], events["settling"]["time_s"]), (100,110))
        for t, roll in [(83,0),(98,15),(100,15),(105,20),(110,25),(112,25),(137,0)]:
            f = next(f for f in run["frames"] if f["time_s"] == t)
            self.assertAlmostEqual(Rotation.from_quat(f["body_to_orbit_xyzw"]).as_euler("ZYX",degrees=True)[2],roll)

    def test_separated_shots_return_to_nadir_and_impossible_transition_preserves_first(self):
        from viz.observation_lab import simulate
        a = dict(id="compressed", satellite="SW-EO-01", camera="PAN-1", ground_station="Shanghai-RX",
                 capture_s=80, yaw_pitch_roll_deg=[0,0,15], processing="compress")
        for when, status in [(145,"received"), (85,"failed")]:
            b = dict(a, id="next", capture_s=when, yaw_pitch_roll_deg=[0,0,25])
            result = simulate(dict(fixed_photo=a, next_photo=b))
            first, second = (m["observation"] for m in result["missions"])
            self.assertEqual(first["product"]["metadata"]["data_bytes"], (1536**2+4)//5)
            self.assertEqual(first["status"],"received")
            self.assertEqual(first["plan"]["nadir_s"],95)
            self.assertEqual(second["status"],status)
            if status == "failed":
                self.assertIsNone(second["product"])
                self.assertEqual(second["events"][-1]["reason"],"attitude_conflict")

    def test_fixed_photo_is_commanded_captured_and_received_on_one_clock(self):
        from viz.observation_lab import simulate

        task = dict(id="timed-1", satellite="SW-EO-01", camera="PAN-1", ground_station="Shanghai-RX",
                    capture_s=100, yaw_pitch_roll_deg=[0, 0, 15])
        run = simulate(dict(fixed_photo=task))
        row = run["observation"]
        self.assertEqual(run["cells"], 0)
        self.assertEqual(row["status"], "received")
        events = {e["stage"]: e["time_s"] for e in row["events"]}
        self.assertEqual(list(events), ["submitted", "awaiting_uplink", "uplink", "uplink_received",
            "slewing", "settling", "captured", "image_ready", "returning", "awaiting_downlink", "downlink",
            "received", "image_unlocked", "nadir"])
        self.assertLess(events["uplink_received"], events["slewing"])
        self.assertEqual([events[k] for k in ("slewing", "settling", "captured", "nadir")], [83, 98, 100, 115])
        self.assertEqual(row["product"]["bytes"], 1536**2 + row["product"]["metadata_bytes"])
        self.assertAlmostEqual(sum(s["bytes"] for s in row["uplink_segments"]), 256)
        self.assertAlmostEqual(sum(s["bytes"] for s in row["downlink_segments"]), row["product"]["bytes"])
        self.assertGreaterEqual(row["downlink_segments"][0]["start_s"], events["captured"])
        self.assertGreaterEqual(events["received"], row["downlink_segments"][-1]["end_s"])
        for time, angle in [(83, 0), (90, 7), (98, 15), (100, 15), (115, 0)]:
            frame = next(f for f in run["frames"] if f["time_s"] == time)
            nadir = -np.array(frame["position"]) / np.linalg.norm(frame["position"])
            actual = np.array(frame["body"])[:, 2]
            self.assertAlmostEqual(np.dot(nadir, actual), np.cos(np.radians(angle)), places=9)

        # The radio first locks at 0.1 s. This command would need to arrive by 0.05 s.
        missed = simulate(dict(fixed_photo=dict(task, capture_s=17.05)))
        row = missed["observation"]
        self.assertEqual(row["status"], "failed")
        self.assertIsNone(row["product"])
        self.assertEqual(row["downlink_segments"], [])
        self.assertEqual(row["events"][-1], dict(stage="failed", time_s=17.05, reason="uplink_late"))
        self.assertNotIn("slewing", [event["stage"] for event in row["events"]])
        self.assertEqual(missed["platform"]["attitude"]["mode"], "nadir")

    def test_frame_with_insufficient_storage_does_not_become_ready(self):
        from copy import deepcopy
        from viz.observation_lab import DEFAULT_SATELLITE, simulate

        platform = deepcopy(DEFAULT_SATELLITE)
        storage = next(d for d in platform["devices"] if d["kind"] == "storage")
        storage.update(capacity_bytes=2**20, block_size_bytes=2**20)
        task = dict(id="storage-full", satellite="SW-EO-01", camera="PAN-1", ground_station="Shanghai-RX",
                    capture_s=100, yaw_pitch_roll_deg=[0, 0, 15])
        row = simulate(dict(fixed_photo=task, platform=platform))["observation"]
        self.assertEqual(row["status"], "failed")
        self.assertIn(dict(stage="failed", time_s=100, reason="storage_full"), row["events"])
        self.assertNotIn("image_ready", [event["stage"] for event in row["events"]])
        self.assertEqual(row["downlink_segments"], [])

    def test_fixed_photo_waits_for_rf_reacquisition_after_large_roll(self):
        from viz.observation_lab import simulate

        task = dict(id="roll-wait", satellite="SW-EO-01", camera="PAN-1", ground_station="Shanghai-RX",
                    capture_s=100, yaw_pitch_roll_deg=[0, 0, 88])
        run = simulate(dict(fixed_photo=task))
        events = {e["stage"]: e["time_s"] for e in run["observation"]["events"]}
        self.assertEqual(run["observation"]["status"], "received")
        self.assertEqual(events["captured"], 100)
        self.assertEqual(events["awaiting_downlink"], 100)
        self.assertLess(run["contacts"][0][1], 100)
        self.assertGreater(run["contacts"][1][0], 100)
        self.assertAlmostEqual(events["downlink"], run["contacts"][1][0])
        self.assertGreater(events["received"], events["downlink"] + 1536**2 * 8 / 2e6 - 0.001)

    def test_raw_strip_waits_for_contact_and_delivers_the_rectangular_raster(self):
        from PIL import Image
        from viz.observation_lab import DEFAULT_SATELLITE, simulate

        platform = copy.deepcopy(DEFAULT_SATELLITE)
        platform["devices"] = [d for d in platform["devices"] if d["kind"] in ("camera", "rf")]
        strip = dict(id="strip-01", satellite=platform["id"], camera="PAN-1", ground_station="Shanghai-RX",
                     start_s=91, end_s=95, line_rate_hz=8,
                     target=dict(name="Hangzhou", west_deg=119.9, east_deg=120.4, south_deg=30.1, north_deg=30.5))
        run = simulate(dict(platform=platform, strip=strip))
        row = run["observation"]
        self.assertEqual(row["status"], "received")
        product = row["product"]
        self.assertEqual(product["mode"], "pushbroom")
        self.assertEqual(product["bands"], ["R", "G", "B"])
        events = {e["stage"]: e["time_s"] for e in row["events"]}
        self.assertEqual((events["exposing"], events["captured"], events["awaiting_downlink"]), (91, 95, 95))
        self.assertGreater(run["contacts"][0][0], events["captured"])
        for segment in row["downlink_segments"]:
            self.assertTrue(any(a <= segment["start_s"] < segment["end_s"] <= b for a,b in run["contacts"]))
        self.assertGreaterEqual(events["received"], row["downlink_segments"][-1]["end_s"])
        raster = Image.open(io.BytesIO(base64.b64decode(product["image_url"].split(",")[1])))
        self.assertEqual(raster.size, (1536, 32))
        self.assertNotEqual(raster.crop((0, 0, 1536, 1)).tobytes(), raster.crop((0, 31, 1536, 32)).tobytes())
        self.assertEqual(product["bytes"], 1536 * 32 * 3)
        self.assertEqual(sum(s["bytes"] for s in row["downlink_segments"]), product["bytes"])
        self.assertEqual(hashlib.sha256(raster.tobytes()).hexdigest(), product["sha256"])

        # The same pointing sequence has passed the first AOI when RF is already up.
        later = dict(strip, start_s=100, end_s=101)
        options = dict(platform=platform, samples=run["platform"]["attitude"]["samples"])
        missed = simulate(dict(options, strip=later))["observation"]
        self.assertEqual(missed["events"][-1]["reason"], "strip_misses_region")
        self.assertIsNone(missed["product"])
        self.assertEqual(missed["downlink_segments"], [])
        later["target"] = dict(name="next-area", west_deg=120.35, east_deg=120.7, south_deg=30.5, north_deg=30.8)
        late_run = simulate(dict(options, strip=later))
        later_row = late_run["observation"]
        self.assertEqual(later_row["status"], "received")
        later_events = {e["stage"]: e["time_s"] for e in later_row["events"]}
        self.assertEqual(later_events["downlink"], later_events["captured"])

    def test_raw_and_local_processing_transfer_the_same_exposure(self):
        from PIL import Image
        from viz.observation_lab import DEFAULT_SATELLITE, simulate

        processed = simulate({})
        simple = copy.deepcopy(DEFAULT_SATELLITE)
        simple["devices"] = [d for d in simple["devices"] if d["kind"] in ("camera", "rf")]
        raw = simulate(
            {"use_gpu": False, "platform": simple, "samples": processed["platform"]["attitude"]["samples"]}
        )
        images = []
        for run in (raw, processed):
            self.assertEqual(run["cells"], 0)
            row = run["observation"]
            stages = {e["stage"]: e["time_s"] for e in row["events"]}
            self.assertEqual(row["status"], "received")
            self.assertAlmostEqual(stages["exposing"] - stages["settling"], run["task"]["settle_s"])
            self.assertAlmostEqual(stages["captured"] - stages["exposing"], run["task"]["exposure_s"])
            self.assertLessEqual(stages["captured"], stages["downlink"])
            segments = row["downlink_segments"]
            product = row["product"]
            self.assertEqual(sum(s["bytes"] for s in segments), product["bytes"])
            self.assertTrue(
                all(
                    any(lo <= s["start_s"] < s["end_s"] <= hi for lo, hi in run["contacts"])
                    for s in segments
                )
            )
            self.assertGreaterEqual(stages["received"], segments[-1]["end_s"])
            raster = Image.open(io.BytesIO(base64.b64decode(product["image_url"].split(",", 1)[1])))
            self.assertEqual(hashlib.sha256(raster.tobytes()).hexdigest(), product["sha256"])
            images.append(raster)
        self.assertEqual(
            raw["observation"]["product"]["geometry"], processed["observation"]["product"]["geometry"]
        )
        self.assertEqual(images[0].reduce(2).tobytes(), images[1].tobytes())

    def test_invisible_target_and_overturned_spacecraft_cannot_deliver(self):
        from viz.observation_lab import simulate

        for config, reasons in [
            ({"lat_deg": -31, "lon_deg": -72}, {"below_horizon"}),
            (
                {"samples": [dict(time_s=t, quaternion_xyzw=[1, 0, 0, 0]) for t in (0, 180)]},
                {"body_occluded", "outside_camera_fov"},
            ),
        ]:
            with self.subTest(config=config):
                row = simulate(config)["observation"]
                self.assertEqual(row["status"], "failed")
                self.assertIsNone(row["product"])
                self.assertEqual(row["downlink_segments"], [])
                self.assertIn(row["events"][-1]["reason"], reasons)
