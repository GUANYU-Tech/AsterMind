import unittest
from copy import deepcopy

from viz.photo_batch import run_batch


def request(identity, operation="raw", at=95, **fields):
    return dict(id=identity, submitted_s=0, capture_s=at,
                yaw_pitch_roll_deg=[0, 0, 5], ground_station="Shanghai-RX", processing=operation, **fields)


class GlobalPhotoTest(unittest.TestCase):
    def test_sampled_link_projection_groups_commands_before_each_boundary(self):
        from types import SimpleNamespace
        from astermind.engine.clock import Time
        from astermind.engine.observation import ObservationRuntime
        from astermind.engine.timeline import GlobalTimeline

        loop = GlobalTimeline()
        simulator = SimpleNamespace(loop=loop, physical=SimpleNamespace(
            pointing=SimpleNamespace(sample_times=(0., 10., 20.))))
        runtime = ObservationRuntime(simulator, batch_link_updates=True)
        runtime.batch_link_updates = True
        updates = []
        runtime.project_pointing = lambda: updates.append(loop.now_s.ticks)
        for at in (1, 2, 8, 12):
            loop.schedule(at, 2, "command", lambda: runtime.pointing_changed("task", {}))
        loop.run()
        self.assertEqual(updates, [Time(10).ticks - 1, Time(20).ticks - 1])

    def test_continuous_photo_request_expands_independent_exposure_windows(self):
        from viz.photo_batch import Batch, RegionalPhotoRequest

        first = request("area", at=70, latest_capture_s=74, delivery_deadline_s=86,
                        capture_count=3, capture_interval_s=7)
        shots = list(RegionalPhotoRequest.model_validate(first).exposures())
        self.assertEqual([(value.capture_s, value.latest_capture_s) for value, _ in shots],
                         [(70, 74), (77, 81), (84, 86)])
        self.assertEqual([(value.id, series["index"]) for value, series in shots],
                         [("area/shot-0001", 1), ("area/shot-0002", 2), ("area/shot-0003", 3)])
        with self.assertRaisesRegex(ValueError, "1000"):
            Batch.model_validate(dict(requests=[dict(first, capture_count=1000), request("other")]))

    def test_cached_mission_routes_match_full_frames_with_contention_and_outage(self):
        from unittest.mock import patch
        from astermind.engine.network_host import DeviceCommunicationRuntime
        from viz import photo_batch
        jobs = [request("raw", at=40, imaging_candidates=["SW-EO-01"]),
                request("remote", "remote", at=40, imaging_candidates=["SW-EO-02"])]
        payload = dict(requests=jobs, faults=[dict(target_type="node", target_id="SW-EO-01",
                                                   start_s=40.0005, end_s=55.375)])
        original = DeviceCommunicationRuntime.__init__
        def full(runtime, host, topology):
            host.mission_transfers = host.net.mission_transfers = False
            original(runtime, host, topology)
        with patch.object(photo_batch, "_physical_cache", None):
            with patch.object(DeviceCommunicationRuntime, "__init__", full):
                reference, _ = run_batch(payload)
            actual, _ = run_batch(payload)
            clean, _ = run_batch(dict(requests=jobs))
        self.assertEqual(actual["missions"], reference["missions"])
        self.assertEqual(actual["fault_events"], reference["fault_events"])
        self.assertEqual(actual["audit"], [])
        self.assertTrue(actual["physical_timing_s"]["cache_hit"])
        self.assertEqual(actual["communication_timing"]["full_network_frame_builds"], 0)
        self.assertGreater(actual["communication_timing"]["projected_transfer_links"], 0)
        self.assertFalse(clean["fault_events"])
        self.assertEqual(clean["counts"], {"received": 2})

    def test_only_pre_maneuver_uploads_share_a_projection(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from astermind.engine.observation import ObservationRuntime
        runtime = ObservationRuntime(SimpleNamespace(loop=Mock(), config=SimpleNamespace(
            observations=(), requests=(), migrations=())))
        commands = [SimpleNamespace(id=i, submitted_s=0) for i in ("a", "b", "late")]
        plans = {c.id: dict(attitude={"slew_start_s": motion}, stages={"uplink": {"end_s": end}})
                 for c, motion, end in zip(commands, (10, 12, 40), (2, 3, 20))}
        runtime.project_pointing = Mock()
        runtime.plan_batch(plans, commands)
        self.assertEqual(runtime.pending_projection, {"a", "b"})
        runtime.pointing_changed("a", {"a": plans["a"]["attitude"]})
        runtime.project_pointing.assert_not_called()
        runtime.pointing_changed("b", {"b": plans["b"]["attitude"]})
        runtime.project_pointing.assert_called_once()
        runtime.pointing_changed("late", {"late": plans["late"]["attitude"]})
        self.assertEqual(runtime.project_pointing.call_count, 2)

    def test_global_workload_has_distinct_sources_targets_and_receivers(self):
        from viz.global_photo import demo_requests, scenario
        cfg = scenario()
        sites = {s["ingress_id"] for s in cfg["ground_ingresses"]}
        requests = demo_requests()
        self.assertTrue(100 <= len(sites) <= 200)
        from viz.photo_batch import manifest_edges
        spacecraft = {n["node_id"]: n["platform"]["kind"] for n in cfg["network"]["nodes"] if "platform" in n}
        self.assertEqual(sum(kind == "remote_sensing" for kind in spacecraft.values()), 24)
        self.assertEqual(sum(kind == "communication" for kind in spacecraft.values()), 24)
        ground_links = [e for e in manifest_edges(cfg) if e["kind"] == "sgl"]
        self.assertTrue(ground_links)
        for edge in ground_links:
            endpoint = next(n for n in (edge["endpoint_a"], edge["endpoint_b"]) if n not in sites)
            self.assertEqual(spacecraft[endpoint], "communication")
        self.assertEqual(len(requests), 100)
        self.assertTrue(all("image_bytes" not in r for r in requests))
        self.assertEqual(len({(r["target"]["lat_deg"], r["target"]["lon_deg"]) for r in requests}), 100)
        self.assertEqual({r["submitted_s"] for r in requests}, {0})
        self.assertLessEqual({r["uplink_station"] for r in requests}, sites)
        self.assertGreater(len({r["uplink_station"] for r in requests}), 1)
        self.assertTrue(any(r["uplink_station"] != r["ground_station"] for r in requests))

    def test_actual_attitude_must_point_camera_at_visible_target(self):
        from types import SimpleNamespace
        import numpy as np
        from scipy.spatial.transform import Rotation
        from astermind.builder.config.observation import GroundTarget
        from astermind.builder.config.platform import OpticalCamera
        from astermind.engine.photo_target import find_capture_windows, observed_target, target_angles
        sat = "EO"
        p = np.array([6928.137, 0, 0])
        orbital = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]])
        camera = OpticalCamera(id="cam", mount=dict(axis=[0, 0, 1], position_m=[0, 0, .6]), half_fov_deg=1)
        body = orbital
        model = SimpleNamespace(orbits={sat: lambda t: p}, orbit_basis=lambda n, t: orbital,
                                pose=lambda n, t: (p, body), platforms={sat: SimpleNamespace(body_radius_m=.5)})
        target = GroundTarget(name="off-nadir", lat_deg=0, lon_deg=1)
        self.assertFalse(observed_target(model, sat, camera, target, 0)[0])
        angles = target_angles(model, sat, camera, target, 0)
        body = orbital @ Rotation.from_euler("ZYX", angles, degrees=True).as_matrix()
        usable, recorded = observed_target(model, sat, camera, target, 0)
        self.assertTrue(usable)
        self.assertLess(recorded["pointing_error_deg"], 1e-4)
        self.assertIsNone(target_angles(model, sat, camera, target.model_copy(update={"lon_deg": 180}), 0))

        aligned = body
        model.start, model.end = 0, 4
        model.pose = lambda n, t: (p, aligned if 1 <= t < 3 else orbital)
        self.assertEqual(find_capture_windows(model, sat, camera, target, 0, 4), [(1, 3)])


class ImageDeliveryTest(unittest.TestCase):
    def test_window_must_leave_time_for_ground_receipt(self):
        from pydantic import ValidationError
        from astermind.builder.config.observation import PhotoRequest
        with self.assertRaises(ValidationError):
            PhotoRequest.model_validate(dict(request("override"), image_bytes=1))
        jobs = [request("too-late", at=95, latest_capture_s=100, delivery_deadline_s=95.001, imaging_candidates=["SW-EO-01"]),
                request("on-time", at=95, latest_capture_s=100, delivery_deadline_s=125, imaging_candidates=["SW-EO-02"])]
        summary, _ = run_batch(dict(requests=jobs))
        self.assertEqual(summary["audit"], [])
        late, accepted = summary["missions"]
        self.assertEqual(late["plan"]["reason"], "delivery_deadline_missed")
        self.assertEqual(accepted["observation"]["status"], "received")
        times = {e["stage"]: e["time_s"] for e in accepted["observation"]["events"]}
        self.assertLessEqual(95, times["captured"])
        self.assertLessEqual(times["captured"], 100)
        self.assertLessEqual(times["received"], 125)
        self.assertTrue(all(t >= 0 for t in summary["phase_wall_s"].values()))
        self.assertAlmostEqual(summary["total_wall_s"], sum(summary["phase_wall_s"].values()), places=7)

    def test_missing_or_undersized_storage_rejects_before_uplink(self):
        from unittest.mock import patch
        from viz.photo_batch import scenario

        manifest = scenario()
        for node in manifest["network"]["nodes"]:
            devices = node.get("platform", {}).get("devices", [])
            if node["node_id"] == "SW-EO-01":
                devices[:] = [d for d in devices if d["kind"] != "storage"]
            elif node["node_id"] == "SW-EO-02":
                next(d for d in devices if d["kind"] == "storage").update(
                    capacity_bytes=1536**2, block_size_bytes=1)
        jobs = [request("no-disk", imaging_candidates=["SW-EO-01"]),
                request("too-large", imaging_candidates=["SW-EO-02"])]
        with patch("viz.photo_batch.scenario", return_value=manifest):
            summary, _ = run_batch(dict(requests=jobs))
        self.assertEqual(summary["counts"], {"rejected": 2})
        self.assertEqual([m["plan"]["reason"] for m in summary["missions"]], ["no_image_storage", "storage_full"])
        for m in summary["missions"]:
            self.assertEqual([e["stage"] for e in m["observation"]["events"]], ["submitted", "rejected"])

    def test_preassigned_exposure_reserves_storage_before_dispatch(self):
        from functools import partial
        from unittest.mock import patch
        from astermind.builder.scene import build_scene
        from viz.photo_batch import scenario

        manifest = scenario()
        first, second = "SW-EO-01", "SW-EO-02"
        disk = next(d for n in manifest["network"]["nodes"] if n["node_id"] == first
                    for d in n["platform"]["devices"] if d["kind"] == "storage")
        disk.update(capacity_bytes=3_000_000, block_size_bytes=1_000_000)
        fixed = request("preassigned", "local", 40, processing_demo=dict(
            method="compress", duration_s=25, result_bytes=512))
        fixed.update(mode="fixed_photo", satellite=first, camera="PAN-1")
        jobs = [request("redirect", at=50), request("reuse", at=80, imaging_candidates=[first])]
        with patch("viz.photo_batch.scenario", return_value=manifest), patch(
            "viz.photo_batch.build_scene", partial(build_scene, observations=[fixed])
        ):
            summary, _ = run_batch(dict(requests=jobs))
        self.assertEqual(summary["counts"], {"received": 2})
        self.assertEqual([m["plan"]["command"]["satellite"] for m in summary["missions"]], [second, first])

    def test_pinned_camera_images_change_satellite_time_or_admission(self):
        from unittest.mock import patch
        from viz.photo_batch import scenario

        manifest = scenario()
        first, second = "SW-EO-01", "SW-EO-02"
        for node in manifest["network"]["nodes"]:
            for d in node.get("platform", {}).get("devices", []):
                if d["kind"] == "storage":
                    d.update(capacity_bytes=3_000_000, block_size_bytes=1_000_000)
        jobs = [
            request("a-holder", "local", 40, imaging_candidates=[first],
                    processing_demo=dict(method="compress", duration_s=25, result_bytes=512)),
            request("b-redirect", at=48),
            request("c-block", at=52, imaging_candidates=[first]),
            request("d-wait", at=53, latest_capture_s=75, imaging_candidates=[first]),
        ]
        with patch("viz.photo_batch.scenario", return_value=manifest):
            summary, _ = run_batch(dict(requests=jobs))
        holder, other, rejected, delayed = summary["missions"]
        self.assertEqual(summary["counts"], {"received": 3, "rejected": 1})
        self.assertEqual(summary["audit"], [])
        self.assertEqual(other["plan"]["command"]["satellite"], second)
        self.assertEqual(rejected["plan"]["reason"], "storage_full")
        self.assertEqual(rejected["plan"]["blocking_tasks"], ["a-holder"])
        self.assertEqual([e["stage"] for e in rejected["observation"]["events"]], ["submitted", "rejected"])
        unlock = next(e["time_s"] for e in holder["observation"]["events"] if e["stage"] == "image_unlocked")
        self.assertGreaterEqual(delayed["plan"]["command"]["capture_s"], unlock)
        for m in (holder, other, delayed):
            self.assertEqual(m["plan"]["command"]["image_bytes"], m["observation"]["original"]["bytes"])
            self.assertEqual(m["observation"]["original"]["metadata"]["data_bytes"], 1536**2)

    def test_custom_ground_access_and_processing_defaults(self):
        from astermind.builder.config.observation import PhotoRequest
        from astermind.builder.config.platform import GPU
        from astermind.engine.photo_processing import estimate_processing
        from viz.mission_scene import MissionScene, editor_defaults
        from viz.photo_batch import fault_links

        defaults = editor_defaults()
        definition = {**{field: defaults[field] for field in MissionScene.model_fields}, "direct_with_backbone": False}
        station = definition["stations"][0]["ingress_id"]
        links = fault_links("custom", station, definition)
        self.assertEqual([link["peer"] for link in links], ["COM-01-01"])

        compression = PhotoRequest.model_validate(request("fixed-compression", "local",
            processing_demo=dict(method="compress", duration_s=.75, result_bytes=300_000)))
        ratio = PhotoRequest.model_validate(request("fixed-ratio", "remote",
            processing_demo=dict(method="compress", duration_s=.75, reduction_ratio=7.5)))
        vlm = PhotoRequest.model_validate(request("calibrated-vlm", "remote",
            processing_demo=dict(method="vlm", result_bytes=512)))
        device = GPU(id="processor", effective_gops=1_000)
        self.assertEqual(estimate_processing(compression, 1536**2, device), (.75, 300_000, "image"))
        self.assertEqual(estimate_processing(ratio, 1536**2, device), (.75, 314_573, "image"))
        elapsed, size, kind = estimate_processing(vlm, 1536**2, device)
        self.assertAlmostEqual(elapsed, 1.8874368)
        self.assertEqual((size, kind), (512, "text"))

    def test_vlm_fast_phases_share_device_and_relay_path(self):
        from itertools import product

        from viz.mission_scene import MissionScene, editor_defaults

        defaults = editor_defaults()
        definition = {**{name: defaults[name] for name in MissionScene.model_fields}, "direct_with_backbone": False}
        by_role = {s["kind"]: s for s in definition["shells"]}
        cards = {"local": "nvidia_h200", "remote": "metax_c500"}
        for execution, role in (("local", "remote_sensing"), ("remote", "compute")):
            next(d for d in by_role[role]["devices"] if d["kind"] == "gpu").update(
                hardware_id=cards[execution], fast_roofline=dict(tensor_percent=35, hbm_percent=48))
        camera = next(d for d in by_role["remote_sensing"]["devices"] if d["kind"] == "camera")
        camera.update(bands=1, pixels=1024)
        models = (("qwen_vl", "Qwen/Qwen2.5-VL-3B-Instruct"), ("earthdial", "earthdial-4b-rgb"))
        for (model, model_id), execution in product(models, ("local", "remote")):
            with self.subTest(model=model, execution=execution):
                demo = dict(method="vlm", result_bytes=128, **{model: dict(prompt_tokens=32, output_tokens=32)})
                job = request(model, execution, target=dict(name="Shanghai", lat_deg=30.274, lon_deg=120.155),
                              processing_demo=demo)
                del job["yaw_pitch_roll_deg"]
                payload = dict(scenario="custom", definition=definition, requests=[job])
                batch, scene = run_batch(payload)
                if model == "qwen_vl" and execution == "remote":
                    headless, headless_scene = run_batch(payload, include_replay=False)
                    self.assertTrue(scene)
                    self.assertEqual(headless_scene, {})
                    self.assertEqual(headless["phase_wall_s"]["replay_frames"], 0.)
                    self.assertEqual(headless["missions"], batch["missions"])
                    self.assertEqual(headless["audit"], batch["audit"])
                mission = batch["missions"][0]
                row, plan = mission["observation"], mission["plan"]
                self.assertEqual(row["status"], "received", mission)
                self.assertEqual(batch["audit"], [])
                self.assertEqual(row["product"]["model_id"], model_id)
                self.assertEqual(row["product"]["hardware_id"], cards[execution])
                self.assertEqual(row["product"]["bytes"], 128)
                self.assertEqual(row["original"]["metadata"]["width_pixels"], 1024)
                self.assertEqual(row["product"]["fast_roofline"], dict(tensor_percent=35, hbm_percent=48))
                self.assertEqual(row["product"]["model_input"]["rgb_bands"], (1, 1, 1))
                self.assertEqual(row["product"]["model_input"]["vision_tokens"], 1369 if model == "qwen_vl" else 1280)
                phases = plan["stages"]["processing"]["phases"]
                self.assertEqual([p["stage"] for p in phases], ["vision_encoding", "prefill", "decode"])
                events = {e["stage"]:e for e in row["events"]}
                ready = "input_received" if execution == "remote" else "image_ready"
                self.assertLessEqual(events[ready]["time_s"], events["vision_encoding"]["time_s"])
                self.assertEqual("offload" in plan["stages"], execution == "remote")
                for phase in phases:
                    event = events[phase["stage"]]
                    self.assertAlmostEqual(event["duration_s"], phase["end_s"] - phase["start_s"])
                    self.assertGreater(event["duration_s"], 0)
                self.assertEqual(plan["stages"]["downlink"]["path"][-2], "COM-01-01")

    def test_vlm_estimate_uses_camera_tokens_band_mapping_and_gpu_roofline(self):
        from astermind.builder.config.deployment import FastRoofline
        from astermind.builder.config.observation import PhotoRequest, QwenVLWorkload
        from astermind.builder.config.platform import CPU, GPU
        from astermind.engine.compute.fast_mode.earthdial import estimate_earthdial
        from astermind.engine.compute.fast_mode.hardware import Hardware
        from astermind.engine.compute.fast_mode.qwen_vl import DECODER, estimate_qwen_vl, estimate_qwen_vl_batch
        from astermind.engine.photo_processing import ProcessingUnavailable, processing_output

        for estimate in (estimate_qwen_vl, estimate_earthdial):
            vision, prefill, decode = estimate(32, 32)
            self.assertGreater(vision, 0)
            self.assertEqual(estimate(32, 1), (vision, prefill, 0))
            self.assertGreater(estimate(32, 64)[2], decode)
            self.assertGreater(estimate(512, 32)[1], prefill)
        hardware = Hardware()
        expected_decode = sum(DECODER.step(hardware, 1, 288 + step) for step in range(31))
        self.assertAlmostEqual(estimate_qwen_vl(32, 32)[2], expected_decode, places=12)
        first, second = QwenVLWorkload(), QwenVLWorkload(prompt_tokens=48, output_tokens=64)
        self.assertEqual(estimate_qwen_vl_batch((first,)), estimate_qwen_vl(32, 32))
        batch = estimate_qwen_vl_batch((first, second))
        serial = sum(estimate_qwen_vl(32, 32)) + sum(estimate_qwen_vl(48, 64))
        self.assertLess(sum(batch), serial)
        decode = sum(DECODER.batched_step(hardware, ((1, 288 + step), (1, 304 + step)))
                     for step in range(31))
        decode += sum(DECODER.step(hardware, 1, 304 + step) for step in range(31, 63))
        self.assertAlmostEqual(batch[-1], decode, places=12)
        crossing = Hardware.from_hardware_id("metax_c500").with_roofline(
            "metax_c500", FastRoofline(tensor_percent=4.5, hbm_percent=100))
        contexts = (16, 24)
        self.assertAlmostEqual(DECODER.decode_span(crossing, contexts, 64),
                               sum(DECODER.batched_step(crossing, ((1, 16 + i), (1, 24 + i)))
                                   for i in range(64)), places=12)
        task = PhotoRequest.model_validate(request("qwen-vl", "remote",
            processing_demo=dict(method="vlm", qwen_vl={}, result_bytes=128)))
        base_gpu = GPU(id="gpu", hardware_id="nvidia_h200")
        small_image = dict(bands=1, width_pixels=448)
        large_image = dict(bands=3, width_pixels=1024)
        small_time, small = processing_output(task, small_image, base_gpu)
        large_time, large = processing_output(task, large_image, base_gpu)
        self.assertEqual(small["model_input"]["vision_tokens"], 256)
        self.assertEqual(large["model_input"]["model_image_px"], 1036)
        self.assertEqual(large["model_input"]["vision_tokens"], 1369)
        self.assertGreater(large_time, small_time)
        for settings in (dict(tensor_percent=7), dict(hbm_percent=48)):
            device = GPU(id="gpu", hardware_id="nvidia_h200", fast_roofline=settings)
            self.assertGreater(processing_output(task, large_image, device)[0], large_time)
        with self.assertRaisesRegex(ProcessingUnavailable, "vlm_invalid_rgb_bands"):
            processing_output(task, dict(bands=4, width_pixels=448), base_gpu)
        mapped = PhotoRequest.model_validate(request("mapped", "remote",
            processing_demo=dict(method="vlm", qwen_vl=dict(rgb_bands=(4, 3, 2)), result_bytes=128)))
        self.assertEqual(processing_output(mapped, dict(bands=4, width_pixels=448), base_gpu)[1]
                         ["model_input"]["rgb_bands"], (4, 3, 2))
        long_prompt = PhotoRequest.model_validate(request("long-prompt", "remote",
            processing_demo=dict(method="vlm", qwen_vl=dict(prompt_tokens=127_100), result_bytes=128)))
        self.assertGreater(processing_output(long_prompt, small_image, base_gpu)[0], 0)
        with self.assertRaisesRegex(ProcessingUnavailable, "vlm_context_exceeded"):
            processing_output(long_prompt, large_image, base_gpu)
        c500 = GPU(id="c500", hardware_id="metax_c500")
        c500_time, c500_output = processing_output(task, large_image, c500)
        self.assertGreater(c500_time, large_time)
        self.assertEqual(c500_output["fast_roofline"], dict(tensor_percent=70, hbm_percent=100))
        with self.assertRaisesRegex(ProcessingUnavailable, "vlm_requires_supported_gpu"):
            processing_output(task, dict(bands=3, data_bytes=3072), CPU(id="cpu"))

    def test_qwen_queue_batches_ready_requests_and_flushes_underfilled_batch(self):
        from types import SimpleNamespace
        from astermind.builder.config.observation import QwenVLWorkload
        from astermind.builder.config.platform import GPU
        from astermind.engine.clock import Time
        from astermind.engine.compute.fast_mode.qwen_vl import estimate_qwen_vl_batch
        from astermind.engine.photo_processing import QwenPhotoQueue
        from astermind.engine.timeline import GlobalTimeline

        loop = GlobalTimeline()
        runtime = SimpleNamespace(sim=SimpleNamespace(loop=loop), gpu_free={})
        device = GPU(id="gpu", hardware_id="metax_c500", qwen_max_batch_size=2, qwen_batch_wait_s=.1,
                     fast_roofline=dict(tensor_percent=35, hbm_percent=48))
        queue = QwenPhotoQueue(runtime, ("compute", device.id), device, horizon=1.)
        observed = {}
        exact_ready = Time.from_ticks(Time(.02).ticks + 1)
        for identity, ready in (("a", 0.), ("b", exact_ready), ("c", .03)):
            def deliver(identity=identity):
                queue.add(QwenVLWorkload(), lambda start, phases, batch:
                          observed.update({identity: (start, sum(phases.values()), batch)}),
                          image_px=1036 if identity == "b" else 448)
            loop.schedule(ready, 2, "ready", deliver)
        loop.run()
        self.assertEqual(observed["a"], observed["b"])
        self.assertEqual(observed["a"][0], exact_ready)
        self.assertEqual(observed["a"][2]["gpu_batch_size"], 2)
        self.assertEqual(queue.hardware.hbm_bytes, 1.8e12)
        workloads = (QwenVLWorkload(), QwenVLWorkload())
        self.assertEqual(observed["a"][1], sum(estimate_qwen_vl_batch(workloads, image_sizes=(448, 1036),
                                                                      hardware=queue.hardware)))
        self.assertGreater(observed["a"][1], sum(estimate_qwen_vl_batch(workloads, image_sizes=(448, 1036))))
        first_batch_end = observed["a"][0] + observed["a"][1]
        self.assertAlmostEqual(observed["c"][0], max(.13, first_batch_end))
        self.assertEqual(observed["c"][2]["gpu_batch_size"], 1)
        self.assertNotEqual(observed["a"][2]["gpu_batch_id"], observed["c"][2]["gpu_batch_id"])

    def test_photo_jobs_overlap_on_distinct_gpus_on_same_satellite(self):
        from astermind.engine.photo_audit import audit_photos
        from viz.mission_scene import MissionScene, editor_defaults

        defaults = editor_defaults()
        definition = {name: defaults[name] for name in MissionScene.model_fields}
        by_role = {shell["kind"]: shell for shell in definition["shells"]}
        for role in ("remote_sensing", "compute"):
            devices = by_role[role]["devices"]
            gpu = next(d for d in devices if d["kind"] == "gpu")
            gpu.update(id="GPU-A", hardware_id="nvidia_h200")
            devices.append({**gpu, "id": "GPU-B"})
        camera = next(d for d in by_role["remote_sensing"]["devices"] if d["kind"] == "camera")
        camera.update(pixels=1024, bands=1)
        for execution in ("local", "remote"):
            with self.subTest(execution=execution):
                requests = [request(
                    f"{execution}-{i}", execution, at=95 + i, settle_s=0, slew_rate_deg_s=30,
                    target=dict(name="Shanghai", lat_deg=30.274, lon_deg=120.155),
                    processing_demo=dict(method="vlm", result_bytes=128, qwen_vl=dict(output_tokens=2048)),
                ) for i in range(3)]
                batch, _ = run_batch(dict(scenario="custom", definition=definition, requests=requests))
                self.assertEqual(batch["counts"], {"received": 3})
                self.assertEqual(batch["audit"], [])
                intervals = {}
                owners = set()
                for mission in batch["missions"]:
                    plan = mission["plan"]["stages"]["processing"]
                    events = {e["stage"]: e for e in mission["observation"]["events"]}
                    actual = events["processing"]
                    self.assertEqual((actual["satellite"], actual["device"]), (plan["satellite"], plan["device"]))
                    owners.add(actual["satellite"])
                    intervals.setdefault(actual["device"], []).append((actual["time_s"], events["processed"]["time_s"]))
                self.assertEqual(len(owners), 1)
                self.assertEqual(set(intervals), {"GPU-A", "GPU-B"})
                self.assertLess(max(intervals["GPU-A"][0][0], intervals["GPU-B"][0][0]),
                                min(intervals["GPU-A"][0][1], intervals["GPU-B"][0][1]))
                self.assertLessEqual(intervals["GPU-A"][0][1], intervals["GPU-A"][1][0])
                self.assertEqual(len(intervals["GPU-B"]), 1)

                wrong = deepcopy(batch["missions"][0])
                identity = wrong["request"]["id"]
                next(e for e in wrong["observation"]["events"] if e["stage"] == "processing")["device"] = "other"
                self.assertIn(dict(task=identity, reason="processing_device_differs_from_plan"),
                              audit_photos({identity: wrong["plan"]}, {identity: wrong["observation"]}))

    def test_camera_size_is_used_for_both_delivery_paths(self):
        raw = request("camera-size", at=95, imaging_candidates=["SW-EO-01"])
        remote = request("model-result", "remote", at=95, imaging_candidates=["SW-EO-02"],
                         processing_profile=dict(model_id="demo-vlm", duration_s=3,
                                                 result_type="text", result_bytes=512))
        batch, _ = run_batch(dict(requests=[raw, remote]))
        self.assertEqual(batch["audit"], [])
        for mission in batch["missions"]:
            self.assertEqual(mission["observation"]["status"], "received", mission)
            plan = mission["plan"]
            row = mission["observation"]
            events = {event["stage"]: event for event in row["events"]}
            original = row["original"]
            self.assertEqual(original["metadata"]["format"], "RAW")
            self.assertEqual(original["metadata"]["data_bytes"], 1536 ** 2)
            self.assertGreater(original["metadata_bytes"], 0)
            self.assertEqual(original["bytes"], 1536 ** 2 + original["metadata_bytes"])
            self.assertNotIn("body_to_orbit_xyzw", original["metadata"])
            self.assertIn("body_to_orbit_xyzw", row["acquisition"])
            self.assertEqual(plan["command"]["image_bytes"], original["bytes"])
            self.assertEqual(events["image_ready"]["storage"]["used_blocks"], 3)
            self.assertEqual(events["image_unlocked"]["time_s"], events["received"]["time_s"])
            self.assertEqual(events["image_unlocked"]["storage"]["used_blocks"], 3)
            if mission["request"]["processing"] == "raw":
                self.assertAlmostEqual(sum(s["bytes"] for s in row["downlink_segments"]), original["bytes"])
            else:
                self.assertAlmostEqual(sum(s["bytes"] for s in row["offload_segments"]), original["bytes"])
                self.assertEqual(row["product"]["result_type"], "text")
                self.assertEqual(row["product"]["model_id"], "demo-vlm")
                self.assertAlmostEqual(events["processed"]["time_s"] - events["processing"]["time_s"], 3)
                self.assertAlmostEqual(sum(s["bytes"] for s in row["downlink_segments"]), 512)
                self.assertEqual(plan["stages"]["downlink"]["bytes"], 512)


    def test_processing_demo_uses_device_throughput_and_output_type(self):
        raw_bytes = 1536 ** 2
        compression = request("demo-compress", "remote", at=95, imaging_candidates=["SW-EO-01"],
                              processing_demo=dict(method="compress", operations_per_byte=4000,
                                                   reduction_ratio=4))
        vlm = request("demo-vlm", "remote", at=95, imaging_candidates=["SW-EO-02"],
                      processing_demo=dict(method="vlm", operations_per_byte=12000, result_bytes=512))
        batch, _ = run_batch(dict(requests=[compression, vlm]))
        self.assertEqual(batch["counts"], {"received": 2})
        self.assertEqual(batch["audit"], [])
        for mission, result_type, result_bytes, operations in zip(
            batch["missions"], ("image", "text"), (raw_bytes // 4, 512), (4000, 12000)
        ):
            plan = mission["plan"]
            row = mission["observation"]
            product = row["product"]
            self.assertEqual(product["effective_gops"], 10)
            expected_seconds = raw_bytes * operations / 10e9
            self.assertAlmostEqual(product["estimated_duration_s"], expected_seconds)
            result_bytes += product.get("metadata_bytes", 0)
            self.assertEqual((product["result_type"], product["bytes"]), (result_type, result_bytes))
            execution = {e["stage"]: e["time_s"] for e in row["events"]}
            self.assertAlmostEqual(execution["processed"] - execution["processing"], expected_seconds)
            self.assertEqual(plan["stages"]["downlink"]["bytes"], result_bytes)
            self.assertAlmostEqual(sum(s["bytes"] for s in row["downlink_segments"]), result_bytes)


class ConcurrentPhotoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reqs = [request("a", "remote"), request("b", "remote"), request("c"),
                request("d", "compress", latest_capture_s=108), request("e", "raw", 125),
                request("f", "raw", 1), request("g", "remote", 132, compute_candidates=["missing"]),
                dict(request("h", at=125.5), yaw_pitch_roll_deg=[0, 0, 75])]
        cls.summary, _ = run_batch(dict(requests=reqs))
        cls.rows = {m["request"]["id"]: m for m in cls.summary["missions"]}

    def test_collision_and_alternate_window(self):
        rows = self.rows
        for name in "abde":
            self.assertEqual(rows[name]["observation"]["status"], "received", rows[name])
        self.assertNotEqual(rows["a"]["plan"]["command"]["satellite"], rows["b"]["plan"]["command"]["satellite"])
        self.assertEqual(rows["c"]["plan"]["reason"], "attitude_conflict")
        self.assertEqual(rows["c"]["plan"]["blocking_tasks"], ["a", "b"])
        self.assertEqual([e["stage"] for e in rows["c"]["observation"]["events"]], ["submitted", "rejected"])
        self.assertTrue(95 < rows["d"]["plan"]["command"]["capture_s"] <= 108)
        self.assertEqual(rows["f"]["plan"]["reason"], "uplink_late")
        self.assertEqual(rows["g"]["plan"]["reason"], "no_compute_satellite")
        self.assertEqual(rows["h"]["plan"]["reason"], "attitude_conflict")
        self.assertTrue(rows["h"]["plan"]["blocking_tasks"])

    def test_actual_resource_exclusion_and_delivery(self):
        self.assertEqual(self.summary["audit"], [])
        processors, cameras = {}, set()
        for m in self.rows.values():
            obs = m["observation"]
            if obs["status"] != "received":
                self.assertIsNone(obs["product"])
                continue
            task = m["plan"]["command"]
            times = {e["stage"]: e["time_s"] for e in obs["events"]}
            sequence = ["submitted", "uplink", "uplink_received", "slewing", "settling", "captured"]
            self.assertEqual(times["captured"], task["capture_s"])
            exposure = task["satellite"], times["captured"]
            self.assertNotIn(exposure, cameras)
            cameras.add(exposure)
            if task["processing"] == "remote":
                sequence += ["offload", "input_received"]
                self.assertAlmostEqual(sum(s["bytes"] for s in obs["offload_segments"]), task["image_bytes"])
            if task["processing"] != "raw":
                sequence += ["processing", "processed"]
                event = next(e for e in obs["events"] if e["stage"] == "processing")
                processors.setdefault((event["satellite"], event["device"]), []).append(
                    (times["processing"], times["processed"]))
            sequence += ["downlink", "received"]
            actual = [times[stage] for stage in sequence]
            self.assertEqual(actual, sorted(actual))
            divisor = {"raw": 1, "compress": 5, "remote": 2}[task["processing"]]
            self.assertAlmostEqual(sum(s["bytes"] for s in obs["downlink_segments"]),
                                   (obs["original"]["metadata"]["data_bytes"] + divisor - 1) // divisor + obs["product"]["metadata_bytes"])
        for slots in processors.values():
            slots.sort()
            self.assertTrue(all(first[1] <= second[0] for first, second in zip(slots, slots[1:])))

    def test_audit_detects_early_processing(self):
        from astermind.engine.photo_audit import audit_photos
        item = deepcopy(self.rows["a"])
        next(e for e in item["observation"]["events"] if e["stage"] == "processing")["time_s"] = 0
        issues = audit_photos({"a": item["plan"]}, {"a": item["observation"]})
        self.assertIn(dict(task="a", reason="input_received_must_precede_processing"), issues)

    def test_ground_outage_after_planning(self):
        fault = dict(target_type="node", target_id="Shanghai-RX", start_s=100, end_s=180)
        summary, _ = run_batch(dict(requests=[request("before", at=40), request("during", at=130)], faults=[fault]))
        self.assertEqual(summary["faults"], [fault])
        self.assertEqual([(e["kind"], e["time_s"], e["target_id"]) for e in summary["fault_events"]],
                         [("fault_injected", 100, "Shanghai-RX"), ("fault_restored", 180, "Shanghai-RX")])
        before, during = summary["missions"]
        self.assertEqual(before["observation"]["status"], "received")
        self.assertEqual(during["plan"]["status"], "planned")
        self.assertEqual(during["observation"]["status"], "failed")
        self.assertIn("captured", {e["stage"] for e in during["observation"]["events"]})
        self.assertNotIn("received", {e["stage"] for e in during["observation"]["events"]})
        self.assertEqual(summary["audit"], [])

    def test_link_failure_interrupts_only_the_direct_downlink(self):
        from viz.photo_batch import fault_links
        sat, station = "SW-EO-01", "Shanghai-RX"
        link = next(e["id"] for e in fault_links("local", sat) if e["peer"] == station)
        # Disrupt the 20 Gbps downlink halfway through sending the 2.36 MB original.
        start, end = 40.0005, 55.375
        summary, _ = run_batch(dict(requests=[request("relay", at=40)],
                                    faults=[dict(target_type="link", target_id=link, start_s=start, end_s=end)]))
        self.assertEqual([e["time_s"] for e in summary["fault_events"]], [start, end])
        obs = summary["missions"][0]["observation"]
        attempts = [e for e in obs["events"] if e["stage"] == "downlink"]
        direct, relayed = attempts
        self.assertEqual(direct["path"], [sat + "/terminal", station + "/terminal"])
        self.assertGreater(len(relayed["path"]), 2)
        self.assertEqual(relayed["time_s"], start)
        self.assertEqual(max(s["end_s"] for s in obs["downlink_segments"] if s["attempt"] == direct["attempt"]), start)
        delivery = next(e for e in obs["events"] if e["stage"] == "received")
        self.assertLess(delivery["time_s"], end)
        self.assertEqual(delivery["bytes"], 1536**2 + obs["original"]["metadata_bytes"])
