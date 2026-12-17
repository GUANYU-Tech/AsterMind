"""Energy-only regressions for observation reports."""
import json
import unittest
from collections import Counter
from types import SimpleNamespace as NS

import numpy as np
from pydantic import ValidationError

from astermind.builder.config.observation import QwenVLWorkload
from astermind.builder.config.platform import (
    CPU, GPU, CommunicationSatellite, ComputeSatellite, RemoteSensingSatellite, Satellite,
)
from viz.mission_scene import MissionScene, editor_defaults
from viz.photo_batch import run_batch
from astermind.engine.energy import fleet_totals, generation, integrate
from viz.photo_energy import EnergySettings, activity, energy_report, vlm_work
from viz.tests.test_photo_batch import request


class EnergyTest(unittest.TestCase):
    def test_base_platform_power_and_device_overrides(self):
        sat = Satellite(id="mixed", energy={"platform_w": 25}, devices=[
            dict(kind="gpu", id="gpu", electrical_power_w=45, idle_power_w=5),
            dict(kind="storage", id="disk", electrical_power_w=6, heat_w=6),
            dict(kind="switch", id="switch", electrical_power_w=9),
            dict(kind="terminal", id="other", electrical_power_w=1),
        ])
        base, _, budget = sat.power_loads()
        # Explicit SSD and switch replace the corresponding host estimates.
        self.assertEqual(base["host"], 30/8 + 25)
        self.assertEqual(sum(base.values()), 25 + 5 + 6 + 9 + 1 + base["host"])
        self.assertEqual(budget, sum(base.values()) + 40)
        override = EnergySettings(by_kind={"custom": {"capacity_wh": 300, "platform_w": 40}},
                                  satellites={"mixed": {"platform_w": 50}})
        effective = override.configure(sat)
        self.assertEqual((effective.energy.capacity_wh, effective.energy.platform_w), (300, 50))
        self.assertEqual(sat.energy.platform_w, 25)
        with self.assertRaises(ValidationError):
            Satellite(id="bad", devices=[dict(kind="camera", id="camera", capture_extra_w=20)])

    def test_fleet_power_peak_uses_concurrent_load(self):
        def segment(start, end):
            return integrate(0, EnergySettings(load_efficiency=1), Counter(platform=10), {},
                             [(start, end, "camera_active", 30)], {0: 0}, 4)
        fleet = fleet_totals({"a": segment(0, 2), "b": segment(2, 4)}, 4)
        self.assertEqual(fleet["power_samples"], [[0., 50.]])
        self.assertEqual(fleet["peak_power_w"], 50)
        self.assertAlmostEqual(fleet["average_power_w"], 50)
        self.assertAlmostEqual(fleet["total_energy_wh"] * 3600, 200)
        self.assertAlmostEqual(fleet["unmet_wh"], fleet["total_energy_wh"])
        self.assertEqual(fleet["served_wh"], 0)
        overlap = fleet_totals({"a": segment(0, 3), "b": segment(2, 4)}, 4)
        self.assertEqual(overlap["peak_power_w"], 80)

    def test_imaging_only_scene_capture_and_local_processing(self):
        defaults = editor_defaults()
        scene = {k: defaults[k] for k in MissionScene.model_fields}
        imager = next(s for s in scene["shells"] if s["kind"] == "remote_sensing")
        scene["shells"] = [imager]
        for d in imager["devices"]:
            if d["kind"] == "camera":
                d.update(electrical_power_w=8, capture_extra_w=60, capture_duration_s=.25)
            if d["kind"] == "gpu":
                d.update(electrical_power_w=80, idle_power_w=10)
        job = request("crop", "local", processing_demo=dict(method="compress", duration_s=1, result_bytes=128))
        payload = dict(scenario="custom", definition=scene, requests=[job, dict(job, id="conflict")],
                       energy={"by_kind": {"remote_sensing": {"platform_w": 30}}})
        result, replay = run_batch(payload)
        self.assertEqual(result["counts"], {"received": 1, "rejected": 1})
        sat, = result["energy"]["satellites"].values()
        self.assertEqual(next(iter(replay.values()))["platform"]["energy"]["platform_w"], 30)
        parts = sat["component_wh"]
        self.assertAlmostEqual(parts["platform"]*3600, 30*scene["duration_s"])
        self.assertAlmostEqual(parts["camera"]*3600, 8*scene["duration_s"])
        self.assertAlmostEqual(parts["camera_active"]*3600, 60*.25)
        self.assertAlmostEqual(parts["gpu_active"]*3600, 70)
        self.assertGreater(parts["rf"]*3600, 4*scene["duration_s"])
        self.assertAlmostEqual(sat["total_energy_wh"], sum(parts.values()))
        self.assertAlmostEqual(sat["total_energy_wh"], (sat["unmet_wh"]+sat["served_wh"])*.924)
        self.assertAlmostEqual(sat["peak_power_w"], result["energy"]["fleet"]["peak_power_w"])

    def test_device_overlap_and_partial_power_pulse(self):
        sat = RemoteSensingSatellite(id="A", devices=[
            dict(kind="camera", id="cam", electrical_power_w=3, capture_extra_w=20, capture_duration_s=3),
            dict(kind="cpu", id="cpu", electrical_power_w=45, idle_power_w=5),
        ], energy={"platform_w": 10, "area_m2": 0})
        model = NS(platforms={"A": sat}, pose=lambda node, at: ([7000, 0, 0], np.eye(3)))
        physical = NS(pointing=model, sun_positions=[(0, (1.5e8, 0, 0))])
        tasks = [NS(id=i, processing_demo=None) for i in (1, 2)]
        observations = {i: dict(acquisition=dict(satellite="A", camera="cam"), product={}, events=[
            dict(stage="captured", time_s=i), dict(stage="processing", satellite="A", device="cpu", time_s=i),
            dict(stage="processed", time_s=i+2)]) for i in (1, 2)}
        sat_report = energy_report(physical, tasks, observations, EnergySettings(), 4, {})["satellites"]["A"]
        self.assertEqual(sat_report["power_samples"], [[0., 18.], [1., 78.]])
        self.assertAlmostEqual(sat_report["total_energy_wh"] * 3600, 18+3*78)
        self.assertAlmostEqual(sat_report["component_wh"]["cpu_active"] * 3600, 3*40)

    def test_panel_rotation_tracking_and_shadow(self):
        sun = [1.5e8, 0, 0]
        pos = [7000, 0, 0]
        self.assertEqual(generation(pos, np.eye(3), sun, "+X", 200), 200)
        self.assertEqual(generation(pos, np.eye(3), sun, "-X", 200), 0)
        tilted = [[.5, -.866, 0], [.866, .5, 0], [0, 0, 1]]
        self.assertAlmostEqual(generation(pos, tilted, sun, "+X", 200), 100)
        self.assertEqual(generation([-7000, 0, 0], tilted, sun, "tracking", 200), 0)

    def test_capacity_defaults_and_overrides(self):
        def platform(node, count):
            return ComputeSatellite(id=node, devices=[GPU(id=f"g{i}") for i in range(count)])
        model = NS(platforms={"a": platform("a", 0), "b": platform("b", 8), "c": platform("c", 2)},
                   pose=lambda node, at: ([7000, 0, 0], np.eye(3)))
        physical = NS(pointing=model, sun_positions=[(0, (1.5e8, 0, 0))])
        config = EnergySettings(satellites={"c": {"capacity_wh": 6500, "area_m2": 0}}, normal="+X")
        sats = energy_report(physical, [], {}, config, 5, {})["satellites"]
        self.assertEqual([s["capacity_wh"] for s in sats.values()], [2500, 20000, 6500])
        self.assertEqual(sats["b"]["budget_w"], 105 + 8 * (350 + 78.75))
        self.assertEqual(sats["b"]["area_m2"], np.ceil(100 * 3535 / (1361*.22*.92*.924))/100)
        self.assertEqual(sats["c"]["samples"][-1][3], 0)
        self.assertAlmostEqual(sats["b"]["samples"][-1][3], 1361 * .22 * .92 * sats["b"]["area_m2"] * 5 / 3600)
        with self.assertRaises(ValidationError):
            EnergySettings(initial_soc=.1, reserve_soc=.2)
        with self.assertRaises(ValidationError):
            EnergySettings(satellites={"b": {"capacity_wh": -3}})

    def test_host_budget_and_consumption_follow_installed_processors(self):
        cards = [GPU(id=f"g{i}", hardware_id="nvidia_h200") for i in range(8)]
        cpu = CPU(id="cpu")
        platforms = {node: ComputeSatellite(id=node, devices=devices)
                     for node, devices in [("implicit", cards), ("explicit", [*cards, cpu]), ("cpu", [cpu])]}
        model = NS(platforms=platforms, pose=lambda node, at: ([7000, 0, 0], np.eye(3)))
        physical = NS(pointing=model, sun_positions=[(0, (1.5e8, 0, 0))])
        settings = EnergySettings(presets={"cpu": "epyc-9654"})
        sats = energy_report(physical, [], {}, settings, 5, {})["satellites"]
        for node, host, processor in [("implicit", 630, 0), ("explicit", 430, 360), ("cpu", 0, 360)]:
            sat = sats[node]
            self.assertAlmostEqual(sat["component_wh"].get("host", 0), host*5/3600)
            self.assertEqual(sat["budget_w"], 105 + host + processor + sat["gpu_count"]*700)
            self.assertEqual(sat["area_m2"], np.ceil(100 * sat["budget_w"] / (1361*.22*.92*.924))/100)

    def test_compute_equipment_and_per_node_settings(self):
        def device(kind, watts=None):
            return dict(id=kind, kind=kind, electrical_power_w=watts)
        equipment = [device("laser"), device("rf"), device("camera", 8), device("sar", 9),
                     device("cpu"), device("storage", 99), device("switch", 99)]
        platforms = {k: ComputeSatellite(id=k, devices=equipment) for k in ("a", "b")}
        platforms.update(eo=RemoteSensingSatellite(id="eo"), relay=CommunicationSatellite(id="relay"))
        model = NS(platforms=platforms, pose=lambda node, at: ([7000, 0, 0], np.eye(3)))
        physical = NS(pointing=model, sun_positions=[(0, (1.5e8, 0, 0))])
        cfg = EnergySettings(platform_w=20, presets={"cpu": "epyc-9654"}, area_m2=0,
                             terminals={"laser": dict(idle_w=2, active_w=40),
                                        "rf": dict(idle_w=3, active_w=60)},
                             satellites={"b": dict(platform_w=10, capacity_wh=0)})
        row = dict(events=[dict(stage="downlink", attempt=1, path=["eo", "a", "site"])],
                   downlink_segments=[dict(start_s=0, end_s=1, attempt=1)])
        sats = energy_report(physical, [NS(id="x")], {"x": row}, cfg, 2, {})["satellites"]
        self.assertEqual(set(sats), set(platforms))
        self.assertEqual(sats["a"]["budget_w"], 20+360+40+60+8+9+99+99)
        self.assertEqual(sats["b"]["budget_w"], sats["a"]["budget_w"]-10)
        self.assertEqual(sats["b"]["served_wh"], 0)
        parts = sats["a"]["component_wh"]
        self.assertAlmostEqual(parts["laser"]*3600, 42)
        self.assertAlmostEqual(parts["rf"]*3600, 63)
        self.assertAlmostEqual(sum(parts.values())*3600, 42+63+2*(20+8+9+99+99))
        self.assertAlmostEqual(sats["eo"]["component_wh"]["laser"]*3600, 70+15)
        with self.assertRaises(ValidationError):
            EnergySettings(terminals={"laser": dict(idle_w=5, active_w=4)})

    def test_direct_supply_subsecond_burst_and_eclipse(self):
        cfg = EnergySettings(initial_soc=.5, reserve_soc=0, load_efficiency=1,
                             charge_efficiency=.8, discharge_efficiency=.5)
        out = integrate(10, cfg, Counter(platform=360), {}, [(.25, .75, "matrix", 720)],
                        {0: 720, 1: 0}, 2)
        # 0.05 Wh surplus, 0.05 Wh short during the burst, 0.1 Wh in eclipse.
        self.assertAlmostEqual(out["samples"][-1][1], 5 + .05*.8 - .15/.5)
        self.assertAlmostEqual(out["served_wh"], .3)
        self.assertAlmostEqual(out["component_wh"]["matrix"], .1)

    def test_full_and_reserve_are_explicit_curve_points(self):
        cfg = EnergySettings(initial_soc=.75, reserve_soc=.5, load_efficiency=1,
                             charge_efficiency=1, discharge_efficiency=1)
        out = integrate(1, cfg, Counter(platform=3600), {}, [], {0: 7200, 1: 0}, 2)
        self.assertEqual(out["samples"][1][:2], [.25, 1])
        self.assertEqual(out["samples"][-2][:2], [1.5, .5])
        self.assertEqual((out["curtailed_wh"], out["unmet_wh"], out["served_wh"]), (.75, .5, 1.5))
        self.assertEqual(out["samples"][-1], [2, .5, 2., 2., 1.5])
        self.assertEqual(out["samples"][-2][-1], 1.5)

    def test_shared_qwen_batch_and_relay_flows(self):
        gpu = GPU(id="g", hardware_id="nvidia_h200")
        platforms = {"A": ComputeSatellite(id="A", devices=(gpu,)), "B": ComputeSatellite(id="B")}
        jobs, observations, items = [], {}, []
        for i in (1, 3):
            demo = NS(qwen_vl=QwenVLWorkload(prompt_tokens=16, output_tokens=i))
            product = dict(model_id="Qwen/Qwen2.5-VL-3B-Instruct", model_input=dict(model_image_px=448))
            jobs.append(NS(id=str(i), processing_demo=demo))
            items.append((demo, product))
            events = [dict(stage="processing", satellite="A", device="g", time_s=0, gpu_batch_id="shared"),
                      dict(stage="processed", time_s=3),
                      dict(stage="downlink", attempt=1, path=["A/terminal", "B/terminal", "site/terminal"])]
            for t, phase in enumerate(("vision_encoding", "prefill", "decode")):
                events.append(dict(stage=phase, time_s=t, duration_s=1))
            observations[str(i)] = dict(product=product, events=events,
                                         downlink_segments=[dict(start_s=3, end_s=4, attempt=1)])
        loads = activity(jobs, observations, platforms)
        platforms["B"] = CommunicationSatellite(id="B")
        filtered = activity(jobs, observations, platforms)
        self.assertEqual(filtered, loads)
        totals = vlm_work(items)
        self.assertAlmostEqual(sum(w for _, _, k, w in loads["A"] if k == "matrix"),
                               sum(counts[0] for counts in totals.values()) * .52e-12)
        self.assertEqual(loads["B"], [(3, 4, "laser", 1), (3, 4, "rf", 1)])
        self.assertEqual(sum(k == "laser" for _, _, k, _ in loads["A"]), 1)

    def test_earthdial_energy_is_observational(self):
        defaults = editor_defaults()
        definition = {field: defaults[field] for field in MissionScene.model_fields}
        imager = next(s for s in definition["shells"] if s["kind"] == "remote_sensing")
        next(d for d in imager["devices"] if d["kind"] == "camera").update(bands=1, pixels=1024)
        compute = next(s for s in definition["shells"] if s["kind"] == "compute")
        next(d for d in compute["devices"] if d["kind"] == "gpu")["hardware_id"] = "nvidia_h200"
        job = request("earthdial", "remote", target=dict(name="Shanghai", lat_deg=30.274, lon_deg=120.155),
                      processing_demo=dict(method="vlm", result_bytes=128,
                                           earthdial=dict(prompt_tokens=32, output_tokens=32)))
        del job["yaw_pitch_roll_deg"]
        payload = dict(scenario="custom", definition=definition, requests=[job])
        reference, frames = run_batch(dict(payload, energy=None))
        result, replay = run_batch(dict(payload, energy={"capacity_wh": 1, "presets": {"GPU-C": "h200-sxm"}}))
        self.assertNotIn("energy", reference)
        self.assertEqual(result["counts"], {"received": 1})
        # Only the supply settings differ. Every kinematic frame and device must match.
        self.assertEqual(frames.keys(), replay.keys())
        for node, entry in replay.items():
            supply = entry["platform"]["energy"]
            self.assertEqual(supply["capacity_wh"], 1)
            self.assertIsNone(frames[node]["platform"]["energy"]["capacity_wh"])
            self.assertEqual(entry, {**frames[node], "platform": {**frames[node]["platform"], "energy": supply}})
        for key in ("missions", "counts", "audit", "fault_events"):
            self.assertEqual(result[key], reference[key])
        energy = json.loads(json.dumps(result["energy"], allow_nan=False))
        self.assertEqual(set(energy["satellites"]), set(replay))
        self.assertEqual({s["kind"] for s in energy["satellites"].values()},
                         {"communication", "compute", "remote_sensing"})
        sat = next(v for v in energy["satellites"].values() if "matrix" in v["component_wh"])
        self.assertGreater(sat["component_wh"]["matrix"], 0)
        self.assertGreater(sat["component_wh"]["memory"], 0)
        self.assertEqual(sat["samples"][0], [0, .8, 0, 0, 0])
        self.assertEqual(sat["samples"][-1][0], result["duration_s"])
        self.assertAlmostEqual(sat["samples"][-1][2], sat["served_wh"] + sat["unmet_wh"])
        self.assertTrue(all(a[0] < b[0] and a[2] <= b[2] for a,b in zip(sat["samples"], sat["samples"][1:])))
