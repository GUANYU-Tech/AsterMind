"""Energy-only regressions for observation reports."""
import json
import unittest
from collections import Counter
from types import SimpleNamespace as NS

import numpy as np
from pydantic import ValidationError

from astermind.builder.config.observation import QwenVLWorkload
from astermind.builder.config.platform import GPU
from viz.mission_scene import MissionScene, editor_defaults
from viz.photo_batch import run_batch
from viz.photo_energy import EnergySettings, activity, energy_report, generation, integrate, vlm_work
from viz.tests.test_photo_batch import request


class EnergyTest(unittest.TestCase):
    def test_panel_rotation_tracking_and_shadow(self):
        sun = [1.5e8, 0, 0]
        pos = [7000, 0, 0]
        self.assertEqual(generation(pos, np.eye(3), sun, "+X", 200), 200)
        self.assertEqual(generation(pos, np.eye(3), sun, "-X", 200), 0)
        tilted = [[.5, -.866, 0], [.866, .5, 0], [0, 0, 1]]
        self.assertAlmostEqual(generation(pos, tilted, sun, "+X", 200), 100)
        self.assertEqual(generation([-7000, 0, 0], tilted, sun, "tracking", 200), 0)

    def test_capacity_defaults_and_overrides(self):
        def platform(count):
            return NS(kind="compute", devices=[GPU(id=f"g{i}") for i in range(count)], attitude=NS(samples=[]))
        model = NS(platforms={"a": platform(0), "b": platform(8), "c": platform(2)},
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
        cpu = NS(kind="cpu", id="cpu")
        platforms = {node: NS(kind="compute", devices=devices, attitude=NS(samples=[]))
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
            return NS(id=kind, kind=kind, electrical_power_w=watts)
        equipment = [device("laser"), device("rf"), device("camera", 8), device("sar", 9),
                     device("cpu"), device("storage", 99), device("switch", 99)]
        star = NS(kind="compute", devices=equipment, attitude=NS(samples=[]))
        platforms = {"a": star, "b": star, "eo": NS(kind="remote_sensing"), "relay": NS(kind="communication")}
        model = NS(platforms=platforms, pose=lambda node, at: ([7000, 0, 0], np.eye(3)))
        physical = NS(pointing=model, sun_positions=[(0, (1.5e8, 0, 0))])
        cfg = EnergySettings(platform_w=20, presets={"cpu": "epyc-9654"}, area_m2=0,
                             terminals={"laser": dict(idle_w=2, active_w=40),
                                        "rf": dict(idle_w=3, active_w=60)},
                             satellites={"b": dict(platform_w=10, capacity_wh=0)})
        row = dict(events=[dict(stage="downlink", attempt=1, path=["eo", "a", "site"])],
                   downlink_segments=[dict(start_s=0, end_s=1, attempt=1)])
        sats = energy_report(physical, [NS(id="x")], {"x": row}, cfg, 2, {})["satellites"]
        self.assertEqual(set(sats), {"a", "b"})
        self.assertEqual(sats["a"]["budget_w"], 20+360+40+60+8+9)
        self.assertEqual(sats["b"]["budget_w"], sats["a"]["budget_w"]-10)
        self.assertEqual(sats["b"]["served_wh"], 0)
        parts = sats["a"]["component_wh"]
        self.assertAlmostEqual(parts["laser"]*3600, 42)
        self.assertAlmostEqual(parts["rf"]*3600, 63)
        self.assertAlmostEqual(sum(parts.values())*3600, 42+63+2*(20+8+9))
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
        platforms = {"A": NS(kind="compute", devices=(gpu,)), "B": NS(kind="compute", devices=())}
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
        platforms["B"].kind = "communication"
        filtered = activity(jobs, observations, platforms)
        self.assertNotIn("B", filtered)
        self.assertEqual(filtered["A"], loads["A"])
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
        self.assertEqual(frames, replay)
        for key in ("missions", "counts", "audit", "fault_events"):
            self.assertEqual(result[key], reference[key])
        energy = json.loads(json.dumps(result["energy"], allow_nan=False))
        self.assertTrue(all(k.startswith("CPU-") for k in energy["satellites"]))
        sat = next(v for v in energy["satellites"].values() if "matrix" in v["component_wh"])
        self.assertGreater(sat["component_wh"]["matrix"], 0)
        self.assertGreater(sat["component_wh"]["memory"], 0)
        self.assertEqual(sat["samples"][0], [0, .8, 0, 0, 0])
        self.assertEqual(sat["samples"][-1][0], result["duration_s"])
        self.assertAlmostEqual(sat["samples"][-1][2], sat["served_wh"] + sat["unmet_wh"])
        self.assertTrue(all(a[0] < b[0] and a[2] <= b[2] for a,b in zip(sat["samples"], sat["samples"][1:])))
