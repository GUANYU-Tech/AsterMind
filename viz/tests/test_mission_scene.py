import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from viz import photo_batch, photo_records
from viz.mission_scene import MissionScene, editor_defaults, mission_network


def definition():
    data = editor_defaults()
    return {**{key: data[key] for key in MissionScene.model_fields}, "direct_with_backbone": False}


def request(operation="remote"):
    return dict(id="hangzhou", target=dict(name="HZ",lat_deg=30.274,lon_deg=120.155),
                capture_s=95, ground_station="Shanghai-RX", processing=operation)


def short_network(manifest, grid, folder):
    from astermind.builder.orbit import load_orbit_trace
    from astermind.builder.physical.network import run_network_experiment
    from astermind.engine import NetworkSpec, NetworkState

    sites = manifest["ground_ingresses"]
    manifest["network"] = mission_network(manifest["network"]["nodes"], manifest["elements"], sites,
                                          grid, manifest["time"]["duration_s"], manifest["time"]["step_s"])
    run_network_experiment(manifest, folder, _workers=1, export_mode="core")
    return NetworkState(load_orbit_trace(Path(folder) / "orbit_trace/trace_manifest.json"),
                        NetworkSpec.from_value(manifest["network"]), sites)


class MissionSceneTest(unittest.TestCase):
    def test_imported_catalog_reuses_the_default_shanghai_station(self):
        data = editor_defaults()
        shanghai, = data["stations"]
        self.assertEqual([s for s in data["station_catalog"] if "Shanghai" in s["ingress_id"]], [shanghai])
        self.assertIsNot(next(s for s in data["station_catalog"] if s == shanghai), shanghai)

    def test_effective_directional_rates_in_new_and_custom_scenes(self):
        from astermind.builder.physical.network import prepare_mission_network

        scene = definition()
        scene.update(duration_s=6, direct_with_backbone=True)
        self.assertEqual(scene.pop("link_rates"), dict(ground_uplink_gbps=10, ground_downlink_gbps=20,
                                                      optical_terminal_gbps=200))
        for up, down, optical in [(10, 20, 200), (3, 1, .125)]:
            with self.subTest(up=up), tempfile.TemporaryDirectory() as folder:
                if up == 3:
                    scene["link_rates"] = dict(ground_uplink_gbps=up, ground_downlink_gbps=down,
                                               optical_terminal_gbps=optical)
                manifest = MissionScene.model_validate(scene).manifest()
                net, _ = prepare_mission_network(manifest, folder)
                edges = [e for e in net.edges if net.link_at(e["link_id"], 4)["state"] == "UP"]
                rf = next(e for e in edges if e["kind"] == "sgl")
                a, b = rf["endpoint_a"], rf["endpoint_b"]
                ground, sat = (a, b) if net.nodes[a].role == "ground" else (b, a)
                self.assertEqual(net.directional_attributes(rf, ground, sat, 4)["bandwidth_bps"], up * 1e9)
                self.assertEqual(net.directional_attributes(rf, sat, ground, 4)["bandwidth_bps"], down * 1e9)
                laser = next(e for e in edges if e["kind"] == "cross_layer")
                spec = net.spec.link_profiles[laser["profile_id"]]
                self.assertEqual(spec.bandwidth_bps, optical * 1e9)
                self.assertEqual(spec.islsim_config["tx"]["baud_rate_ghz"], 20)
                self.assertEqual(spec.setup_time_s, 2)
                self.assertEqual(net.spec.link_profiles["sgl"].setup_time_s, .1)
                budget = net.directional_attributes(laser, laser["endpoint_a"], laser["endpoint_b"], 4)
                self.assertEqual(budget["capacity_model"], "islsim")
                self.assertGreater(budget["bandwidth_bps"], 0)
                self.assertLessEqual(budget["bandwidth_bps"], optical * 1e9)

    def test_station_antennas_bound_simultaneous_contacts(self):
        from astermind.builder.physical.network import prepare_mission_network
        scene = definition()
        scene.update(duration_s=6, direct_with_backbone=True)
        for limit in (0, 1, 2):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as folder:
                scene["stations"][0]["terminal_count"] = limit
                manifest = MissionScene.model_validate(scene).manifest()
                net, _ = prepare_mission_network(manifest, folder)
                station = scene["stations"][0]["ingress_id"]
                rows = [e for e in net.snapshot(4)["links"] if e["kind"] == "sgl" and e["state"] == "UP"]
                self.assertEqual(len(rows), limit)
                self.assertEqual(net.nodes[station].sgl_terminals, limit)
        scene["stations"][0]["terminal_count"] = -1
        with self.assertRaises(ValueError):
            MissionScene.model_validate(scene)

    def test_editor_and_physical_input_use_the_selected_pointing_loss(self):
        from astermind.builder.physical.network_inputs import snapshot_network_input

        data = definition()
        self.assertIs(data.pop("dynamic_islsim_pointing_loss"), True)
        default = MissionScene.model_validate(data).manifest()
        self.assertIs(default["network"].pop("dynamic_islsim_pointing_loss"), True)
        self.assertIs(snapshot_network_input(default)["network"]["dynamic_islsim_pointing_loss"], True)
        data["dynamic_islsim_pointing_loss"] = False
        disabled = MissionScene.model_validate(data).manifest()
        self.assertIs(snapshot_network_input(disabled)["network"]["dynamic_islsim_pointing_loss"], False)

    def test_template_and_individual_installations_build_the_physical_network(self):
        data = definition()
        shell = data["shells"][0]
        shell.update(planes=2, satellites_per_plane=2, walker_phase=1, altitude_km=600)
        shell["overrides"]["EO-02-02"] = [d for d in shell["devices"] if d["kind"]!="camera"]
        data["stations"].append(dict(ingress_id="Test",lat_deg=-10,lon_deg=50))
        manifest = MissionScene.model_validate(data).manifest()
        nodes = {n["node_id"]:n for n in manifest["network"]["nodes"]}
        self.assertEqual(len(manifest["elements"]["satellites"]),6)
        self.assertNotIn("camera",[d["kind"] for d in nodes["EO-02-02"]["platform"]["devices"]])
        self.assertIn("camera",[d["kind"] for d in nodes["EO-01-01"]["platform"]["devices"]])
        peers = {e["peer"] for e in photo_batch.fault_links("custom","COM-01-01",data)}
        self.assertTrue({"Test","EO-01-01","CPU-01-01"} <= peers)
        self.assertNotIn("EO-02-02", peers)

    def test_access_ports_are_exclusive_and_grid_ports_stay_reserved(self):
        data = definition()
        data["duration_s"] = 8
        data["shells"][0]["satellites_per_plane"] = 2
        m = MissionScene.model_validate(data).manifest()
        # Put both imagers and the compute satellite in range of the same relay.
        elements = m["elements"]
        second = next(row for row in elements["satellites"] if row["satellite_id"] == "EO-01-02")
        second["mean_anomaly_deg"] = (second["mean_anomaly_deg"] - 179) % 360
        with tempfile.TemporaryDirectory() as folder:
            net = short_network(m, (1, 1), folder)
            clients = {"EO-01-01", "EO-01-02", "CPU-01-01"}
            access = [e for e in net.snapshot(4)["links"] if e["kind"] == "cross_layer"]
            self.assertEqual({e["endpoint_a"] if e["endpoint_b"]=="COM-01-01" else e["endpoint_b"]
                              for e in access}, clients)
            up = [e for e in access if e["state"] == "UP"]
            self.assertEqual(len(up), 2)
            relay_ports = {e["terminal_pair"][0 if e["endpoint_a"]=="COM-01-01" else 1] for e in up}
            self.assertEqual(relay_ports, {"ACCESS-1", "ACCESS-2"})
            self.assertEqual([e["reason"] for e in access if e["state"] == "DOWN"], ["terminal_unavailable"])
            waiting = next(e["link_id"] for e in access if e["state"] == "DOWN")
            fault = dict(target_type="link", target_id=up[0]["link_id"], start_s=5, end_s=8)
            net.observe_fault(0, fault, 5)
            for at, state in [(5, "SETTING_UP"), (7, "UP")]:
                link = next(e for e in net.snapshot(at)["links"] if e["link_id"] == waiting)
                self.assertEqual(link["state"], state)
            self.assertFalse(any(e["endpoint_a"] in clients and e["endpoint_b"] in clients for e in net.edges))
            self.assertFalse(net.route_node_allowed("EO-01-02", "CPU-01-01", "Shanghai-RX"))
            lasers = net.pointing.terminals("COM-01-01", "laser")
            for role in ("forward", "aft", "left", "right"):
                self.assertEqual([d.grid_port for d in lasers if net.pointing.port_matches("COM-01-01", d, role)], [role])

    def test_offload_traverses_grid_when_clients_use_different_relays(self):
        data = definition()
        data["duration_s"] = 12
        relay = next(shell for shell in data["shells"] if shell["kind"] == "communication")
        relay["satellites_per_plane"] = 2
        m = MissionScene.model_validate(data).manifest()
        offsets = {"COM-01-01": 0, "EO-01-01": .5, "CPU-01-01": 3.5, "COM-01-02": 4}
        for row in m["elements"]["satellites"]:
            row["mean_anomaly_deg"] = 32 + offsets[row["satellite_id"]]
        with tempfile.TemporaryDirectory() as folder:
            net = short_network(m, (1, 2), folder)
            _, hops = net.transfer("EO-01-01", "CPU-01-01", 4, 2_359_487, "min_hops")
            self.assertEqual([hop["target_node_id"] for hop in hops], ["COM-01-01", "COM-01-02", "CPU-01-01"])
            grid = next(e for e in net.snapshot(4)["links"] if e["kind"] == "communication_isl")
            self.assertEqual(tuple(grid["terminal_pair"]), ("GRID-F", "GRID-A"))

    def test_access_screen_keeps_a_later_contact_and_omits_an_unreachable_relay(self):
        from types import SimpleNamespace

        kinds = {"camera": "remote_sensing", "early": "communication",
                 "late": "communication", "far": "communication"}
        nodes = [dict(node_id=n, role="communication", platform=dict(kind=k, devices=[dict(kind="laser")]))
                 for n, k in kinds.items()]
        samples = [SimpleNamespace(time_s=t, satellite_id=n, position_teme_km=(x, 0, 0))
                   for t in (0, 2, 4) for n, x in
                   (("camera", 0), ("early", 3999+t), ("late", 4002-t), ("far", 4010))]
        with patch("viz.mission_scene.propagate_sgp4_teme", return_value=SimpleNamespace(samples=samples)):
            network = mission_network(nodes, {"satellites": list(kinds)}, [], (1, 3), 4, 2)
        self.assertEqual(network["relay_access_pairs"], [("camera", "early"), ("camera", "late")])

    def test_preconfigured_faults_are_archived_with_custom_scene_and_events(self):
        data = definition()
        data["dynamic_islsim_pointing_loss"] = False
        with tempfile.TemporaryDirectory() as folder, patch.object(photo_records,"RUNTIME",Path(folder)):
            source = photo_batch.save(dict(scenario="custom",definition=data,requests=[request()]))
            self.assertEqual(source["counts"],{"received":1})
            cmd = source["missions"][0]["plan"]["command"]
            self.assertEqual((cmd["satellite"],cmd["compute_satellite"]),("EO-01-01","CPU-01-01"))
            self.assertEqual(source["missions"][0]["plan"]["stages"]["offload"]["path"],
                             ["EO-01-01", "COM-01-01", "CPU-01-01"])
            self.assertNotEqual(tuple(cmd["yaw_pitch_roll_deg"]),(0,0,0))
            link = photo_batch.fault_links("custom","Shanghai-RX",data)[0]["id"]
            faults = [dict(target_type="link", target_id=link, start_s=10, end_s=11),
                      dict(target_type="node", target_id="Shanghai-RX", start_s=90.25, end_s=179.999)]
            run = photo_batch.save(dict(scenario="custom",definition=data,requests=[request()],faults=faults))
            replay = photo_batch.lookup(run["id"])
            self.assertEqual(replay["faults"],faults)
            self.assertEqual(replay["definition"],source["definition"])
            self.assertIs(replay["dynamic_islsim_pointing_loss"], False)
            self.assertEqual(replay["counts"],{"failed":1})
            self.assertEqual([(e["kind"], e["target_id"], e["time_s"]) for e in replay["fault_events"]],
                             [("fault_injected",link,10),("fault_restored",link,11),
                              ("fault_injected","Shanghai-RX",90.25),("fault_restored","Shanghai-RX",179.999)])
            self.assertEqual({r["kind"] for r in photo_records.mission_catalog()},{"custom","fault"})

    def test_parallel_physics_matches_serial_terminal_history(self):
        import errno
        import socket
        from contextlib import closing
        from astermind.builder.orbit.sgp4.mission_parallel import MissionOrbitWork
        from astermind.builder.physical.network import prepare_mission_network

        data = definition()
        data.update(duration_s=12, direct_with_backbone=True)
        scene = MissionScene.model_validate(data)
        with tempfile.TemporaryDirectory() as folder, closing(MissionOrbitWork(folder, workers=2)) as workers:
            reference, _ = prepare_mission_network(scene.manifest(), folder)
            # The web service's WSL-mounted scratch directory rejects filesystem sockets.
            with patch.object(socket.socket, "bind", side_effect=OSError(errno.EOPNOTSUPP, "unsupported bind")):
                actual, timing = prepare_mission_network(scene.manifest(orbit_work=workers), folder, orbit_work=workers)
            self.assertEqual(timing["position_samples"], 21)
            self.assertEqual(timing["transformed_satellite_samples"], 21)
            self.assertEqual(timing["offline_workers"], min(2, workers.limit))
            self.assertEqual(actual.edges, reference.edges)
            self.assertEqual(actual.trace.trace_id, reference.trace.trace_id)
            self.assertEqual(actual.trace.ephemeris_samples, reference.trace.ephemeris_samples)
            self.assertEqual(actual.sun_positions, reference.sun_positions)
            self.assertEqual(actual.eligibility, reference.eligibility)
            self.assertEqual(actual.link_frames, reference.link_frames)
            self.assertEqual(actual.events, reference.events)

    def test_range_screen_preserves_subsample_pat_and_uncertain_budget(self):
        import numpy as np
        from collections import Counter
        from astermind.builder.orbit.sgp4.mission_pointing import _screened
        from astermind.engine.state.pointing import PointingModel

        class OpticalHead:
            sample_hold = False
            changes = PointingModel.changes
            probe_times = PointingModel.probe_times
            times = np.arange(0., 12.1, 1.3)
            command_times = {"eo": (4.8,)}

            def probe_options(self, edge, times):
                pair = (("camera-head", "relay-head"),)
                return [(pair, pair, None) if 4.31 <= t < 7.93 else ((), (), "off_axis") for t in times]

        model = OpticalHead()
        edge = dict(endpoint_a="eo", endpoint_b="relay")
        times = np.arange(0., 13., 2.)
        windows = [dict(start_s=0., end_s=12.)]
        pos = dict(eo=np.zeros((1, 3)), relay=np.zeros((len(times), 3)))
        pos["relay"][:, 0] = (120, 95, 60, 70, 80, 120, 60)
        rules = (100, (90., 91.))
        counts = Counter()
        _, _, rows = _screened(model, edge, windows, times, pos, rules, counts)
        reference = sorted(set(model.changes(edge, 0., 12.)))
        self.assertEqual([t for t, *_ in rows if t % 2],
                         [next(t for t in reference if abs(t-boundary) < 1e-6) for boundary in (4.31, 7.93)])
        self.assertEqual([r[1] for r in rows], ["out_of_range", "link_budget_infeasible", "off_axis",
                                               None, "off_axis", "out_of_range"])
        self.assertEqual(counts["range_or_budget_blocked_intervals"], 3)
        pos["relay"][2, 0] = 90.5
        self.assertIsNone(_screened(model, edge, windows, times, pos, rules, Counter()))
        pos["relay"][:, 0] = 120.
        with patch.object(model, "probe_options", side_effect=AssertionError("unreachable optical head")):
            for sample_hold in (False, True):
                model.sample_hold = sample_hold
                self.assertEqual(_screened(model, edge, windows, times, pos, rules, Counter())[2],
                                 ((0., "out_of_range", None, None),))

    def test_direct_and_fallback_paths_in_executed_transfers(self):
        eo, cpu, relay, site = "EO-01-01", "CPU-01-01", "COM-01-01", "Shanghai-RX"
        for backbone, compute_rf, fail_optical in ((False, False, False), (True, True, False), (True, True, True)):
            with self.subTest(backbone=backbone, compute_rf=compute_rf, fail_optical=fail_optical):
                scene = definition()
                scene["direct_with_backbone"] = True
                if not backbone:
                    scene["shells"] = [s for s in scene["shells"] if s["kind"] != "communication"]
                if not compute_rf:
                    cpu_shell = next(s for s in scene["shells"] if s["kind"] == "compute")
                    cpu_shell["devices"] = [d for d in cpu_shell["devices"] if d["kind"] != "rf"]
                faults = [dict(target_type="link", target_id=f"cross_layer:{cpu}:{eo}", start_s=15, end_s=179)] if fail_optical else []
                result, _ = photo_batch.run_batch(dict(scenario="custom", definition=scene, requests=[request()], faults=faults))
                self.assertEqual(result["counts"], {"received": 1})
                self.assertFalse(result["audit"])
                events = result["missions"][0]["observation"]["events"]
                paths = {e["stage"]: [n.split("/")[0] for n in e["path"]] for e in events if e.get("path")}
                self.assertEqual(paths["uplink"], [site, eo])
                self.assertEqual(paths["offload"], [eo, relay, cpu] if fail_optical else [eo, cpu])
                self.assertEqual(paths["downlink"], [cpu, site] if compute_rf else [cpu, eo, site])

    def test_only_a_relay_can_reach_an_imager_without_ground_rf(self):
        data = definition()
        data["direct_with_backbone"] = True
        data["shells"] = [s for s in data["shells"] if s["kind"] != "compute"]
        imager = data["shells"][0]
        imager["devices"] = [d for d in imager["devices"] if d["kind"] != "rf"]
        def run():
            return photo_batch.run_batch(dict(scenario="custom", definition=data, requests=[request("raw")]))[0]
        relayed = run()["missions"][0]
        self.assertEqual(relayed["observation"]["status"], "received")
        self.assertEqual(relayed["plan"]["stages"]["uplink"]["path"], ["Shanghai-RX","COM-01-01","EO-01-01"])
        data["shells"] = [imager]
        self.assertEqual(run()["missions"][0]["plan"]["reason"], "no_uplink_window")

    def test_raw_image_uses_relay_for_both_legs_when_a_compute_peer_is_in_range(self):
        scene = definition()
        scene["direct_with_backbone"] = True
        for shell in scene["shells"]:
            if shell["kind"] != "communication":
                shell["devices"] = [d for d in shell["devices"] if d["kind"] != "rf"]
        batch = dict(scenario="custom", definition=scene, requests=[request("raw")])
        result, _ = photo_batch.run_batch(batch)
        self.assertEqual(result["counts"], {"received": 1})
        stages = result["missions"][0]["plan"]["stages"]
        self.assertEqual(stages["uplink"]["path"], ["Shanghai-RX", "COM-01-01", "EO-01-01"])
        self.assertEqual(stages["downlink"]["path"], list(reversed(stages["uplink"]["path"])))

    def test_missing_camera_rejects_request(self):
        data = definition()
        shell = data["shells"][0]
        shell["overrides"]["EO-01-01"] = [d for d in shell["devices"] if d["kind"]!="camera"]
        summary,_ = photo_batch.run_batch(dict(scenario="custom",definition=data,requests=[request("raw")]))
        self.assertEqual(summary["missions"][0]["plan"]["reason"],"no_camera")
