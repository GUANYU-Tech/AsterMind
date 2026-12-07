import importlib.util
import math
from unittest import TestCase, skipUnless

from astermind.builder.config.platform import GPU, ComputeSatellite, LaserTerminal, RemoteSensingSatellite, read_platform
from astermind.builder.config.network import NetworkNodeSpec


def steerable_laser(**overrides):
    from astermind.builder.config.platform import CONDOR_MK3_FIELD_OF_REGARD
    values = dict(id="head", grid_port="forward", mount={"axis": (1,0,0)},
                  gimbal=dict(**CONDOR_MK3_FIELD_OF_REGARD, elevation_pole_body=(0,0,1),
                              azimuth_rate_deg_s=1., elevation_rate_deg_s=1.),
                  fine_pointing=dict(coarse_error_urad=30., correction_range_urad=50., residual_error_urad=2.,
                                     acquisition_half_angle_urad=100., allowed_error_urad=5.))
    return LaserTerminal(**{**values, **overrides})


class AssemblyTests(TestCase):
    def test_optional_laser_limits_and_legacy_round_trip(self):
        from astermind.builder.config.platform import RFTerminal
        import numpy as np

        head = LaserTerminal(id="head", mount={"axis": (0,0,1)})
        self.assertTrue(head.gimbal.continuous_azimuth)
        self.assertIsNone(head.gimbal.elevation_deg)
        self.assertIsNone(head.gimbal.initial_az_el_deg)
        self.assertTrue(np.isinf(head.gimbal.rates).all())
        self.assertAlmostEqual(np.dot(head.mount.axis, head.gimbal.elevation_pole_body), 0.)
        partial = LaserTerminal(id="head", gimbal={"azimuth_deg": [None,45], "elevation_rate_deg_s": 2})
        self.assertEqual(partial.gimbal.travel[0], (-180.,45.))
        self.assertEqual(partial.gimbal.rates, (math.inf,2.))
        self.assertEqual(LaserTerminal.model_validate_json(partial.model_dump_json()), partial)
        legacy = LaserTerminal(id="head", track_deg=20)
        self.assertEqual((legacy.capture_deg,legacy.track_deg,legacy.max_track_deg_s), (10,20,30))
        self.assertIsNone(legacy.gimbal)
        self.assertEqual(LaserTerminal.model_validate_json(legacy.model_dump_json()), legacy)
        self.assertIsNotNone(RFTerminal(id="radio").track_deg)

    def test_unlimited_azimuth_crosses_signed_meridian(self):
        import numpy as np
        from astermind.engine.state.pointing import gimbal_motion, gimbal_error_urad

        dev = LaserTerminal(id="head", gimbal={"azimuth_rate_deg_s": 2})
        demand = np.array([[179.,0.],[-179.,20.],[-177.,-20.]])
        actual = gimbal_motion(dev.gimbal, demand, np.arange(3))
        np.testing.assert_allclose(actual[:,0], [179.,181.,183.])
        np.testing.assert_allclose(gimbal_error_urad(demand, actual), 0., atol=1e-8)

    def test_gimbal_travel_capture_and_residual_use_distinct_units(self):
        import numpy as np
        from astermind.engine.state.pointing import terminal_limits

        def evaluate(head, az, el, radius=0.):
            a, e = np.radians([az,el])
            ray = np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)])
            cap, failures = terminal_limits(head, radius, ray, ray, ray, 1.)
            return bool(cap), [k for k,v in failures if v]

        dev = steerable_laser()
        for az, el in ((140,0),(-175,-60),(175,85)):
            self.assertEqual(evaluate(dev,az,el), (True, []))
        self.assertIn("azimuth_limit", evaluate(dev,176,0)[1])
        self.assertIn("elevation_limit", evaluate(dev,0,-61)[1])
        mounted = steerable_laser(mount=dict(axis=(1,0,0),position_m=(.55,0,0)))
        self.assertIn("body_occluded",evaluate(mounted,170,0,.5)[1])
        fine = dev.fine_pointing.model_dump()
        self.assertIn("fine_pointing_error",evaluate(steerable_laser(fine_pointing={**fine,"residual_error_urad":6}),0,0)[1])
        self.assertEqual(evaluate(steerable_laser(fine_pointing={**fine,"acquisition_half_angle_urad":20}),0,0),(False,[]))
        with self.assertRaisesRegex(ValueError,"perpendicular"):
            steerable_laser(mount=dict(axis=(0,0,1)))

    def test_signed_hard_stops_and_cold_start_limit_actual_head_travel(self):
        import numpy as np
        from astermind.engine.state.pointing import gimbal_error_urad, gimbal_motion

        dev = steerable_laser()
        demand = np.array([[174.,0.],[-174.,0.],[-174.,0.]])
        actual = gimbal_motion(dev.gimbal, demand, np.array([0.,1.,2.]))
        np.testing.assert_array_equal(actual[:,0],[174.,173.,172.])
        self.assertGreater(gimbal_error_urad(demand,actual)[1],100000.)
        cold = dev.gimbal.model_copy(update={"initial_az_el_deg": (0.,0.)})
        np.testing.assert_array_equal(gimbal_motion(cold, demand, np.array([0.,1.,2.]))[:,0],[0.,-1.,-2.])
    def test_installed_inventory_supplies_default_cell_hardware_and_counts(self):
        from astermind.builder.scene import SceneDeployment, _default_layout

        cards = {"s": [{"hardware_id": "nvidia_h200"}] * 2}
        layout = _default_layout(SceneDeployment(), ["s"], cards)
        self.assertEqual(layout.satellite_gpus, {"s": 2})
        self.assertEqual(layout.deployment.hardware_id, "nvidia_h200")
        self.assertEqual(layout.deployment.hardware, "configs/hardware/nvidia_h200.yaml")
        legacy = _default_layout(SceneDeployment(), ["s"], {})
        self.assertEqual(legacy.deployment.hardware_id, "nvidia_a800")
        self.assertEqual(legacy.satellite_gpus, {"s": 1})

    def test_cell_uses_the_installed_gpu_profile(self):
        import json
        from pathlib import Path
        from astermind.builder.config import SimulationConfig

        raw = json.loads((Path(__file__).resolve().parents[3] /
                          "examples/native/tp2_two_satellites.json").read_text())
        endpoint = next(d for d in raw["physical"]["devices"] if d["kind"] == "gpu")
        owner = next(s for s in raw["physical"]["satellites"] if s["id"] == endpoint["satellite"])
        gpu = {"kind": "gpu", "id": "installed-card", "hardware_id": raw["cells"][0].get("hardware_id", "nvidia_a800")}
        owner["devices"] = [gpu]
        endpoint["device_id"] = gpu["id"]
        graph = SimulationConfig.model_validate(raw).topology()
        self.assertIn(GPU(**gpu), graph.satellites[owner["id"]].devices)
        gpu["hardware_id"] = "other-gpu"
        with self.assertRaisesRegex(ValueError, "installed GPU"):
            SimulationConfig.model_validate(raw).topology()

    def test_devices_share_static_loads(self):
        from astermind.builder.config import Device, Satellite

        kinds = ("cpu", "gpu", "rf", "laser", "camera", "sar", "storage", "switch", "terminal")
        sat = Satellite(id="s", devices=[dict(id=k, kind=k, electrical_power_w=3, heat_w=0) for k in kinds])
        for device in sat.devices:
            self.assertIsInstance(device, Device)
            self.assertEqual((device.electrical_power_w, device.heat_w), (3, 0))
            self.assertNotIn("modes", device.model_dump())
        self.assertEqual(read_platform(sat.model_dump()), sat)
        self.assertIsNone(GPU(id="g").electrical_power_w)
        for key in ("heat_w", "electrical_power_w"):
            for invalid in (-1, math.nan, math.inf):
                with self.assertRaises(ValueError):
                    GPU(id="g", **{key: invalid})
        old = GPU(id="g", modes=[{"name":"a", "electrical_power_w":2, "heat_w":0},
                                 {"name":"b", "electrical_power_w":4, "heat_w":0}])
        self.assertEqual((old.electrical_power_w, old.heat_w), (None, 0))

    def test_flat_and_mounted_share_one_inventory_and_preserve_routing_keys(self):
        from astermind.builder.config import NetworkEndpoint, SimulationConfig
        from astermind.builder.config.platform import GenericTerminal
        from astermind.builder.models import Scenario
        from astermind.builder.topology import PhysicalTopology

        physical = {"satellites": [{"id": "s", "devices": [
            {"id": "gpu", "kind": "gpu", "electrical_power_w": 14},
            {"id": "lens", "kind": "camera"}, {"id": "optic", "kind": "laser"}]}],
            "devices": [{"id": "s/optic", "kind": "terminal", "satellite": "s", "max_external_links": 3},
                        {"id": "legacy", "kind": "terminal", "satellite": "s"}],
            "links": [{"id": "wire", "source": "s/gpu", "target": "legacy", "bandwidth_gbps": 4}]}
        config = SimulationConfig(physical=physical, cells=[], requests=[])
        graph = config.topology()
        hardware = {d.id: d for d in graph.satellites["s"].devices}
        self.assertEqual(set(hardware), {"gpu", "lens", "optic", "legacy"})
        self.assertIsInstance(hardware["legacy"], GenericTerminal)
        self.assertEqual(hardware["gpu"].electrical_power_w, 14)
        self.assertIsInstance(graph.devices["s/optic"], NetworkEndpoint)
        self.assertEqual(graph.devices["s/optic"].max_external_links, 3)
        self.assertEqual(set(graph.devices), {"s/gpu", "s/optic", "legacy"})
        self.assertEqual([ep["id"] for ep in config.physical["devices"]], list(graph.devices))
        restored = PhysicalTopology(Scenario.model_validate_json(graph.scenario.model_dump_json()))
        self.assertEqual(restored.satellites, graph.satellites)
        self.assertEqual(restored.devices, graph.devices)
        self.assertEqual(restored.links, graph.links)
        with self.assertRaisesRegex(ValueError, "inconsistent mounted"):
            Scenario(satellites=physical["satellites"], devices=[dict(id="s/lens", satellite="s", kind="gpu")])

    def test_overlapping_legacy_ids_and_namespaced_mounts_roundtrip(self):
        from astermind.builder.models import Scenario

        for data in (
            dict(satellites=[{"id":"a"}], devices=[dict(id=k, kind="gpu", satellite="a") for k in ("x","a/x")]),
            dict(satellites=[{"id":"a", "devices":[dict(id=k,kind="gpu") for k in ("x","a/x")]}]),
        ):
            scene = Scenario(**data)
            self.assertEqual({d.id for d in scene.satellites[0].devices}, {"x","a/x"})
            self.assertEqual(Scenario.model_validate_json(scene.model_dump_json()), scene)

    def test_zero_cell_topology_exposes_installed_hardware(self):
        from astermind.builder.config.scenario import SimulationConfig
        config = SimulationConfig(physical={"satellites": [{"id": "a", "kind": "compute"}]},
                                  cells=[], requests=[])
        topology = config.topology()
        self.assertEqual(topology.devices["a/gpu-1"].satellite, "a")
        self.assertIsNone(topology.satellite_to_cell["a"])

    def test_subclass_roundtrip_and_unique_devices(self):
        sat = read_platform({"id": "a", "kind": "compute"})
        self.assertIsInstance(sat, ComputeSatellite)
        self.assertIsInstance(sat.devices[0], GPU)
        self.assertIsInstance(read_platform({"id": "b", "kind": "remote_sensing"}), RemoteSensingSatellite)
        self.assertEqual(read_platform(sat.model_dump()), sat)
        self.assertEqual(NetworkNodeSpec("a", "communication", platform=sat.model_dump()).isl_terminals, 0)
        with self.assertRaises(ValueError):
            read_platform({"id": "a", "devices": [LaserTerminal(id="d").model_dump()] * 2})


@skipUnless(importlib.util.find_spec("Basilisk"), "requires the attitude extra")
class AttitudeLinkTests(TestCase):
    def test_shared_head_handover_slews_from_previous_peer_on_fault(self):
        from astermind.engine import LinkProfile, NetworkSpec, NetworkState
        from viz.attitude_lab import _trace

        trace = _trace((("a",0),("b",14),("c",-14)),550,53,40)
        nodes = []
        for name in "abc":
            head = dict(id="optic",kind="laser",mount={"axis":[1,0,0]})
            if name == "a":
                head["gimbal"] = {"azimuth_rate_deg_s":20, "elevation_rate_deg_s":20}
            nodes.append(NetworkNodeSpec(name,"communication",platform={"id":name,"devices":[head]}))
        spec = NetworkSpec(tuple(nodes), {"communication_isl":LinkProfile(1e9,2.)},
                           communication_topology="explicit",explicit_pairs=(("a","b"),("a","c")))
        state = NetworkState(trace,spec)
        links = [e["link_id"] for e in state.edges]
        first, second = sorted(links,key=lambda k:state.link_at(k,3)["state"]!="UP")
        self.assertEqual(state.link_at(first,3)["state"],"UP")
        state.observe_fault(0,{"target_type":"link","target_id":first,"start_s":10.,"end_s":40.},10.)
        self.assertEqual(state.link_at(first,3)["state"],"UP")
        self.assertEqual(state.link_at(second,12)["state"],"SETTING_UP")
        self.assertEqual(state.link_at(second,12)["reason"],"slewing")
        row = state.link_at(second,23)
        self.assertEqual(row["state"],"UP")
        self.assertGreater(row["setup_start_s"],17.)
        self.assertAlmostEqual(row["ready_s"]-row["setup_start_s"],2.)

    def test_blank_heads_point_at_peer_and_explicit_park_delays_acquisition(self):
        import numpy as np
        from viz.attitude_lab import simulate

        config = self.scene()
        for sat in config["satellites"]:
            dev = sat["platform"]["devices"][0]
            del dev["capture_deg"], dev["track_deg"]
        result = simulate(config)
        self.assertEqual([e["time_s"] for e in result["mounted_events"] if e["state"]=="UP"], [2.])
        for frame in result["frames"]:
            points, axes = [], []
            for node, sign in (("a",1),("b",-1)):
                data = frame[node]
                basis = np.array(data["body_to_itrs"])
                points.append(np.array(data["position_itrs_km"]) + sign*basis[:,0]*.001)
                axes.append(basis @ data["laser_head"]["axis_body"])
            ray = points[1]-points[0]
            ray /= np.linalg.norm(ray)
            np.testing.assert_allclose(axes, [ray,-ray], atol=1e-10)
        config["satellites"][0]["platform"]["devices"][0]["gimbal"] = {
            "initial_az_el_deg": [60,None], "azimuth_rate_deg_s": 1}
        cold = simulate(config)
        self.assertEqual(cold["frames"][0]["a"]["laser_head"]["az_el_deg"][0], 60.)
        self.assertAlmostEqual(cold["frames"][3]["a"]["laser_head"]["az_el_deg"][0], 57.)
        self.assertFalse(any(e["state"]=="UP" for e in cold["mounted_events"]))

    def test_dedicated_gimbal_acquires_only_after_slew_in_both_pointing_modes(self):
        from astermind.engine.state.pointing import PointingModel
        from viz.attitude_lab import _trace

        head=steerable_laser()
        # Launch from a known angle, with one peer on either side of the link.
        settings={**head.gimbal.model_dump(),"initial_az_el_deg": (24.,0.)}
        platforms=[dict(id=n, devices=[steerable_laser(grid_port=role,gimbal=settings,
                          mount=dict(axis=(x,0,0))).model_dump()]) for n,x,role in
                   (("a",1,"forward"),("b",-1,"aft"))]
        edge=dict(endpoint_a="a",endpoint_b="b",kind="communication_isl",grid_ports=("forward","aft"))
        trace=_trace((("a",0),("b",14)),550,53,40)
        for sampled in (False,True):
            model=PointingModel(trace,platforms,{},sample_hold=sampled)
            for t in (0.,10.,20.):
                self.assertFalse(model.options(edge,t)[1])
            self.assertEqual(model.options(edge,30.)[:2],((("head","head"),),)*2)

    def test_grid_edges_can_only_acquire_and_track_on_dedicated_ports(self):
        from astermind.engine.state.pointing import PointingModel
        from viz.attitude_lab import _trace

        platforms = [s["platform"] for s in self.scene()["satellites"]]
        for platform, desired in zip(platforms, ("forward", "aft")):
            # Identical mount geometry makes all three ports physically interchangeable.
            dev = platform["devices"][0]
            platform["devices"] = [dict(dev, id="spare"), dict(dev, id="along", grid_port=desired),
                                   dict(dev, id="side", grid_port="right")]
        trace = _trace((("a", 0), ("b", 14)), 550, 53, 20)
        edge = dict(endpoint_a="a", endpoint_b="b", kind="communication_isl", grid_ports=("forward", "aft"))
        for sampled in (True, False):
            model = PointingModel(trace, platforms, {}, sample_hold=sampled)
            self.assertEqual(model.options(edge, 10)[:2], ((("along", "along"),),) * 2)
            self.assertEqual(model.options(dict(edge, grid_ports=("right","left")), 10)[:2], ((), ()))
            external = dict(endpoint_a="a", endpoint_b="b", kind="cross_layer")
            self.assertEqual(model.options(external, 10)[:2], ((("spare", "spare"),),) * 2)

    def test_legacy_four_face_grid_reserves_its_fore_and_aft_terminals(self):
        from astermind.engine.state.pointing import PointingModel
        from viz.attitude_lab import _trace

        platforms = [s["platform"] for s in self.scene()["satellites"]]
        for sat in platforms:
            sat["devices"] = [dict(id=name, kind="laser", mount={"axis":axis}, track_deg=180, capture_deg=180)
                              for name,axis in (("x",(1,0,0)), ("nx",(-1,0,0)), ("y",(0,1,0)),
                                                ("ny",(0,-1,0)), ("z",(0,0,1)))]
        trace = _trace((("a", 0), ("b", 14)), 550, 53, 20)
        model = PointingModel(trace, platforms, {}, sample_hold=True, grid_nodes={"a","b"})
        edge = dict(endpoint_a="a", endpoint_b="b", kind="communication_isl")
        self.assertEqual(model.options(dict(edge, grid_ports=("forward","aft")), 10)[0], (("x","nx"),))
        self.assertEqual(model.options(dict(edge, grid_ports=("left","right")), 10)[0], (("ny","y"),))
        self.assertEqual(model.options(dict(edge, kind="cross_layer"), 10)[0], (("z","z"),))

    def test_orbit_sampled_options_match_instantaneous_two_ended_geometry(self):
        from astermind.engine.state.pointing import PointingModel
        from viz.attitude_lab import _trace

        sats = [read_platform(s["platform"]) for s in self.scene()["satellites"]]
        second = sats[1].model_dump(mode="json")
        second["attitude"] = {"mode": "free", "omega_body_deg_s": [0, 0, 5]}
        second["devices"].append(dict(second["devices"][0], id="side", mount={"axis": [0,1,0]}))
        sats[1] = read_platform(second)
        trace = _trace((("a",0),("b",14)),550,53,100)
        ground = {"g": [6378,0,0]}
        continuous = PointingModel(trace, sats, ground)
        sampled = PointingModel(trace, sats, ground, sample_hold=True)
        for a,b,kind in (("a","b","communication_isl"),("b","a","cell_isl"),("g","a","sgl")):
            edge = dict(endpoint_a=a, endpoint_b=b, kind=kind)
            for t in range(0, 101, 10):
                self.assertEqual(sampled.options(edge,t), continuous.options(edge,t))
                if t < 100:
                    self.assertEqual(sampled.options(edge,t+9.9), continuous.options(edge,t))

    @staticmethod
    def scene():
        def satellite(name, phase, axis):
            device = {"kind": "laser", "id": "optic", "capture_deg": 12, "track_deg": 15,
                      "mount": {"axis": [axis, 0, 0], "position_m": [axis, 0, 0]}}
            return {"phase_deg": phase, "platform": {"kind": "communication", "id": name, "devices": [device]}}
        return {"satellites": [satellite("a", 0, 1), satellite("b", 14, -1)], "duration_s": 12}

    def test_orbit_matched_controls(self):
        import numpy as np
        from viz.attitude_lab import simulate

        config = self.scene()
        good = simulate(config)
        self.assertEqual([(e["time_s"], e["state"]) for e in good["mounted_events"]],
                         [(0, "SETTING_UP"), (2, "UP"), (12, "DOWN")])
        for frame in good["frames"]:
            r = np.array(frame["a"]["position_itrs_km"])
            c = np.array(frame["a"]["body_to_itrs"])
            np.testing.assert_allclose(c[:, 2], -r/np.linalg.norm(r), atol=1e-10)
            np.testing.assert_allclose(c.T @ c, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(c), 1)
        p = config["satellites"][1]["platform"]
        p["attitude"] = {"yaw_pitch_roll_deg": [180, 0, 0]}
        backwards = simulate(config)
        self.assertEqual(good["orbit_events"], backwards["orbit_events"])
        self.assertEqual(backwards["mounted_events"][0]["reason"], "pointing_limit:b/optic")
        self.assertFalse(any(e["state"] == "UP" for e in backwards["mounted_events"]))
        p.pop("attitude")
        p["body_radius_m"] = .5
        p["devices"][0]["mount"]["position_m"] = [1, 0, 0]
        blocked = simulate(config)
        self.assertEqual(blocked["mounted_events"][0]["reason"], "body_occluded:b/optic")

    def test_free_spin_against_analytic_rotation_and_lock_loss(self):
        import numpy as np
        from astermind.builder.config.platform import Attitude
        from astermind.engine.state.basilisk_attitude import propagate
        from viz.attitude_lab import simulate

        spin = Attitude(mode="free", omega_body_deg_s=(0, 0, 5))
        basis = propagate(spin, 11, .4)[-1]
        expected = np.array([math.cos(math.radians(20)), math.sin(math.radians(20)), 0])
        np.testing.assert_allclose(basis[:, 0], expected, atol=1e-7)
        config = self.scene()
        config["duration_s"] = 100
        for sat in config["satellites"]:
            sat["platform"]["body_radius_m"] = .5
        config["satellites"][1]["platform"]["attitude"] = {"mode": "free", "omega_body_deg_s": [0, 0, 4]}
        result = simulate(config)
        events = result["mounted_events"]
        ups = [e["time_s"] for e in events if e["state"] == "UP"]
        self.assertEqual(len(ups), 2)
        self.assertEqual(ups[0], 2)
        loss = next(e for e in events if e["reason"] == "pointing_limit:b/optic")
        self.assertLess(2, loss["time_s"])
        self.assertLess(loss["time_s"], 4)
        reacquire = next(e["time_s"] for e in events if e["state"] == "SETTING_UP" and e["time_s"] > loss["time_s"])
        self.assertAlmostEqual(ups[1] - reacquire, 2)
        self.assertEqual([(e["time_s"], e["state"]) for e in result["orbit_events"]],
                         [(0, "SETTING_UP"), (2, "UP"), (100, "DOWN")])
        self.assertEqual(result["orbit_events"][-1]["reason"], "horizon_end")

    def test_fast_replay_preserves_lock_loss_and_rejects_other_mounts(self):
        import json
        from dataclasses import replace
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from astermind.builder.physical.snapshot_store import SnapshotSource, write_store
        from astermind.engine import NetworkState, NetworkSpec, LinkProfile
        from viz.attitude_lab import _trace

        sats = [s["platform"] for s in self.scene()["satellites"]]
        sats[1]["attitude"] = {"mode": "free", "omega_body_deg_s": [0, 0, 5]}
        nodes = tuple(NetworkNodeSpec(s["id"], "communication", platform=s) for s in sats)
        spec = NetworkSpec(nodes, {"communication_isl": LinkProfile(1e9, 2)},
                           communication_topology="explicit", explicit_pairs=(("a", "b"),))
        trace = _trace((("a", 0), ("b", 14)), 550, 53, 12)
        live = NetworkState(trace, spec)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            live.save_physical_state(root / "physical_state.sqlite")
            prepared = NetworkState(trace, spec, physical_state=root / "physical_state.sqlite")
            try:
                write_store(prepared, root, list(live.environment_times))
                (root / "orbit_trace").mkdir()
                (root / "orbit_trace/trace_manifest.json").write_text(json.dumps(
                    {"time": trace.time, "trace_id": trace.trace_id}))
                link = live.edges[0]["link_id"]
                with SnapshotSource(root, initial_spec=spec) as fast:
                    for t in (0., 2., 9.):
                        a, b = live.link_at(link, t), fast.link_at(link, t)
                        self.assertEqual((a["state"], a["reason"]), (b["state"], b["reason"]))
                        self.assertEqual(tuple(a.get("terminal_pair", ())), tuple(b.get("terminal_pair", ())))
                with self.assertRaisesRegex(ValueError, "does not match"):
                    SnapshotSource(root, initial_spec=replace(spec, nodes=(replace(nodes[0], platform=None), nodes[1])))
            finally:
                prepared.physical_attributes.close()
