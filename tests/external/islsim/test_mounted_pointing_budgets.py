"""Selected optical heads drive directional ISLSim budgets and image delivery."""

from dataclasses import replace
from importlib.util import find_spec
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from astermind.common import to_jsonable
from astermind.engine import LinkProfile, NetworkNodeSpec, NetworkSpec, NetworkState
from astermind.engine.setup import islsim
from tests.network_case import device_runtime


IMAGER, RELAY, GROUND = "imager", "relay", "ground"
ISL = "communication_isl:imager:relay"
IMAGE_BYTES = 100_000_000_000


def image_scenario():
    from astermind.engine.state.pointing import az_el
    from viz.attitude_lab import _trace

    trace = replace(_trace(((IMAGER, 0), (RELAY, 8)), 550, 53, 20),
                    sgl_windows=(dict(ingress_id=GROUND, satellite_id=RELAY,
                                      start_s=0., end_s=20.),))
    gateways = (dict(ingress_id=GROUND, lat_deg=0., lon_deg=0.),)

    def satellite(node_id, *, gimbal=None):
        terminal = dict(id="laser", kind="laser",
                        fine_pointing=dict(allowed_error_urad=30.))
        if gimbal is not None:
            terminal["gimbal"] = gimbal
        devices = [terminal]
        if node_id == RELAY:
            devices.append(dict(id="radio", kind="rf", capture_deg=180., track_deg=180.))
        return NetworkNodeSpec(
            node_id, "communication",
            platform=dict(id=node_id, kind="communication", devices=devices),
        )

    spec = NetworkSpec(
        (satellite(IMAGER), satellite(RELAY), NetworkNodeSpec(GROUND, "ground", sgl_terminals=1)),
        {"communication_isl": LinkProfile(
            1e12, 0., capacity_model="islsim", islsim_config={"tx": {"baud_rate_ghz": 20.}}
        ), "sgl": LinkProfile(500e9, 0.)},
        communication_topology="explicit", explicit_pairs=((IMAGER, RELAY),),
    )
    pointing = NetworkState(trace, spec, gateways).pointing
    a, b = (pointing.terminals(n, "laser")[0] for n in (IMAGER, RELAY))
    _, elevation = az_el(a, pointing.line((IMAGER, RELAY), (a, b), 0.)[0])
    # Start 10 µrad off the target with a finite elevation rate and a 30 µrad
    # tracking tolerance. The link stays up as the speed recovers.
    tracked = satellite(IMAGER, gimbal={
        "initial_az_el_deg": [None, float(elevation) + math.degrees(10e-6)],
        "elevation_rate_deg_s": .0002,
    })
    return trace, replace(spec, nodes=(tracked, *spec.nodes[1:])), gateways


def image_arrival(network):
    host, runtime = device_runtime(network, fast_mode=True, external_bandwidth_gbps=1000)
    received, failures = [], []
    try:
        host.timeline.schedule(0., 30, "send-image", lambda: runtime.communication_policy.submit_transfer(
            "image", f"{IMAGER}:hub", f"{GROUND}:hub", IMAGE_BYTES,
            lambda: received.append(host.now.ticks), failures.append,
        ))
        host.run()
        if failures or len(received) != 1:
            raise AssertionError(f"Image transfer did not complete: {received}, {failures}")
        return received[0]
    finally:
        runtime.close()
        host.close()


@skipUnless(find_spec("Basilisk"), "requires the attitude extra")
class MountedPointingBudgetTests(TestCase):
    def test_attitude_budget_update_preserves_lock_and_matches_full_reallocation(self):
        from scipy.spatial.transform import Rotation
        from astermind.builder.config.platform import Attitude
        from astermind.engine.state.pointing_update import install_sequence, publish

        trace, spec, gateways = image_scenario()
        net, reference = (NetworkState(trace, spec, gateways) for _ in range(2))
        edge = net.edge_by_id[ISL]
        attitude = Attitude(mode="sequence", samples=[dict(time_s=t,
            quaternion_xyzw=Rotation.from_euler("y", degrees, degrees=True).as_quat())
            for t, degrees in ((0, 0), (.5, 0), (1.5, -.00017), (2, -.00017), (3, 0))])
        baseline = net.directional_attributes(edge, IMAGER, RELAY, 1.)
        events = list(net.events)
        gates, budgets, count = install_sequence(net, IMAGER, attitude, .25)
        self.assertEqual((gates, budgets, count), (set(), {ISL}, 1))
        self.assertEqual(publish(net, gates, budgets, .25), {ISL})
        self.assertEqual(net.events, events)
        self.assertEqual(net.link_at(ISL, 6.)["setup_start_s"], 0.)
        updated = net.directional_attributes(edge, IMAGER, RELAY, 1.)
        self.assertNotEqual(updated["snr_db"], baseline["snr_db"])
        self.assertNotEqual(updated["budget_bandwidth_bps"], baseline["budget_bandwidth_bps"])
        reference.pointing.set_sequence(IMAGER, attitude)
        reference._compile(from_s=.25)
        for at in set(net.link_times[ISL]) | set(reference.link_times[ISL]):
            for source, target in ((IMAGER, RELAY), (RELAY, IMAGER)):
                self.assertEqual(net.directional_attributes(edge, source, target, at),
                                 reference.directional_attributes(edge, source, target, at))

    def test_rf_fault_recompiles_ranked_cross_layer_link_at_capacity_boundary(self):
        trace, base, gateways = image_scenario()
        optical = replace(base.link_profiles["communication_isl"], capacity_schedule=((1.5, .8),))
        spec = replace(base, nodes=(replace(base.nodes[0], role="compute"), *base.nodes[1:]),
                       explicit_pairs=(), link_profiles={"cross_layer": optical, "sgl": base.link_profiles["sgl"]},
                       cross_layer_access_policy="highest_capacity", dynamic_islsim_pointing_loss=True,
                       fault_timing="continuous")
        state = NetworkState(trace, spec, gateways)
        edge = next(e for e in state.edges if e["kind"] == "cross_layer")
        isl = edge["link_id"]
        rf = next(e["link_id"] for e in state.edges if e["kind"] == "sgl")
        self.assertIn(1.5, state.link_times[isl])
        prior = state.directional_attributes(edge, IMAGER, RELAY, 1.)
        expected = state.directional_attributes(edge, IMAGER, RELAY, 1.5)
        self.assertGreater(expected["budget_bandwidth_bps"], 0.)
        self.assertAlmostEqual(expected["bandwidth_bps"], .8 * expected["budget_bandwidth_bps"])
        fault = dict(target_type="link", target_id=rf, start_s=1.5, end_s=3.)
        state.observe_fault(0, fault, 1.5)
        self.assertEqual(state.link_at(rf, 1.5)["state"], "DOWN")
        self.assertEqual(state.link_at(isl, 1.5)["state"], "UP")
        self.assertEqual(state.directional_attributes(edge, IMAGER, RELAY, 1.), prior)
        self.assertEqual(state.directional_attributes(edge, IMAGER, RELAY, 1.5), expected)
        state.observe_fault(0, fault, 3., restored=True)
        self.assertEqual(state.link_at(rf, 3.)["state"], "UP")
        self.assertEqual(state.link_at(isl, 3.)["setup_start_s"], 0.)

    def test_shared_head_handover_uses_actual_orientation_before_next_orbit_sample(self):
        from viz.attitude_lab import _trace

        trace = _trace((("a", 0), ("b", 8), ("c", -8)), 550, 53, 120)
        trace = replace(trace, ephemeris_samples=tuple(
            row for row in trace.ephemeris_samples if row["time_s"] % 60 == 0))
        nodes = []
        for node in ("a", "b", "c"):
            head = dict(id="laser", kind="laser", mount={"axis": [1, 0, 0]})
            if node == "a":
                head.update(gimbal=dict(azimuth_rate_deg_s=20., elevation_rate_deg_s=20.),
                            fine_pointing=dict(residual_error_urad=2., allowed_error_urad=5.))
            nodes.append(NetworkNodeSpec(node, "communication", platform=dict(id=node, devices=[head])))
        profile = LinkProfile(1e12, 2., capacity_model="islsim",
                              islsim_config={"channel": {"pointing_error_rad": 3e-6}})
        spec = NetworkSpec(tuple(nodes), {"communication_isl": profile}, communication_topology="explicit",
                           explicit_pairs=(("a", "b"), ("a", "c")), pointing_sampling="sample_hold",
                           dynamic_islsim_pointing_loss=True, fault_timing="continuous")
        state = NetworkState(trace, spec)
        first, second = sorted(state.edges, key=lambda e: state.link_at(e["link_id"], 3.)["state"] != "UP")
        fault = dict(target_type="link", target_id=first["link_id"], start_s=5.25, end_s=120.)
        state.observe_fault(0, fault, 5.25)
        acquiring = state.link_at(second["link_id"], 5.25)
        self.assertEqual(acquiring["state"], "SETTING_UP")
        ready = acquiring["ready_s"]
        self.assertGreater(ready, 5.25 + profile.setup_time_s)
        self.assertLess(ready, 60.)
        self.assertEqual(state.link_at(second["link_id"], ready)["state"], "UP")
        peer = second["endpoint_b"]
        budget = state.directional_attributes(second, "a", peer, ready)
        self.assertAlmostEqual(budget["terminal_residual_urad"], 2.)
        self.assertEqual(budget["pointing_error_rad"], 3e-6)
        self.assertGreater(budget["bandwidth_bps"], 0.)
        self.assertEqual(state.directional_attributes(second, peer, "a", ready)["terminal_residual_urad"], 0.)

    def test_live_and_prepared_transfer_use_selected_transmit_residual(self):
        trace, spec, gateways = image_scenario()
        baseline = replace(spec, dynamic_islsim_pointing_loss=False)
        self.assertTrue(spec.dynamic_islsim_pointing_loss)
        self.assertFalse(NetworkSpec.from_value(baseline.to_dict()).dynamic_islsim_pointing_loss)
        historical = spec.to_dict()
        historical.pop("dynamic_islsim_pointing_loss")
        self.assertFalse(NetworkSpec.from_recording(historical).dynamic_islsim_pointing_loss)
        self.assertTrue(NetworkSpec.from_value(spec.to_dict()).dynamic_islsim_pointing_loss)
        dynamic = NetworkState(trace, spec, gateways)
        nominal = NetworkState(trace, baseline, gateways)
        edge = dynamic.edge_by_id[ISL]
        self.assertEqual(tuple(dynamic.link_at(ISL, 0.)["terminal_pair"]), ("laser", "laser"))
        for time in (0., .5, 1.):
            self.assertEqual(dynamic.link_at(ISL, time)["state"], "UP")
        initial = dynamic.directional_attributes(edge, IMAGER, RELAY, 0.)
        reverse = dynamic.directional_attributes(edge, RELAY, IMAGER, 0.)
        later = dynamic.directional_attributes(edge, IMAGER, RELAY, 1.)
        aligned_rate = dynamic.directional_attributes(edge, IMAGER, RELAY, 2.)["bandwidth_bps"]
        self.assertAlmostEqual(initial["terminal_residual_urad"], 10.)
        self.assertAlmostEqual(initial["pointing_error_rad"], 10e-6)
        self.assertEqual(reverse["pointing_error_rad"], 0.)
        self.assertLess(initial["bandwidth_bps"], later["bandwidth_bps"])
        self.assertLess(initial["snr_db"], reverse["snr_db"])
        self.assertLess(later["bandwidth_bps"], aligned_rate)
        self.assertEqual(reverse["bandwidth_bps"], aligned_rate)
        base_arrival = image_arrival(nominal)
        live_arrival = image_arrival(dynamic)
        self.assertGreater(live_arrival, base_arrival)
        # The first two one-second intervals each send fewer bits than the nominal link.
        added_s = sum(1 - rate / aligned_rate for rate in (initial["bandwidth_bps"], later["bandwidth_bps"]))
        self.assertAlmostEqual((live_arrival - base_arrival) / 1e18, added_s, places=3)
        times = (0., .5, 1., 2., 3.5)
        live_snapshots = {t: to_jsonable(dynamic.snapshot(t)) for t in times}

        with TemporaryDirectory() as directory:
            path = Path(directory) / "pointing.sqlite"
            prepared = NetworkState(trace, spec, gateways, _defer_compile=True)
            prepared.save_physical_state(path)
            _, _, (_, model, _) = islsim._api()
            with patch.object(model, "compute_link", side_effect=AssertionError("recomputed budget")):
                replay = NetworkState(trace, spec, gateways, physical_state=path)
                for t in times:
                    self.assertEqual(to_jsonable(replay.snapshot(t)), live_snapshots[t])
                self.assertEqual(image_arrival(replay), live_arrival)
            with self.assertRaisesRegex(ValueError, "does not match"):
                NetworkState(trace, baseline, gateways, physical_state=path)
