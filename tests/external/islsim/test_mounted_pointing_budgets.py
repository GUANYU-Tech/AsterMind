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
            1e12, 0., capacity_model="islsim", islsim_config={"tx": {"baud_rate_ghz": None}}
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
    def test_live_and_prepared_transfer_use_selected_transmit_residual(self):
        trace, baseline, gateways = image_scenario()
        self.assertNotIn("dynamic_islsim_pointing_loss", baseline.to_dict())
        spec = replace(baseline, dynamic_islsim_pointing_loss=True)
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
        self.assertAlmostEqual(initial["terminal_residual_urad"], 10.)
        self.assertAlmostEqual(initial["pointing_error_rad"], 10e-6)
        self.assertEqual(reverse["pointing_error_rad"], 0.)
        self.assertLess(initial["bandwidth_bps"], later["bandwidth_bps"])
        self.assertLess(initial["snr_db"], reverse["snr_db"])
        self.assertEqual(reverse["bandwidth_bps"], later["bandwidth_bps"])
        base_arrival = image_arrival(nominal)
        live_arrival = image_arrival(dynamic)
        self.assertGreater(live_arrival, base_arrival)
        added_s = (1 - initial["bandwidth_bps"] / later["bandwidth_bps"])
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
