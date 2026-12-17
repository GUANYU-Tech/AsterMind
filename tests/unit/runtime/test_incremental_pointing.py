from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from astermind.builder.config.platform import Attitude
from astermind.engine import LinkProfile, NetworkNodeSpec, NetworkSpec, NetworkState
from astermind.engine.state.pointing_update import install_sequence, publish


def maneuver(angle):
    from scipy.spatial.transform import Rotation
    return Attitude(mode="sequence", samples=[dict(time_s=t,
        quaternion_xyzw=Rotation.from_euler("z", yaw, degrees=True).as_quat())
        for t, yaw in ((0, 0), (6, 0), (10, angle), (14, angle), (18, 0))])


def network(sampling="continuous", *, blocked_rival=False):
    from viz.attitude_lab import _trace
    phases = (("a", 0), ("b", 5), ("c", 15), ("d", 20), ("e", 25))
    pairs = (("a", "b"), ("b", "c"), ("d", "e"))
    if blocked_rival:
        phases += (("f", 10),)
        pairs += (("b", "f"),)
    nodes = []
    for node, _ in phases:
        laser = dict(id="laser", kind="laser", mount=dict(axis=[1, 0, 0]))
        if node == "a":
            laser.update(capture_deg=18, track_deg=20, max_track_deg_s=180)
        nodes.append(NetworkNodeSpec(node, "communication", platform=dict(id=node, devices=[] if node == "f" else [laser])))
    return NetworkState(_trace(phases, 550, 53, 30),
        NetworkSpec(tuple(nodes), {"communication_isl": LinkProfile(1e9, 2.)},
                    pointing_sampling=sampling, communication_topology="explicit",
                    explicit_pairs=pairs))


@skipUnless(find_spec("Basilisk"), "requires the attitude extra")
class IncrementalPointingTests(TestCase):
    def test_unchanged_rival_reuses_eligibility_and_blocked_head_is_skipped(self):
        net = network(blocked_rival=True)
        reference = network(blocked_rival=True)
        before = net.eligibility
        for now, angle in ((4.25, 55.), (11.25, 25.)):
            attitude = maneuver(angle)
            gates, budgets, _ = install_sequence(net, "a", attitude, now)
            with patch.object(net.pointing, "probe_options", wraps=net.pointing.probe_options) as pat:
                publish(net, gates, budgets, now)
            self.assertEqual({c.args[0]["link_id"] for c in pat.call_args_list}, {"communication_isl:a:b"})
            self.assertEqual(net.pointing_repair_counts, dict(allocation_links=2, reused_eligibility=1, skipped_blocked=1))
            self.assertIs(net.eligibility["communication_isl:b:c"], before["communication_isl:b:c"])
            reference.pointing.set_sequence("a", attitude)
            reference._compile(from_s=now)
            self.assertEqual(net.events, reference.events)
            for link in net.link_frames:
                for t in set(net.link_times[link]) | set(reference.link_times[link]):
                    actual, expected = net.link_at(link, t), reference.link_at(link, t)
                    for key in ("state", "reason", "ready_s", "terminal_pair"):
                        self.assertEqual(actual.get(key), expected.get(key))

    def test_small_slew_preserves_acquisition_and_revision(self):
        net = network()
        before = net.link_frames
        gates, budgets, checked = install_sequence(net, "a", maneuver(.5), 4.)
        self.assertEqual((gates, budgets, checked), (set(), set(), 1))
        self.assertFalse(publish(net, gates, budgets, 4.))
        self.assertIs(net.link_frames, before)
        self.assertEqual(net.revision, 0)

    def test_loss_frees_shared_terminal_and_preserves_unrelated_history(self):
        for sampling in ("continuous", "sample_hold"):
            with self.subTest(sampling=sampling):
                net, reference = network(sampling), network(sampling)
                unrelated = "communication_isl:d:e"
                before = net.link_frames[unrelated]
                attitude = maneuver(55.)
                gates, budgets, checks = install_sequence(net, "a", attitude, 4.)
                self.assertEqual(checks, 1)
                changed = publish(net, gates, budgets, 4.)
                self.assertEqual(changed, {"communication_isl:a:b", "communication_isl:b:c"})
                self.assertIs(before, net.link_frames[unrelated])
                reference.pointing.set_sequence("a", attitude)
                reference._compile(from_s=4.)
                self.assertEqual(net.events, reference.events)
                self.assertEqual(net.link_at("communication_isl:a:b", 3.)["state"], "UP")
                self.assertEqual(net.link_at("communication_isl:b:c", 13.)["state"], "UP")
                for link in net.link_times:
                    for t in set(net.link_times[link]) | set(reference.link_times[link]):
                        got, expected = net.link_at(link, t), reference.link_at(link, t)
                        for key in ("state", "reason", "terminal_pair", "setup_start_s", "ready_s"):
                            self.assertEqual(got.get(key), expected.get(key))
