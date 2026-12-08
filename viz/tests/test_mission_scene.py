import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from viz import photo_batch, photo_records
from viz.mission_scene import MissionScene, editor_defaults


def definition():
    data = editor_defaults()
    return {key: data[key] for key in MissionScene.model_fields}


def request(operation="remote"):
    return dict(id="hangzhou", target=dict(name="HZ",lat_deg=30.274,lon_deg=120.155),
                capture_s=95, ground_station="Shanghai-RX", processing=operation)


class MissionSceneTest(unittest.TestCase):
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
        self.assertTrue({"Test","EO-02-02","CPU-01-01"} <= peers)

    def test_preconfigured_faults_are_archived_with_custom_scene_and_events(self):
        data = definition()
        data["dynamic_islsim_pointing_loss"] = False
        with tempfile.TemporaryDirectory() as folder, patch.object(photo_records,"RUNTIME",Path(folder)):
            source = photo_batch.save(dict(scenario="custom",definition=data,requests=[request()]))
            self.assertEqual(source["counts"],{"received":1})
            cmd = source["missions"][0]["plan"]["command"]
            self.assertEqual((cmd["satellite"],cmd["compute_satellite"]),("EO-01-01","CPU-01-01"))
            self.assertNotEqual(tuple(cmd["yaw_pitch_roll_deg"]),(0,0,0))
            link = photo_batch.fault_links("custom","Shanghai-RX",data)[0]["id"]
            faults = [dict(target_type="link", target_id=link, start_s=10, end_s=11),
                      dict(target_type="node", target_id="Shanghai-RX", start_s=90.25, end_s=179.75)]
            run = photo_batch.save(dict(scenario="custom",definition=data,requests=[request()],faults=faults))
            replay = photo_batch.lookup(run["id"])
            self.assertEqual(replay["faults"],faults)
            self.assertEqual(replay["definition"],source["definition"])
            self.assertIs(replay["dynamic_islsim_pointing_loss"], False)
            self.assertEqual(replay["counts"],{"failed":1})
            self.assertEqual([(e["kind"], e["target_id"], e["time_s"]) for e in replay["fault_events"]],
                             [("fault_injected",link,10),("fault_restored",link,11),
                              ("fault_injected","Shanghai-RX",90.25),("fault_restored","Shanghai-RX",179.75)])
            self.assertEqual({r["kind"] for r in photo_records.mission_catalog()},{"custom","fault"})

    def test_missing_camera_rejects_request(self):
        data = definition()
        shell = data["shells"][0]
        shell["overrides"]["EO-01-01"] = [d for d in shell["devices"] if d["kind"]!="camera"]
        summary,_ = photo_batch.run_batch(dict(scenario="custom",definition=data,requests=[request("raw")]))
        self.assertEqual(summary["missions"][0]["plan"]["reason"],"no_camera")
