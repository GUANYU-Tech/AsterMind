"""Regional orders go through the flight, camera, storage and transfer event path."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from shapely import union_all
from shapely.geometry import shape

from astermind.engine.photo_coverage import Area
from viz.photo_batch import Batch, run_batch


def order(kind, coords, **options):
    return dict(name="影像请求", geometry=dict(type=kind, coordinates=coords), **options)


class OrderGeometryTest(unittest.TestCase):
    def area(self, *args, **kwargs):
        return Area(Batch.model_validate(order(*args, **kwargs)).requests[0])

    def test_orders_use_longitude_first_and_epoch_relative_time(self):
        req = Batch.model_validate(order("Point", [121.47, 31.23],
                                   start_time="2026-05-01T08:00:00+08:00",
                                   end_time="2026-05-01T00:02:30Z")).requests[0]
        self.assertEqual((req.capture_s, req.latest_capture_s), (0, 150))
        self.assertEqual(req.geometry.coordinates, (121.47, 31.23))
        for bad in [order("Point", [31.23, 121.47]), order("Point", [0, 0], width_m=10),
                    order("Point", [0, 0], start_time="2026-05-01T00:00:00"),
                    order("LineString", [[0, 0]]), order("LineString", [[0, 0], [0, 0]]),
                    order("Polygon", [[[0,0], [1,1], [1,0], [0,1], [0,0]]]),
                    order("Polygon", [[[0,0], [1,1], [1,0], [0,1]]]),
                    order("Point", [0, 0], target=dict(name="A", lon_deg=1, lat_deg=2))]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Area(Batch.model_validate(bad).requests[0])

    def test_line_and_corridor_across_dateline(self):
        coords = [[179.9, 0], [-179.9, 0]]
        line = self.area("LineString", coords)
        self.assertAlmostEqual(line.target.length, 22264, delta=2)
        strip = self.area("LineString", coords, width_m=1000)
        self.assertAlmostEqual(strip.target.area, 23048000, delta=5000)
        self.assertGreater(len(list(line.tiles(12000))), 1)

    def test_holes_are_excluded(self):
        outer = [[0,0], [1,0], [1,1], [0,1], [0,0]]
        hole = [[.1,.1], [.1,.9], [.9,.9], [.9,.1], [.1,.1]]
        area = self.area("Polygon", [outer, hole])
        self.assertAlmostEqual(area.target.area / self.area("Polygon", [outer]).target.area, .36, places=4)
        self.assertAlmostEqual(union_all(list(area.tiles(20000))).area / area.target.area, 1, places=6)


class OrderSimulationTest(unittest.TestCase):
    def test_energy_follows_executed_frames_of_one_order(self):
        job = order("LineString", [[120, 30], [120.3, 30.5], [121.5, 31]],
                    capture_s=65, latest_capture_s=155, processing="remote",
                    processing_profile=dict(model_id="demo-vlm", duration_s=1,
                                            result_type="text", result_bytes=512))
        reference, _ = run_batch(job, include_replay=False)
        summary, _ = run_batch(dict(job, energy={}), include_replay=False)
        self.assertNotIn("energy", reference)
        self.assertEqual(summary["missions"], reference["missions"])
        self.assertEqual(summary["orders"], reference["orders"])
        self.assertFalse(summary["audit"])
        frames = summary["orders"]["order-0001"]["delivery"]["frame_count"]
        self.assertGreater(frames, 1)
        sats = summary["energy"]["satellites"]
        active = sum(s["component_wh"].get("gpu_active", 0) for s in sats.values())
        # One second per processed frame, excluding the GPU's always-on idle draw.
        self.assertAlmostEqual(active * 3600, frames * (350 - 54))

    def test_shared_schedule_and_archived_order_query(self):
        from viz import photo_batch, photo_records
        import tempfile
        payload = json.loads((Path(__file__).parents[2] / "examples/native/photo-orders.json").read_text(
            encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder, patch.object(photo_records, "RUNTIME", Path(folder)):
            summary = photo_batch.save(payload)
            item = photo_batch.lookup_task(summary["id"], "hangzhou-area")
            self.assertEqual(len(item["missions"]), len(item["shot_ids"]))
            self.assertGreater(len(item["missions"]), 1)
            self.assertEqual(len({m["plan"]["command"]["satellite"] for m in item["missions"]}), 2)
            self.assertFalse(summary["audit"])
            self.assertEqual(summary["order_counts"], {"completed": 3})
            for result in summary["orders"].values():
                self.assertTrue(result["capture"]["complete"])
                self.assertTrue(result["delivery"]["complete"])
                self.assertIsNone(result["capture"]["missing_geometry"])
                self.assertLess(result["capture"]["complete_s"], result["delivery"]["complete_s"])
            footprints = [shape(m["observation"]["acquisition"]["footprint"]) for m in item["missions"]]
            self.assertTrue(union_all(footprints).covers(shape(item["geometry"])))
            self.assertFalse(any(f.covers(shape(item["geometry"])) for f in footprints))

    def test_fixed_time_cannot_cover_whole_area_with_one_camera(self):
        job = order("Polygon", [[[119.65,29.95],[120.75,29.95],[120.75,30.65],[119.65,30.65],[119.65,29.95]]],
                    imaging_candidates=["SW-EO-01"], capture_s=95)
        summary, _ = run_batch(job, include_replay=False)
        item = summary["orders"]["order-0001"]
        self.assertEqual(item["status"], "partial")
        self.assertEqual(item["capture"]["frame_count"], 1)
        self.assertTrue(item["capture"]["missing_geometry"])
        self.assertIsNone(item["delivery"]["complete_s"])
        self.assertLess(item["capture"]["coverage_fraction"], 1)
        self.assertTrue(any(m["plan"].get("reason") == "attitude_conflict" for m in summary["missions"]))
        with self.assertRaisesRegex(ValueError, "分景跨度|最多安排"):
            run_batch(job, max_exposures=1, include_replay=False)

    def test_loss_after_capture_does_not_count_as_delivery(self):
        def drop(runtime, task, row, product, source, ground, record, store):
            row["status"] = "failed"
            record("failed", reason="downlink_lost")
            store.unlock(product["id"])
            record("image_unlocked", satellite=task.satellite, product_id=product["id"], storage=store.state())

        with patch("astermind.engine.fixed_photo.deliver_photo", drop):
            summary, _ = run_batch(order("Point", [121.47, 31.23], capture_s=95), include_replay=False)
        item = summary["orders"]["order-0001"]
        self.assertTrue(item["capture"]["complete"])
        self.assertFalse(item["delivery"]["complete"])
        self.assertEqual(item["status"], "partial")
        self.assertIsNotNone(item["delivery"]["missing_geometry"])

    def test_polyline_actual_coverage_and_no_camera(self):
        job = order("LineString", [[120,30], [120.3,30.5], [121.5,31]], capture_s=65, latest_capture_s=155)
        summary, _ = run_batch(job, include_replay=False)
        line = summary["orders"]["order-0001"]
        self.assertTrue(line["capture"]["complete"], line)
        self.assertGreater(line["capture"]["frame_count"], 1)
        self.assertEqual(line["unit"], "m")
        summary, _ = run_batch(dict(job, imaging_candidates=[]), include_replay=False)
        item = summary["orders"]["order-0001"]
        self.assertEqual(item["status"], "failed")
        self.assertEqual(item["delivery"]["coverage_fraction"], 0)
        self.assertEqual(summary["missions"][0]["plan"]["reason"], "no_camera")
