import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from viz import photo_batch, photo_records


class PhotoRetentionTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(photo_records, "RUNTIME", Path(folder)))

    def batch(self, identity):
        summary = dict(id=identity, missions=[], counts={}, phase_wall_s={}, total_wall_s=0)
        with patch.object(photo_batch, "run_batch", return_value=(summary, {"satellite": []})):
            photo_batch.save({})

    def test_mixed_writes_expire_whole_runs(self):
        self.batch("old-batch")
        first, second = dict(id="first"), dict(id="second")
        missions = [dict(task=t, observation={"status": "received"}) for t in (first, second)]
        with patch("viz.observation_lab.simulate", return_value=dict(**missions[0], missions=missions)):
            photo_records.submit(dict(fixed_photo=first, next_photo=second))
        for i in range(1, 6):
            self.batch(f"batch-{i}")
            if i == 4:
                self.assertIsNotNone(photo_records.lookup("second"))
                self.assertIsNone(photo_batch.lookup("old-batch"))
        self.assertIsNone(photo_records.lookup("first"))
        self.assertIsNone(photo_records.lookup("second"))
        expected = [f"batch-{i}" for i in range(5, 0, -1)]
        self.assertEqual([r["id"] for r in photo_records.mission_catalog()], expected)
        with closing(photo_records.database()) as db:
            self.assertEqual({r[0] for r in db.execute("SELECT id FROM photo_archive_timing")}, set(expected))
        with patch("viz.observation_lab.simulate", return_value=missions[0]):
            photo_records.submit(dict(fixed_photo=first))
        self.assertIsNone(photo_batch.lookup("batch-1"))
        self.assertEqual([r["id"] for r in photo_records.mission_catalog()], ["first", *expected[:-1]])

    def test_existing_history_is_pruned_at_startup(self):
        with closing(photo_records.database()) as db, db:
            for i in range(7):
                db.execute("INSERT INTO photo_batches VALUES (?,?,?)",
                           (str(i), json.dumps(dict(counts={}, created_at=None)), "{}"))
        photo_records.initialize_history()
        photo_records.initialize_history()
        self.assertEqual([r["id"] for r in photo_records.mission_catalog()], ["6", "5", "4", "3", "2"])
