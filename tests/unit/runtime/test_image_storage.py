import unittest

from astermind.builder.config.platform import Storage
from astermind.engine.image_storage import ImageStorage


class ImageStorageTest(unittest.TestCase):
    def test_rounds_up_and_only_evicts_unpinned_images(self):
        disk = ImageStorage(Storage(id="disk", capacity_bytes=16, block_size_bytes=4))
        first = dict(id="first", bytes=9)
        second = dict(id="second", bytes=8)
        self.assertTrue(disk.write(first))
        self.assertEqual(disk.state()["used_blocks"], 3)
        self.assertFalse(disk.write(second))
        self.assertEqual(disk.image("first"), first)
        disk.unlock("first")
        self.assertTrue(disk.write(second))
        self.assertIsNone(disk.image("first"))
        self.assertEqual(disk.state()["used_blocks"], 2)
        self.assertFalse(disk.release("second"))
        disk.unlock("second")
        self.assertTrue(disk.release("second"))
        self.assertEqual(disk.state()["free_blocks"], 4)

    def test_lru_and_failed_admission_preserve_records(self):
        disk = ImageStorage(Storage(id="disk", capacity_bytes=16, block_size_bytes=4))
        for identity, size in (("old", 4), ("recent", 4), ("pinned", 8)):
            self.assertTrue(disk.write(dict(id=identity, bytes=size)))
        disk.unlock("old")
        disk.unlock("recent")
        disk.image("old")
        self.assertFalse(disk.write(dict(id="oversize", bytes=12)))
        self.assertEqual(disk.state()["free_blocks"], 0)
        self.assertTrue(disk.write(dict(id="new", bytes=4)))
        self.assertIsNone(disk.image("recent"))
        self.assertIsNotNone(disk.image("old"))
        self.assertIsNotNone(disk.image("pinned"))
