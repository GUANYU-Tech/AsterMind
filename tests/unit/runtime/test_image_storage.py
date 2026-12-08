import unittest
import json

from astermind.builder.config.platform import Storage
from astermind.engine.image_storage import ImageBooking, ImageStorage, storage_conflict


class ImageStorageTest(unittest.TestCase):
    def test_only_the_encoded_header_and_pixels_consume_space(self):
        from astermind.builder.config.platform import OpticalCamera
        from astermind.engine.photo_format import encode_image_header, raw_frame
        camera = OpticalCamera(id="cam", pixels=2, bands=3, bits_per_sample=5)
        image = dict(id="image", **raw_frame(camera))
        header = encode_image_header(image["metadata"])
        self.assertEqual(json.loads(header), image["metadata"])
        self.assertEqual(image["metadata"]["data_bytes"], 8)  # 60 packed bits
        self.assertEqual(image["bytes"], len(header) + 8)
        for delta in (-1, 0):
            capacity = image["bytes"] + delta
            disk = ImageStorage(Storage(id="disk", capacity_bytes=capacity, block_size_bytes=1))
            self.assertEqual(disk.write(image), delta == 0)
            self.assertEqual(disk.state()["free_bytes"], 0 if delta == 0 else capacity)
            self.assertEqual(disk.state()["capacity_bytes"], capacity)

    def test_forecast_protects_future_images_and_reuses_unlocked_blocks(self):
        disk = Storage(id="disk", capacity_bytes=11, block_size_bytes=4)
        future = ImageBooking("later", 15, 24, 5)
        self.assertEqual(storage_conflict([disk], [future], ImageBooking("earlier", 10, 16, 4)), {"later"})
        self.assertIsNone(storage_conflict([disk], [future], ImageBooking("earlier", 10, 15, 8)))
        self.assertIsNone(storage_conflict([disk], [future], ImageBooking("next", 24, 30, 8)))
        second = Storage(id="other", capacity_bytes=8, block_size_bytes=4)
        self.assertIsNone(storage_conflict([disk, second], [future], ImageBooking("earlier", 10, 16, 8)))
        self.assertEqual(storage_conflict([disk, second], [], ImageBooking("large", 10, 16, 9)), set())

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
