"""Allocate simulated disk blocks for frame images, with per-device LRU eviction."""

from collections import OrderedDict
from dataclasses import dataclass
import heapq


@dataclass
class StoredImage:
    record: dict
    extents: list[tuple[int, int]]
    pinned: bool = True


@dataclass(frozen=True)
class ImageBooking:
    task_id: str
    capture_s: float
    unlock_s: float
    size: int


def storage_conflict(devices, bookings: list[ImageBooking], candidate: ImageBooking) -> set[str] | None:
    """Return None on admission, or blocking task IDs (possibly empty) on failure."""
    disks = [ImageStorage(d) for d in devices]
    pending = []
    for job in sorted((*bookings, candidate), key=lambda b: (b.capture_s, b.task_id)):
        while pending and pending[0][0] <= job.capture_s:
            _, identity, disk = heapq.heappop(pending)
            disk.unlock(identity)
        image = dict(id=job.task_id, bytes=job.size)
        disk = next((d for d in disks if d.write(image)), None)
        if disk is None:
            blockers = {identity for _, identity, d in pending if job.size <= d.total_blocks * d.block_size_bytes}
            return (blockers | {job.task_id}) - {candidate.task_id}
        heapq.heappush(pending, (job.unlock_s, job.task_id, disk))
    return None


class ImageStorage:
    def __init__(self, device):
        self.id = device.id
        self.capacity_bytes = device.capacity_bytes
        self.block_size_bytes = device.block_size_bytes
        self.eviction_policy = device.eviction_policy
        self.total_blocks = self.capacity_bytes // self.block_size_bytes
        self.free_blocks = self.total_blocks
        # Each extent is a half-open interval of block IDs.
        self._free = [(0, self.total_blocks)]
        self._images = OrderedDict()

    def write(self, image):
        identity = image["id"]
        if identity in self._images:
            raise ValueError(f"image already stored: {identity}")
        size = image["bytes"]
        if type(size) is not int or size <= 0:
            raise ValueError("an image needs a positive integer byte count")
        needed = (size + self.block_size_bytes - 1) // self.block_size_bytes
        if needed > self.total_blocks:
            return False
        available = self.free_blocks
        victims = []
        for stored_id, stored in self._images.items():
            if available >= needed:
                break
            if not stored.pinned:
                victims.append(stored_id)
                available += sum(end - start for start, end in stored.extents)
        if available < needed:
            return False
        for victim in victims:
            self.release(victim)

        extents = []
        remaining = needed
        while remaining:
            start, end = self._free[-1]
            cut = min(start + remaining, end)
            extents.append((start, cut))
            remaining -= cut - start
            if cut == end:
                self._free.pop()
            else:
                self._free[-1] = (cut, end)
        self.free_blocks -= needed
        self._images[identity] = StoredImage(image.copy(), extents)
        return True

    def unlock(self, identity):
        image = self._images[identity]
        image.pinned = False
        self._images.move_to_end(identity)

    def release(self, identity):
        image = self._images.get(identity)
        if image is None or image.pinned:
            return False
        del self._images[identity]
        self.free_blocks += sum(end - start for start, end in image.extents)
        merged = []
        for start, end in sorted([*self._free, *image.extents]):
            if merged and merged[-1][1] == start:
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((start, end))
        self._free = merged
        return True

    def state(self):
        return dict(device_id=self.id, capacity_bytes=self.capacity_bytes,
                    block_size_bytes=self.block_size_bytes, eviction_policy=self.eviction_policy,
                    total_blocks=self.total_blocks,
                    free_blocks=self.free_blocks, free_bytes=self.free_blocks * self.block_size_bytes,
                    used_blocks=self.total_blocks - self.free_blocks)

    def image(self, identity):
        stored = self._images.get(identity)
        if stored is None:
            return None
        self._images.move_to_end(identity)
        return stored.record.copy()
