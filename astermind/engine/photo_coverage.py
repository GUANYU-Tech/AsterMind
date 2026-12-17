"""Plan multi-frame orders and audit WGS84 camera footprints independently of delivery."""
import math

import numpy as np
from pyproj import Proj
from scipy.spatial.transform import Rotation
from shapely import Polygon, box, get_coordinates, is_valid_reason, segmentize, transform
from shapely.geometry import mapping, shape

from astermind.builder.config.observation import GroundTarget
from .optical_strip import RADII, ground_hits, lon_lat


class Area:
    """Local WGS84 equal-area plane, in metres. Keep longitudes continuous across 180°."""

    def __init__(self, request):
        geometry = shape(request.geometry.model_dump())
        coords = get_coordinates(geometry)
        ref = coords[0, 0]
        self.lon = ref + np.mean((coords[:, 0] - ref + 180) % 360 - 180)
        self.proj = Proj(proj="laea", lat_0=coords[:, 1].mean(), lon_0=self.lon, ellps="WGS84")
        geometry = transform(geometry, self.unwrap, interleaved=False)
        if geometry.bounds[2] - geometry.bounds[0] >= 180:
            raise ValueError(f"{request.id}: 请将跨越半个地球的区域拆分为较小的请求")
        if not geometry.is_valid:
            raise ValueError(f"{request.id}: 无效的拍摄范围 {is_valid_reason(geometry)}")
        # Densify GeoJSON edges before projection, including the boundaries of holes.
        self.target = transform(segmentize(geometry, .05), self.project_xy, interleaved=False)
        if request.width_m is not None:
            self.target = self.target.buffer(request.width_m / 2, quad_segs=32)
        if not self.target.is_valid or self.target.is_empty:
            raise ValueError(f"{request.id}: 无效的拍摄范围")
        self.unit = {"Polygon": "m2", "MultiPolygon": "m2", "Point": "point", "LineString": "m"}[self.target.geom_type]

    def unwrap(self, x, y):
        # Preserve already-local vertices bit-for-bit. A modulo round trip can
        # collapse distinct adjacent longitudes and create self-intersections.
        return x - 360 * np.floor((x - self.lon + 180) / 360), y

    def project_xy(self, x, y, inverse=False):
        if len(x) == 1:
            a, b = self.proj(x[0], y[0], inverse=inverse)
            return [a], [b]
        return self.proj(x, y, inverse=inverse)

    def export(self, region):
        if region.is_empty:
            return None
        return mapping(transform(region, lambda x, y: self.project_xy(x, y, inverse=True), interleaved=False))

    def measure(self, region):
        if self.unit == "point":
            return int(not region.is_empty)
        return region.area if self.unit == "m2" else region.length

    def tiles(self, diameter, limit=1000):
        """Serpentine traversal. Each tile diagonal fits inside a nadir field of view."""
        x, y, xmax, ymax = self.target.bounds
        w, h = xmax - x, ymax - y
        if math.hypot(w, h) <= diameter:
            yield self.target
            return
        # Bound the grid search before iterating it, even for an extremely narrow camera.
        if diameter <= 0 or max(w, h) > limit * diameter:
            raise ValueError(f"分景跨度超出 {limit} 景，请缩小范围或分批提交")
        # A square grid can waste a row or column on elongated, irregular AOIs.
        nx = ny = limit + 1
        for cols in range(max(1, math.ceil(w / diameter)), limit + 1):
            if cols >= nx * ny:
                break
            height = math.sqrt(max(0., diameter**2 - (w/cols)**2))
            if not height and h:
                continue
            rows = max(1, math.ceil(h / height)) if h else 1
            if rows <= limit and cols * rows < nx * ny:
                nx, ny = cols, rows
        if nx > limit:
            raise ValueError(f"分景跨度超出 {limit} 景，请缩小范围或分批提交")
        for j in range(ny):
            low, high = y + j*h/ny - .001, y + (j+1)*h/ny + .001
            row = self.target.intersection(box(x - .001, low, xmax + .001, high))
            if row.is_empty:
                continue
            first = max(0, math.floor((row.bounds[0]-x)*nx/w)) if w else 0
            last = min(nx, math.floor((row.bounds[2]-x)*nx/w)+1) if w else 1
            columns = range(first, last)
            for i in (columns if j % 2 == 0 else reversed(columns)):
                # Small padding also handles perfectly horizontal / vertical lines.
                cell = box(x + i*w/nx - .001, low, x + (i+1)*w/nx + .001, high)
                part = self.target.intersection(cell)
                if self.measure(part) > 0:
                    yield part


def footprint(model, sat, camera, at, body):
    """Sample the mounted camera cone. Clip rays at the limb, never count sky as ground."""
    mount = np.asarray(camera.mount.position_m)
    forward = np.asarray(camera.mount.axis)
    origin = model.orbits[sat](at) + body @ mount * .001
    axis = body @ forward
    radius = model.platforms[sat].body_radius_m
    offset = np.linalg.norm(mount)
    half = math.radians(camera.half_fov_deg)
    if radius > 0:
        if not offset or offset < radius - 1e-8:
            return None
        # The largest coaxial cone clear of the spherical bus is conservative.
        separation = math.acos(np.clip(-mount @ forward / offset, -1, 1))
        half = min(half, separation - math.asin(min(1., radius / offset)))
    if half <= 0 or not np.isfinite(ground_hits(origin, axis)).all():
        return None
    u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    u /= np.linalg.norm(u)
    theta = np.arange(128)[:, None] * (2 * np.pi / 128)
    radial = np.cos(theta) * u + np.sin(theta) * np.cross(axis, u)
    edge = radial * math.tan(half)
    hits = ground_hits(origin, axis + edge)
    sky = ~np.isfinite(hits[:, 0])
    if sky.any():
        lo = np.zeros((int(sky.sum()), 1))
        hi = np.ones_like(lo)
        for _ in range(26):
            mid = (lo + hi) / 2
            good = np.isfinite(ground_hits(origin, axis + edge[sky] * mid)[:, :1])
            lo, hi = np.where(good, mid, lo), np.where(good, hi, mid)
        hits[sky] = ground_hits(origin, axis + edge[sky] * lo)
    return lon_lat(hits)


class CoverageOrder:
    def __init__(self, request, model):
        self.request = request
        self.model = model
        self.area = Area(request)
        self.cameras = {(s.id, d.id): d for s in model.platforms.values()
                        if request.imaging_candidates is None or s.id in request.imaging_candidates
                        for d in s.devices if d.kind == "camera"}
        self.remaining = self.area.target
        self.ids = []

    def diameter(self):
        # Size only seeds the tiling. Every scheduled frame is checked at its own epoch.
        at = min(self.model.end, self.request.capture_s)
        diameters = []
        for (sat, _), camera in self.cameras.items():
            pos = self.model.orbits[sat](at)
            altitude = np.linalg.norm(pos - pos / np.linalg.norm(pos / RADII))
            diameters.append(2 * altitude * 1000 * math.tan(math.radians(camera.half_fov_deg)))
        return .95 * min(diameters, default=math.inf)

    def exposures(self, limit):
        for tile in self.area.tiles(self.diameter(), limit):
            if self.remaining.is_empty:
                break
            self.part = tile.intersection(self.remaining)
            if self.area.measure(self.part) <= 0:
                continue
            x, y, xmax, ymax = self.part.bounds
            lon, lat = self.area.proj((x+xmax)/2, (y+ymax)/2, inverse=True)
            identity = self.request.id
            if self.area.unit != "point":
                identity += f"/frame-{len(self.ids)+1:04d}"
            self.ids.append(identity)
            target = GroundTarget(name=self.request.id, lon_deg=lon, lat_deg=lat)
            yield self.request.model_copy(update=dict(id=identity, target=target, geometry=None, width_m=None))

    def project(self, sat, device, at, orientation):
        body = self.model.orbit_basis(sat, at) @ orientation.as_matrix()
        ring = footprint(self.model, sat, self.cameras[sat, device], at, body)
        if ring is None:
            return None
        polygon = Polygon(np.column_stack(self.area.proj(*ring.T)))
        return polygon if polygon.is_valid else None

    def candidate(self, command):
        return self.project(command.satellite, command.camera, command.capture_s,
                            Rotation.from_euler("ZYX", command.yaw_pitch_roll_deg, degrees=True))

    def report(self, observations):
        # Attribution is by order. Never credit another user's image or a forecast.
        captured, delivered = [], []
        for identity in self.ids:
            row = observations[identity]
            times = {event["stage"]: event["time_s"] for event in row["events"]}
            if "image_ready" not in times:
                continue
            actual = row["acquisition"]
            poly = self.project(actual["satellite"], actual["camera"], actual["captured_s"],
                                Rotation.from_quat(actual["body_to_orbit_xyzw"]))
            if poly is None:
                continue
            actual["footprint"] = self.area.export(poly)
            captured.append((times["image_ready"], identity, poly))
            if row["status"] == "received":
                delivered.append((times["received"], identity, poly))

        def progress(frames):
            missing = self.area.target
            complete_s = None
            for time, _, poly in sorted(frames):
                missing = missing.difference(poly)
                if missing.is_empty:
                    complete_s = time
                    break
            ratio = 1 - self.area.measure(missing) / self.area.measure(self.area.target)
            return dict(complete=missing.is_empty, coverage_fraction=float(np.clip(ratio, 0, 1)),
                        complete_s=complete_s, missing_geometry=self.area.export(missing),
                        frame_count=len(frames))

        capture, delivery = progress(captured), progress(delivered)
        return dict(id=self.request.id, geometry=self.request.geometry.model_dump(mode="json"),
                    width_m=self.request.width_m, shot_ids=self.ids, unit=self.area.unit,
                    target_size=self.area.measure(self.area.target), planned_complete=self.remaining.is_empty,
                    capture=capture, delivery=delivery,
                    status="completed" if delivery["complete"] else "partial" if captured else "failed")
