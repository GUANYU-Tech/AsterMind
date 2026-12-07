"""Pushbroom scan geometry on WGS84. Distances in km, times in scenario seconds."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from astermind.builder.orbit import WGS84_SEMI_MAJOR_AXIS_KM, WGS84_SEMI_MINOR_AXIS_KM


RADII = np.array([WGS84_SEMI_MAJOR_AXIS_KM, WGS84_SEMI_MAJOR_AXIS_KM, WGS84_SEMI_MINOR_AXIS_KM])


def ground_hits(origin, rays):
    """First forward ray/ellipsoid intersection in ITRS; NaN for sky pixels."""
    scaled = origin / RADII
    directions = rays / RADII
    a = np.sum(directions * directions, axis=-1)
    b = np.sum(directions * scaled, axis=-1)
    disc = b * b - a * (np.sum(scaled * scaled, axis=-1) - 1)
    distance = (-b - np.sqrt(np.maximum(disc, 0))) / a
    distance = np.where((disc >= 0) & (distance > 0), distance, np.nan)
    return origin + rays * distance[..., None]


def lon_lat(hits):
    normal = hits / RADII**2
    return np.degrees(np.stack((np.arctan2(normal[..., 1], normal[..., 0]),
                                np.arctan2(normal[..., 2], np.hypot(normal[..., 0], normal[..., 1]))), axis=-1))


def surface_distance(a, b):
    """Ellipsoid chord with the local arc/chord correction on the scaled unit sphere."""
    half = np.clip(np.linalg.norm((a - b) / RADII, axis=-1) * .5, 0, 1)
    return np.linalg.norm(a - b, axis=-1) / np.sinc(np.arcsin(half) / np.pi)


def intersects_region(lines, region):
    """Intersect successive sampled swath cells with the geographic rectangle.

    Work in continuous longitude on each cell, including near the antimeridian.
    Split each quadrilateral into triangles to allow rotation between samples.
    """
    lon_center = region.west_deg + region.longitude_span / 2
    center = np.array([lon_center, (region.south_deg + region.north_deg) / 2])
    half = np.array([region.longitude_span / 2, (region.north_deg - region.south_deg) / 2])

    def overlaps(tri):
        tri = tri - center
        tri[..., 0] = np.degrees(np.unwrap(np.radians(tri[..., 0]), axis=1))
        tri[..., 0] -= 360 * np.round(tri[..., 0].mean(axis=1, keepdims=True) / 360)
        possible = ((tri.min(axis=1) <= half) & (tri.max(axis=1) >= -half)).all(axis=1)
        tri = tri[possible]
        if not len(tri):
            return False
        edges = np.roll(tri, -1, axis=1) - tri
        normals = np.stack((-edges[..., 1], edges[..., 0]), axis=-1)
        projections = normals @ tri.transpose(0, 2, 1)
        radius = np.abs(normals) @ half
        return np.any(((projections.min(axis=2) <= radius) & (projections.max(axis=2) >= -radius)).all(axis=1))

    for i in (0, 1):  # each side of the actual boresight
        a, b = lines[:-1, i], lines[:-1, i + 1]
        c, d = lines[1:, i + 1], lines[1:, i]
        if overlaps(np.stack((a, b, c), axis=1)) or overlaps(np.stack((a, c, d), axis=1)):
            return True
    return False


def collect_strip(model, task, camera, forward, across):
    """Acquire the entire commanded interval using a body-fixed detector line."""
    duration = task.end_s - task.start_s
    count = max(1, math.ceil(np.nextafter(duration * task.line_rate_hz, -np.inf)))
    starts = np.arange(count) / task.line_rate_hz
    midpoints = task.start_s + (starts + np.minimum(starts + 1/task.line_rate_hz, duration)) / 2
    knots = [t for t in model.command_times.get(task.satellite, ()) if task.start_s < t < task.end_s]
    times = np.unique(np.r_[np.arange(task.start_s, task.end_s, 1.), midpoints, knots, task.end_s])
    poses = [model.pose(task.satellite, float(t)) for t in times]
    bases = np.stack([basis for _, basis in poses])
    mount = np.asarray(camera.mount.position_m)
    origins = np.stack([p for p, _ in poses]) + bases @ mount * .001
    axes, cross_axes = bases @ forward, bases @ across
    half_angle = math.radians(camera.half_fov_deg)
    tangent = math.tan(half_angle)
    slopes = np.array([-tangent, 0., tangent])
    # Check the closest approach to the spherical hull for the full detector fan.
    extreme = np.clip(math.atan2(-(mount @ across), -(mount @ forward)), -half_angle, half_angle)
    angles = np.r_[np.arctan(slopes), extreme]
    directions = np.cos(angles[:, None]) * forward + np.sin(angles[:, None]) * across
    clearance = np.linalg.norm(mount - np.minimum(0., directions @ mount)[:, None] * directions, axis=1)
    if clearance.min() + 1e-8 < model.platforms[task.satellite].body_radius_m:
        return None, "body_occluded"
    rays = axes[:, None, :] + slopes[None, :, None] * cross_axes[:, None, :]
    hits = ground_hits(origins[:, None, :], rays)
    if not np.isfinite(hits).all():
        return None, "strip_off_earth"
    locations = lon_lat(hits)
    if not intersects_region(locations, task.target):
        return None, "strip_misses_region"
    widths = surface_distance(hits[:, 0], hits[:, 1]) + surface_distance(hits[:, 1], hits[:, 2])
    size = count * camera.pixels * 3
    return dict(
        id=task.id + "/strip", target=task.target.name, satellite=task.satellite, camera=task.camera,
        mode="pushbroom", bands=["R", "G", "B"], start_s=task.start_s, end_s=task.end_s,
        width_pixels=camera.pixels, height_pixels=count, bytes=size, raw_bytes=size,
        length_km=float(surface_distance(hits[:-1, 1], hits[1:, 1]).sum()),
        geometry=dict(times_s=times.tolist(), scanline_indices=np.searchsorted(times, midpoints).tolist(),
                      left_center_right_lon_lat_deg=locations.tolist(), widths_km=widths.tolist(),
                      body_to_itrs_xyzw=Rotation.from_matrix(bases).as_quat().tolist(),
                      origins_itrs_km=origins.tolist(), axes_itrs=axes.tolist(),
                      across_itrs=cross_axes.tolist(), half_fov_deg=camera.half_fov_deg),
    ), None
