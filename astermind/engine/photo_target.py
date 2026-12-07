"""Point a mounted frame camera at a geodetic target and verify its executed footprint."""
import numpy as np
from scipy.spatial.transform import Rotation

from .optical_strip import RADII
from .state.network import ground_position_km
from .state.pointing import unit


def target_angles(model, sat, camera, target, at):
    point = np.asarray(ground_position_km(target.model_dump()))
    position = model.orbits[sat](at)
    if np.dot(position - point, point / RADII**2) <= 0:
        return None
    ray = model.orbit_basis(sat, at).T @ unit(point - position)
    axis = np.asarray(camera.mount.axis)
    rot, _ = Rotation.align_vectors([ray], [axis])
    return tuple(rot.as_euler("ZYX", degrees=True))


def observed_target(model, sat, camera, target, at):
    point = np.asarray(ground_position_km(target.model_dump()))
    position, body = model.pose(sat, at)
    origin = position + body @ np.asarray(camera.mount.position_m) * .001
    line = unit(point - origin)
    axis = body @ np.asarray(camera.mount.axis)
    error = float(np.degrees(np.arccos(np.clip(line @ axis, -1, 1))))
    mount = np.asarray(camera.mount.position_m)
    body_ray = body.T @ line
    clearance = np.linalg.norm(mount - min(0., mount @ body_ray) * body_ray)
    visible = (np.dot(origin-point, point/RADII**2) > 0 and error <= camera.half_fov_deg
               and clearance + 1e-8 >= model.platforms[sat].body_radius_m)
    return visible, dict(target=target.model_dump(), target_itrs_km=point.tolist(), pointing_error_deg=error)
