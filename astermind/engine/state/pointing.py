"""Time-aligned spacecraft attitudes and two-ended terminal pointing tests."""
from functools import lru_cache
from bisect import bisect_right
from itertools import product
import math
from threading import RLock

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, Slerp

from astermind.builder.config.platform import CommTerminal, LaserTerminal, read_platform

_dynamics_lock = RLock()


def unit(v):
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        raise ValueError("undefined direction for coincident points or degenerate orbit")
    return v / norm


def az_el(dev, rays):
    """Signed mechanical angles in the installed optical head's zero frame."""
    pole = dev.gimbal.elevation_pole_body
    x = rays @ dev.mount.axis
    y = rays @ np.cross(pole, dev.mount.axis)
    return np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(rays @ pole, np.hypot(x, y)))


def head_axis_body(dev, angles):
    az, el = np.moveaxis(np.radians(angles), -1, 0)
    pole = np.asarray(dev.gimbal.elevation_pole_body)
    forward = np.asarray(dev.mount.axis)
    horizontal = np.cos(az)[...,None]*forward + np.sin(az)[...,None]*np.cross(pole, forward)
    return np.cos(el)[...,None]*horizontal + np.sin(el)[...,None]*pole


def gimbal_motion(gimbal, demand, times):
    """Follow a dedicated peer through loss of optical lock, respecting signed axis stops."""
    stops = np.asarray(gimbal.travel)
    commands = np.clip(demand, stops[:, 0], stops[:, 1])
    if gimbal.continuous_azimuth:
        commands[:,0] = np.unwrap(commands[:,0], period=360.)
    rates = np.asarray(gimbal.rates)
    steps = np.diff(times)[:, None] * rates
    initial = gimbal.initial_az_el_deg
    if initial is None and np.all(np.abs(np.diff(commands, axis=0)) <= steps):
        return commands
    actual = commands.copy()
    if initial is not None:
        for k, angle in enumerate(initial):
            if angle is not None and np.isfinite(rates[k]):
                if k == 0 and gimbal.continuous_azimuth:
                    angle = commands[0,0] + (angle-commands[0,0]+180.) % 360. - 180.
                actual[0,k] = angle
    for i, travel in enumerate(steps, 1):
        actual[i] = actual[i-1] + np.clip(commands[i] - actual[i-1], -travel, travel)
    return actual


def gimbal_error_urad(demand, actual):
    """Angular separation, retaining precision at microradian offsets."""
    az, el = np.moveaxis(np.radians(demand), -1, 0)
    a, e = np.moveaxis(np.radians(actual), -1, 0)
    h = np.sin((el-e)/2)**2 + np.cos(el)*np.cos(e)*np.sin((az-a)/2)**2
    return 2e6 * np.arcsin(np.sqrt(np.clip(h, 0., 1.)))


def shared_slew(dev, demand, previous, start, end):
    """Follow a moving target and retain the release angle, including during an interrupted slew."""
    gimbal, fine = dev.gimbal, dev.fine_pointing
    bounds = np.asarray(gimbal.travel).T
    rates = np.asarray(gimbal.rates)
    def step(origin, target, dt):
        delta = np.clip(target, *bounds) - origin
        if gimbal.continuous_azimuth:
            delta[0] = (delta[0]+180.) % 360. - 180.
        travel = np.array([dt*r if math.isfinite(r) else math.inf for r in rates])
        return origin + np.clip(delta, -travel, travel)

    target = demand(start)
    initial = np.clip(target, *bounds)
    if previous is not None:
        for i, angle in enumerate(previous):
            if angle is not None:
                initial[i] = angle
    times = [start]
    commands = [step(initial, target, 0.)]
    cap = (fine.acquisition_half_angle_urad or math.inf) - fine.coarse_error_urad
    tracking = (fine.correction_range_urad if fine.allowed_error_urad is None else
                fine.correction_range_urad + fine.allowed_error_urad - fine.coarse_error_urad - fine.residual_error_urad)
    tolerance = min(cap, tracking) + 1e-6
    error = gimbal_error_urad(target, commands[0])
    capture = start if error <= tolerance else None
    while times[-1] < end and error > 1e-6:
        t = min(times[-1]+1., end)
        target = demand(t)
        cmd = step(commands[-1], target, t-times[-1])
        error = gimbal_error_urad(target, cmd)
        if capture is None and error <= tolerance:
            lo, hi = times[-1], t
            while hi-lo > 1e-6:
                mid = (lo+hi)/2
                aim = demand(mid)
                if gimbal_error_urad(aim, step(commands[-1],aim,mid-times[-1])) <= tolerance:
                    hi = mid
                else:
                    lo = mid
            capture = hi
        times.append(t)
        commands.append(cmd)

    def orientation(t):
        if t >= times[-1] and error <= 1e-6:
            return np.clip(demand(t), *bounds)
        j = max(0, bisect_right(times,t)-1)
        return step(commands[j], demand(t), t-times[j])
    return capture if capture is not None else end, orientation


def fine_residual_urad(fine, coarse_lag_urad):
    coarse_error = fine.coarse_error_urad + coarse_lag_urad
    return np.maximum(0., coarse_error - fine.correction_range_urad) + fine.residual_error_urad


def terminal_limits(dev, radius, direction, before, after, dt, coarse_lag_urad=0.):
    """Return the acquisition mask and ordered tracking failures for one aperture."""
    offset = np.asarray(dev.mount.position_m)
    closest = offset - np.minimum(0., direction @ offset)[..., None] * direction
    blocked = np.linalg.norm(closest, axis=-1) + 1e-8 < radius
    gimbal = getattr(dev, "gimbal", None)
    if gimbal is None:
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(dev.mount.axis, direction), axis=-1),
                                      direction @ dev.mount.axis))
        rate = np.degrees(np.linalg.norm(after - before, axis=-1) / dt)
        return angle <= dev.capture_deg + 1e-9, (
            ("body_occluded", blocked), ("pointing_limit", angle > dev.track_deg + 1e-9),
            ("tracking_rate", rate > dev.max_track_deg_s))

    fine = dev.fine_pointing
    coarse_error = fine.coarse_error_urad + coarse_lag_urad
    capture = coarse_error <= (fine.acquisition_half_angle_urad or math.inf)
    residual = fine_residual_urad(fine, coarse_lag_urad)
    fine_failure = (residual > fine.allowed_error_urad if fine.allowed_error_urad is not None else
                    coarse_lag_urad > fine.correction_range_urad + 1e-6)
    if (gimbal.continuous_azimuth and gimbal.elevation_deg is None and
            gimbal.azimuth_rate_deg_s is None and gimbal.elevation_rate_deg_s is None):
        return capture, (("body_occluded", blocked), ("fine_pointing_error", fine_failure))
    az, el = az_el(dev, direction)
    az0, el0 = az_el(dev, before)
    az1, el1 = az_el(dev, after)
    # Signed hard stops: moving between +174 and -174 degrees cannot take a shortcut through ±180.
    (az_lo, az_hi), (el_lo, el_hi) = gimbal.travel
    az_diff = az1 - az0
    if gimbal.continuous_azimuth:
        az_diff = (az_diff + 180.) % 360. - 180.
    az_rate, el_rate = gimbal.rates
    return capture, (
        ("body_occluded", blocked),
        ("azimuth_limit", (az < az_lo - 1e-9) | (az > az_hi + 1e-9)),
        ("elevation_limit", (el < el_lo - 1e-9) | (el > el_hi + 1e-9)),
        ("azimuth_rate", np.abs(az_diff) > az_rate * dt + 1e-9),
        ("elevation_rate", np.abs(el1 - el0) > el_rate * dt + 1e-9),
        ("fine_pointing_error", fine_failure))


@lru_cache(maxsize=1)
def earth_orientation_table():
    from astropy.utils.iers import IERS_A
    from astermind.builder.orbit.sgp4.frames import _PINNED_IERS_A_PATH, _PINNED_IERS_README_PATH
    return IERS_A.open(str(_PINNED_IERS_A_PATH), readme=str(_PINNED_IERS_README_PATH))


def earth_rotations(epoch, seconds):
    """IAU 2006/2000A celestial-to-terrestrial rotations using the orbit module's IERS table."""
    import erfa
    from astropy import units as u
    from astropy.time import Time

    t = Time(epoch, scale="utc") + np.asarray(seconds) * u.s
    table = earth_orientation_table()
    dut, status = table.ut1_utc(t, return_status=True)
    if np.any(status < 0):
        raise ValueError("attitude epoch outside bundled Earth-orientation coverage")
    t.delta_ut1_utc = dut
    xp, yp = table.pm_xy(t)
    return erfa.c2t06a(t.tt.jd1, t.tt.jd2, t.ut1.jd1, t.ut1.jd2,
                       xp.to_value(u.rad), yp.to_value(u.rad))


class PointingModel:
    def __init__(self, trace, platforms, ground, *, sample_hold=False, grid_nodes=(), single_peer_nodes=(),
                 dedicated_grid=False):
        self.sample_hold = sample_hold
        self.single_peer_nodes = frozenset(single_peer_nodes)
        self.platforms = {p.id: p for p in map(read_platform, platforms)}
        self.grid_ports = {}
        for node, platform in self.platforms.items():
            lasers = [d for d in platform.devices if isinstance(d, LaserTerminal)]
            roles = {d.id: d.grid_port for d in lasers if d.grid_port}
            if not dedicated_grid and not roles and node in grid_nodes:
                # Older four-face Grid assemblies identify their ports by mounting axis.
                axes = {(1,0,0): "forward", (-1,0,0): "aft", (0,1,0): "right", (0,-1,0): "left"}
                legacy = {d.id: axes[d.mount.axis] for d in lasers if d.mount.axis in axes}
                if len(legacy) == len(set(legacy.values())) == 4:
                    roles = legacy
            if roles or (dedicated_grid and node in grid_nodes):
                self.grid_ports[node] = roles
        self.shared_drives = {(n,d.id): d for n,p in self.platforms.items() for d in p.devices
                              if isinstance(d,LaserTerminal) and d.gimbal and n not in self.single_peer_nodes
                              and d.id not in self.grid_ports.get(n,{}) and any(map(math.isfinite,d.gimbal.rates))}
        self.start, self.end = (float(trace.time[k]) for k in ("start_s", "end_s"))
        self.ground = ground
        # Resolve rotations independently of the (often 60 s) orbit sampling grid.
        speed = max(np.linalg.norm(p.attitude.omega_body_deg_s) *
                    math.sqrt(max(p.attitude.principal_inertia_kg_m2) /
                              min(p.attitude.principal_inertia_kg_m2)) for p in self.platforms.values())
        self.step = min(1., 2. / max(2., speed))
        count = math.ceil((self.end - self.start) / self.step) + 1
        self.times = self.start + np.arange(count) * self.step
        orbit_times = sorted({float(row["time_s"]) for row in trace.ephemeris_samples})
        rotations = Rotation.from_matrix(earth_rotations(trace.time["epoch"], orbit_times))
        self.earth = Slerp(orbit_times, rotations)
        samples = {}
        for row in trace.ephemeris_samples:
            samples.setdefault(row["satellite_id"], []).append(row)
        self.orbits = {}
        for node, rows in samples.items():
            rows.sort(key=lambda r: r["time_s"])
            self.orbits[node] = CubicHermiteSpline([r["time_s"] for r in rows],
                                                   [r["position_itrs_km"] for r in rows],
                                                   [r["velocity_itrs_km_s"] for r in rows])
        try:
            from .basilisk_attitude import propagate
        except ImportError as exc:
            raise ValueError("安装 AsterMind[attitude] 后可以运行姿态仿真") from exc
        self.relative = {}
        self.initial_basis = {}
        self.command_times = {}
        self.attitude_versions = {}
        for node, platform in self.platforms.items():
            if platform.attitude.mode == "sequence":
                self.set_sequence(node, platform.attitude)
                continue
            with _dynamics_lock:
                matrices = propagate(platform.attitude, count, self.step)
            rotation = Rotation.from_matrix(matrices)
            self.relative[node] = rotation[0] if len(rotation) == 1 else Slerp(self.times, rotation)
            self.initial_basis[node] = self.earth(self.start).as_matrix().T @ self.orbit_basis(node, self.start)
        self._install_caches(orbit_times)

    def worker_state(self, nodes):
        # SciPy splines and rotations are immutable. Send only the endpoints
        # in this worker's edge partition and recreate its local lookup caches.
        state = {key: getattr(self, key) for key in ("sample_hold", "start", "end", "times", "step", "earth")}
        for key in ("platforms", "grid_ports", "orbits", "relative", "initial_basis", "ground",
                    "command_times", "attitude_versions"):
            state[key] = {k: v for k, v in getattr(self, key).items() if k in nodes}
        state["shared_drives"] = {k: v for k, v in self.shared_drives.items() if k[0] in nodes}
        state["single_peer_nodes"] = self.single_peer_nodes.intersection(nodes)
        return state

    def fork(self):
        """Share ephemerides, isolate attitude commands and node-versioned caches."""
        from copy import copy
        model = copy(self)
        for name in ("platforms", "relative", "command_times", "attitude_versions"):
            setattr(model, name, getattr(self, name).copy())
        model._install_caches(self.earth.times)
        return model

    def _install_caches(self, orbit_times):
        self.replay_cache = {}
        @lru_cache(maxsize=2048)
        def pose(node, t, version):
            return self._pose(node, t)
        self.pose = lambda node, t: pose(node, t, self.attitude_versions.get(node, 0))
        if self.sample_hold or any(isinstance(d, LaserTerminal) and d.gimbal for p in self.platforms.values()
                              for d in p.devices):
            self.sample_times = np.asarray(orbit_times) if self.sample_hold else np.minimum(self.times, self.end)
            self.sampled_ports = self._attitude_cache(self._sampled_ports, (0,))
            self.gimbal_history = self._attitude_cache(self._gimbal_history, (0, 2))
        if self.sample_hold:
            self.sampled_options = self._attitude_cache(self._sampled_options, (0, 1))

    def _attitude_cache(self, build, node_indices):
        # Keep one generation per key. Changing one satellite leaves its peers' other links warm.
        entries = {}
        def lookup(*args):
            versions = tuple(self.attitude_versions.get(args[i], 0) for i in node_indices)
            item = entries.get(args)
            if item is None or item[0] != versions:
                item = entries[args] = versions, build(*args)
            return item[1]
        return lookup

    @staticmethod
    def sequence_samples(attitude):
        keys = attitude.samples
        rotations = Rotation.from_quat([k.quaternion_xyzw for k in keys])
        angles = np.degrees((rotations[:-1].inv() * rotations[1:]).magnitude())
        return np.concatenate([np.linspace(a.time_s, b.time_s,
            max(1, math.ceil(angle/2)), endpoint=False) for a,b,angle in zip(keys, keys[1:], angles)]
            + [[keys[-1].time_s]])

    def set_sequence(self, node, attitude):
        self.relative[node] = Slerp([s.time_s for s in attitude.samples],
                                    Rotation.from_quat([s.quaternion_xyzw for s in attitude.samples]))
        self.command_times[node] = self.sequence_samples(attitude)
        self.platforms[node] = self.platforms[node].model_copy(update={"attitude": attitude})
        self.attitude_versions[node] = self.attitude_versions.get(node, 0) + 1

    def motion_span(self, node, attitude, now):
        """Bound changed orbit-relative SLERP segments, including the angular-rate stencil."""
        old = self.relative[node]
        new = Slerp([s.time_s for s in attitude.samples],
                    Rotation.from_quat([s.quaternion_xyzw for s in attitude.samples]))
        knots = np.unique(np.clip([now, self.end, *getattr(old, "times", ()), *new.times], now, self.end))
        if len(knots) < 2:
            return None
        probes = np.sort(np.r_[knots, (knots[:-1] + knots[1:]) / 2])
        previous = old(np.minimum(probes, old.times[-1])) if isinstance(old, Slerp) else old
        different = (previous.inv() * new(np.minimum(probes, new.times[-1]))).magnitude() != 0
        changed = np.flatnonzero(different[:-2:2] | different[1::2] | different[2::2])
        if len(changed):
            return max(now, knots[changed[0]] - .01), min(self.end, knots[changed[-1]+1] + .01)

    def orbit_basis(self, node, t):
        position = self.orbits[node](t)
        lo, hi = max(self.start, t - .02), min(self.end, t + .02)
        inertial_velocity = (self.earth(hi).inv().apply(self.orbits[node](hi)) -
                             self.earth(lo).inv().apply(self.orbits[node](lo))) / (hi - lo)
        z = -unit(position)
        y = unit(np.cross(z, self.earth(t).apply(inertial_velocity)))
        return np.column_stack((np.cross(y, z), y, z))

    def _pose(self, node, t):
        if node in self.ground:
            return np.asarray(self.ground[node]), None
        position = self.orbits[node](t)
        if node not in self.platforms:
            return position, None
        rotation = self.relative[node]
        if self.platforms[node].attitude.mode == "sequence":
            basis = self.orbit_basis(node, t) @ rotation(min(t, rotation.times[-1])).as_matrix()
        elif isinstance(rotation, Slerp):
            basis = self.earth(t).as_matrix() @ self.initial_basis[node] @ rotation(t).as_matrix()
        else:
            basis = self.orbit_basis(node, t) @ rotation.as_matrix()
        return position, basis

    def replay_states(self, node, times):
        """Evaluate the same orbit and commanded attitude splines on the replay grid."""
        t = np.asarray(times, dtype=float)
        orbit = self.orbits[node]
        pos = orbit(t)
        lo, hi = np.maximum(self.start, t - .02), np.minimum(self.end, t + .02)
        earth = self.earth(t)
        vel = self.earth(hi).inv().apply(orbit(hi)) - self.earth(lo).inv().apply(orbit(lo))
        z = -pos / np.linalg.norm(pos, axis=1)[:, None]
        y = np.cross(z, earth.apply(vel))
        y /= np.linalg.norm(y, axis=1)[:, None]
        basis = np.stack((np.cross(y, z), y, z), axis=-1)
        rotation = self.relative[node]
        if self.platforms[node].attitude.mode == "sequence":
            body = basis @ rotation(np.minimum(t, rotation.times[-1])).as_matrix()
        elif isinstance(rotation, Slerp):
            body = earth.as_matrix() @ self.initial_basis[node] @ rotation(t).as_matrix()
        else:
            body = basis @ rotation.as_matrix()
        relative = Rotation.from_matrix(basis.transpose(0, 2, 1) @ body).as_quat()
        return pos, body, relative

    def terminals(self, node, kind):
        if node not in self.platforms:
            return (None,)
        return tuple(d for d in self.platforms[node].devices if isinstance(d, CommTerminal) and d.kind == kind)

    def port_matches(self, node, device, role):
        roles = self.grid_ports.get(node)
        return roles is None or not isinstance(device, LaserTerminal) or roles.get(device.id) == role

    def _follows_grid_peer(self, node, device, role):
        return (isinstance(device, LaserTerminal) and device.gimbal is not None
                and (device.gimbal.azimuth_rate_deg_s is not None or device.gimbal.elevation_rate_deg_s is not None)
                and (node in self.single_peer_nodes or
                     (role is not None and self.grid_ports.get(node, {}).get(device.id) == role)))

    def line(self, nodes, devices, t):
        poses = [self.pose(node, t) for node in nodes]
        points = [p if dev is None else p + basis @ dev.mount.position_m * .001
                  for (p, basis), dev in zip(poses, devices)]
        delta = points[1] - points[0]
        if np.linalg.norm(delta) < 1e-9:
            return None
        ray = unit(delta)
        return [None if dev is None else basis.T @ direction
                for (_, basis), dev, direction in zip(poses, devices, (ray, -ray))]

    def head_command(self, node, dev, peer, other_id, role, demanded, t):
        """Actual signed coarse-axis command for a designated peer at the requested clock time."""
        g = dev.gimbal
        target = np.clip(demanded, *np.asarray(g.travel).T)
        if not self._follows_grid_peer(node, dev, role):
            return target
        index = bisect_right(self.sample_times, t) - 1
        last = self.gimbal_history(node, dev.id, peer, other_id)[index]
        delta = target - last
        if g.continuous_azimuth:
            delta[0] = (delta[0]+180.) % 360. - 180.
        travel = np.array([r*(t-self.sample_times[index]) if math.isfinite(r) else math.inf for r in g.rates])
        return last + np.clip(delta, -travel, travel)

    def _laser_pair(self, nodes, pair):
        return tuple(next(d for d in self.terminals(node, "laser")
                          if (d.id if d else None) == key)
                     for node, key in zip(nodes, pair))

    def _head_demand(self, nodes, devices, index):
        def demand(t):
            rays = self.line(nodes, devices, t)
            return np.array(az_el(devices[index], rays[index])) if rays is not None else np.zeros(2)

        return demand

    def acquire_shared_heads(self, edge, pair, start, drives):
        """Reserve shared heads while slewing from their last physical orientation to a new peer."""
        nodes = edge["endpoint_a"], edge["endpoint_b"]
        keys = tuple(zip(nodes, pair))
        moving = [i for i,key in enumerate(keys) if key in self.shared_drives]
        if not moving:
            return start
        devices = self._laser_pair(nodes, pair)
        aligned = start
        for i in moving:
            dev = devices[i]
            previous = drives.get(keys[i], dev.gimbal.initial_az_el_deg)
            if callable(previous):
                previous = previous(start)
            demand = self._head_demand(nodes, devices, i)
            catch, command = shared_slew(dev, demand, previous, start, self.end)
            aligned = max(aligned, catch)
            drives[keys[i]] = command
        return aligned

    def transmit_residuals(self, edge, pair, drives):
        """Return an evaluator of each selected transmit head's fine residual in µrad."""
        nodes = edge["endpoint_a"], edge["endpoint_b"]
        roles = edge.get("grid_ports", (None, None))
        devices = self._laser_pair(nodes, pair)
        tracked = [
            i for i, dev in enumerate(devices)
            if isinstance(dev, LaserTerminal) and dev.gimbal is not None
        ]
        fixed = {}
        for i in tracked:
            dev = devices[i]
            if (drives[i] is None and dev.gimbal.continuous_azimuth and dev.gimbal.elevation_deg is None
                    and all(math.isinf(rate) for rate in dev.gimbal.rates)):
                fixed[nodes[i]] = float(fine_residual_urad(dev.fine_pointing, 0.))
        tracked = [i for i in tracked if nodes[i] not in fixed]
        if not tracked:
            def constant(t):
                return fixed
            constant.residuals = fixed
            return constant
        def evaluate(t):
            sample = self.sample_times[bisect_right(self.sample_times, t) - 1] if self.sample_hold else t
            rays_at = {}
            result = dict(fixed)
            for i in tracked:
                dev = devices[i]
                other = devices[1 - i]
                # Shared drives follow the acquisition trajectory on the event clock.
                at = t if drives[i] is not None else sample
                if at not in rays_at:
                    rays_at[at] = self.line(nodes, devices, at)
                rays = rays_at[at]
                if rays is None:
                    continue
                demanded = np.array(az_el(dev, rays[i]))
                if drives[i] is not None:
                    actual = drives[i](t)
                else:
                    actual = self.head_command(nodes[i], dev, nodes[1 - i],
                                               other.id if other else None, roles[i], demanded, at)
                lag = gimbal_error_urad(demanded, actual)
                if lag < 1e-6:
                    lag = 0.
                result[nodes[i]] = float(fine_residual_urad(dev.fine_pointing, lag))
            return result

        return evaluate

    def options(self, edge, t):
        nodes = edge["endpoint_a"], edge["endpoint_b"]
        kind = "rf" if edge["kind"] == "sgl" else "laser"
        roles = edge.get("grid_ports", (None, None))
        if self.sample_hold:
            index = bisect_right(self.sample_times, t) - 1
            return self.sampled_options(*nodes, kind, *roles)[index]
        choices = [tuple(d for d in self.terminals(n, kind) if self.port_matches(n, d, role))
                   for n, role in zip(nodes, roles)]
        capture, track = [], []
        reason = next((f"missing_{kind}:{n}" for n, ds in zip(nodes, choices) if not ds), None)
        lo, hi = max(self.start, t - .01), min(self.end, t + .01)
        for devices in product(*choices):
            rays = self.line(nodes, devices, t)
            before, after = self.line(nodes, devices, lo), self.line(nodes, devices, hi)
            if rays is None or before is None or after is None:
                reason = "coincident_apertures"
                continue
            can_capture = True
            for i, dev in enumerate(devices):
                if dev is None:
                    continue
                lag = 0.
                if self._follows_grid_peer(nodes[i], dev, roles[i]):
                    other = devices[1-i]
                    demanded = np.array(az_el(dev, rays[i]))
                    actual = self.head_command(nodes[i],dev,nodes[1-i],other.id if other else None,roles[i],demanded,t)
                    lag = gimbal_error_urad(demanded, actual)
                cap, failures = terminal_limits(dev, self.platforms[nodes[i]].body_radius_m,
                                               rays[i], before[i], after[i], hi-lo, lag)
                why = next((name for name, failed in failures if failed), None)
                if why is None:
                    can_capture &= cap
                    continue
                reason = f"{why}:{nodes[i]}/{dev.id}"
                break
            else:
                pair = tuple(d.id if d else None for d in devices)
                track.append(pair)
                if can_capture:
                    capture.append(pair)
        return tuple(capture), tuple(track), None if capture else ("outside_capture_cone" if track else reason)

    def _sampled_ports(self, node, kind):
        """Aperture positions and body frames at every sample and its rate stencil."""
        return self._ports_at(node, kind, self.sample_times)

    def _ports_at(self, node, kind, t):
        pos, frames = self._body_frames(node, t)
        return self._mounted_ports(node, kind, pos, frames)

    def _mounted_ports(self, node, kind, pos, frames):
        if frames is None:
            return [(None, pos.reshape(-1, 3, 3), None)]
        return [(dev, (pos + (frames @ dev.mount.position_m)*.001).reshape(-1, 3, 3),
                 frames.reshape(-1, 3, 3, 3)) for dev in self.terminals(node, kind)]

    def _body_frames(self, node, t):
        times = np.column_stack((t, np.maximum(self.start, t-.01), np.minimum(self.end, t+.01))).ravel()
        if node in self.ground:
            return np.broadcast_to(self.ground[node], (len(times), 3)), None
        orbit = self.orbits[node]
        pos = orbit(times)
        if node not in self.platforms:
            return pos, None
        rotation = self.relative[node]
        if self.platforms[node].attitude.mode == "free":
            frames = self.earth(times).as_matrix() @ self.initial_basis[node] @ rotation(times).as_matrix()
        else:
            lo, hi = np.maximum(self.start, times-.02), np.minimum(self.end, times+.02)
            v = self.earth(hi).inv().apply(orbit(hi)) - self.earth(lo).inv().apply(orbit(lo))
            z = -pos / np.linalg.norm(pos, axis=1)[:, None]
            y = np.cross(z, self.earth(times).apply(v))
            y /= np.linalg.norm(y, axis=1)[:, None]
            relative = (rotation(np.minimum(times, rotation.times[-1])) if isinstance(rotation,Slerp)
                        else rotation)
            frames = np.stack((np.cross(y, z), y, z), axis=-1) @ relative.as_matrix()
        return pos, frames

    def _sampled_options(self, a, b, kind, role_a, role_b):
        """Evaluate pairs across a complete discrete timeline once, including body occultation."""
        return self._options_at(a, b, kind, role_a, role_b, self.sample_times, self.sampled_ports)

    def _options_at(self, a, b, kind, role_a, role_b, t, ports_for):
        if not len(t):
            return []
        ports = [[p for p in ports_for(n, kind) if self.port_matches(n, p[0], role)]
                 for n, role in ((a, role_a), (b, role_b))]
        dt = np.minimum(self.end, t+.01) - np.maximum(self.start, t-.01)
        capture, track, pairs = [], [], []
        missing = next((f"missing_{kind}:{n}" for n, ds in zip((a, b), ports) if not ds), None)
        reasons = np.full(len(t), missing, dtype=object)
        for p, q in product(*ports):
            ray = q[1] - p[1]
            lengths = np.linalg.norm(ray, axis=-1)
            valid = (lengths >= 1e-9).all(axis=1)
            ray /= np.maximum(lengths, 1e-9)[..., None]
            reasons[~valid] = "coincident_apertures"
            acquire = valid.copy()
            for node, (dev, _, frames), sign, role in ((a,p,1,role_a), (b,q,-1,role_b)):
                if dev is None:
                    continue
                gimbal = getattr(dev, "gimbal", None)
                if (gimbal and gimbal.continuous_azimuth and gimbal.elevation_deg is None
                        and all(math.isinf(rate) for rate in gimbal.rates)):
                    direction = sign * np.einsum("tij,ti->tj", frames[:, 0], ray[:, 0])
                    cap, failures = terminal_limits(dev, self.platforms[node].body_radius_m,
                                                     direction, None, None, dt)
                    for failure, mask in failures:
                        reasons[valid & mask] = f"{failure}:{node}/{dev.id}"
                        valid &= np.logical_not(mask)
                    acquire &= cap
                    continue
                rays = sign * np.einsum("tsij,tsi->tsj", frames, ray)
                direction = rays[:, 0]
                lag = 0.
                if self._follows_grid_peer(node, dev, role):
                    demand = np.column_stack(az_el(dev, direction))
                    if t is self.sample_times:
                        actual = gimbal_motion(dev.gimbal, demand, t)
                    else:
                        peer, other = (b, q[0]) if node == a else (a, p[0])
                        actual = np.array([self.head_command(node, dev, peer, other.id if other else None,
                                                             role, angles, at) for angles, at in zip(demand, t)])
                    lag = gimbal_error_urad(demand, actual)
                cap, failures = terminal_limits(dev, self.platforms[node].body_radius_m,
                                               direction, rays[:, 1], rays[:, 2], dt, lag)
                for failure, mask in failures:
                    reasons[valid & mask] = f"{failure}:{node}/{dev.id}"
                    valid &= np.logical_not(mask)
                acquire &= cap
            pairs.append(tuple(port[0].id if port[0] else None for port in (p,q)))
            track.append(valid)
            capture.append(valid & acquire)
        # Contacts often have identical terminal options for hundreds of
        # samples. Materialize the tuple once per run of equal masks.
        changed = reasons[1:] != reasons[:-1]
        for mask in (*capture, *track):
            changed |= mask[1:] != mask[:-1]
        result = []
        for start, end in zip(np.r_[0, np.flatnonzero(changed) + 1],
                              np.r_[np.flatnonzero(changed) + 1, len(t)]):
            c = tuple(pair for pair, mask in zip(pairs, capture) if mask[start])
            k = tuple(pair for pair, mask in zip(pairs, track) if mask[start])
            result.extend([(c, k, None if c else "outside_capture_cone" if k else reasons[start])] * (end-start))
        return result

    def _gimbal_history(self, node, device, peer, other):
        def port(n, ident):
            return next(p for p in self.sampled_ports(n, "laser") if (p[0].id if p[0] else None) == ident)
        dev, aperture, frames = port(node, device)
        _, remote, _ = port(peer, other)
        ray = remote[:, 0] - aperture[:, 0]
        body = np.einsum("tij,ti->tj", frames[:, 0], ray)
        demand = np.column_stack(az_el(dev, body))
        return gimbal_motion(dev.gimbal, demand, self.sample_times)

    def probe_times(self, edge, start, end):
        knots = [t for key in ("endpoint_a", "endpoint_b")
                 for t in self.command_times.get(edge[key], ()) if start < t < end]
        return np.unique([start, *self.times[np.searchsorted(self.times, start, side="right"):
                                             np.searchsorted(self.times, end)], *knots, end])

    def probe_options(self, edge, times, port_cache=None):
        if self.sample_hold:
            return [self.options(edge, t) for t in times]
        times = np.asarray(times)
        if len(times) > 1024:
            return [row for chunk in np.array_split(times, math.ceil(len(times)/1024))
                    for row in self.probe_options(edge, chunk)]
        grid = times.tobytes() if port_cache is not None else None
        def ports(node, kind):
            if port_cache is None:
                if hasattr(self, "sampled_ports") and len(times) > 1:
                    indices = np.searchsorted(self.sample_times, times)
                    if np.all(indices < len(self.sample_times)) and np.array_equal(self.sample_times[indices], times):
                        return [(d, pos[indices], None if frames is None else frames[indices])
                                for d, pos, frames in self.sampled_ports(node, kind)]
                return self._ports_at(node, kind, times)
            key = node, kind, self.attitude_versions.get(node, 0), grid
            if key not in port_cache:
                port_cache[key] = self._ports_at(node, kind, times)
            return port_cache[key]
        return self._options_at(edge["endpoint_a"], edge["endpoint_b"], "rf" if edge["kind"] == "sgl" else "laser",
                                *edge.get("grid_ports", (None, None)), times, ports)

    def changes(self, edge, start, end, *, samples=None):
        """Bracket changes of each terminal pair and refine observed crossings to 1 µs."""
        times = self.probe_times(edge, start, end)
        probes = self.probe_options(edge, times)
        if samples is not None:
            samples.update(zip(times, probes))
        lo, previous = times[0], probes[0]
        bounds, tests = [], []
        for hi, current in zip(times[1:], probes[1:]):
            if current != previous:
                # Different pairs can cross at different times in the same bracket.
                for column in (0, 1):
                    for pair in set(previous[column]) ^ set(current[column]):
                        bounds.append((lo, hi))
                        tests.append((column, pair, pair in previous[column]))
                yield hi
            lo, previous = hi, current
        if bounds:
            left, right = np.array(bounds).T
            while (active := np.flatnonzero(right - left > 1e-6)).size:
                mid = (left[active] + right[active]) / 2
                unique, inverse = np.unique(mid, return_inverse=True)
                values = self.probe_options(edge, unique)
                for i, at, sample in zip(active, mid, inverse):
                    column, pair, old = tests[i]
                    if (pair in values[sample][column]) == old:
                        left[i] = at
                    else:
                        right[i] = at
            yield from right
