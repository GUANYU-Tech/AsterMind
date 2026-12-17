"""Optical collection, local image binning and delivery on the simulation clock."""

from collections import Counter
from time import perf_counter
import numpy as np
from scipy.spatial.transform import Rotation
from astermind.builder.config.observation import FixedPhoto, StripObservation
from astermind.builder.config.platform import GPU, OpticalCamera, Storage
from astermind.engine.image_storage import ImageStorage
from astermind.engine.optical_strip import collect_strip
from astermind.engine.state.network import ground_position_km
from astermind.engine.state.pointing import az_el, gimbal_motion, gimbal_error_urad, unit


def detector_axes(camera, angles=None):
    """Return sensor forward, column and vertical axes in the satellite body frame."""
    forward = np.asarray(camera.mount.axis)
    reference = np.eye(3)[0 if abs(forward[0]) < 0.95 else 1]
    right = unit(reference - forward * np.dot(reference, forward))
    if angles is not None:
        pole = np.asarray(camera.gimbal.elevation_pole_body)
        az, el = np.moveaxis(np.radians(angles), -1, 0)
        az_rotation = Rotation.from_rotvec(az[..., None] * pole)
        el_rotation = Rotation.from_rotvec(el[..., None] * np.cross(forward, pole))
        orientation = az_rotation * el_rotation
        forward, right = orientation.apply(forward), orientation.apply(right)
    return forward, right, np.cross(forward, right)


def acquisition(model, task, camera, start, stop, previous_head=None):
    """Sample camera/hull/target geometry at 0.25 s and at every commanded attitude knot."""
    sat = model.platforms[task.satellite]
    target = np.asarray(ground_position_km(task.target.model_dump()))
    normal = unit(target / np.square([6378.137, 6378.137, 6356.752314245]))
    knots = [t for t in model.command_times.get(sat.id, ()) if start < t < stop]
    times = np.unique(np.r_[np.arange(start, stop, 0.25), knots, stop])
    mount = np.asarray(camera.mount.position_m)
    poses = [model.pose(sat.id, float(t)) for t in times]
    basis = np.array([b for _, b in poses])
    origins = np.array([p for p, _ in poses]) + (basis @ mount) * 0.001
    delta = target - origins
    rays = delta / np.linalg.norm(delta, axis=1)[:, None]
    body_rays = np.einsum("tij,ti->tj", basis, rays)
    angles = None
    if camera.gimbal:
        demanded = np.column_stack(az_el(camera, body_rays))
        drive = camera.gimbal
        if previous_head is not None:
            drive = drive.model_copy(update={"initial_az_el_deg": previous_head})
        angles = gimbal_motion(drive, demanded, times)
    forward, right, up = detector_axes(camera, angles)
    depth = (body_rays * forward).sum(axis=1)
    lateral = np.maximum(abs((body_rays * right).sum(axis=1)), abs((body_rays * up).sum(axis=1)))
    in_frame = (depth > 0) & (lateral <= depth * np.tan(np.radians(camera.half_fov_deg)))
    clear = np.linalg.norm(mount - np.minimum(0.0, body_rays @ mount)[:, None] * body_rays, axis=1)
    visible = (origins - target) @ normal > 0
    stable = np.ones(len(times), dtype=bool)
    if sat.attitude.mode != "nadir" and len(times) > 1:
        if sat.attitude.mode == "sequence":
            series = model.relative[sat.id]
            relative = series(np.minimum(times, series.times[-1]))
        else:
            relative = Rotation.from_matrix(
                np.array([model.orbit_basis(sat.id, t).T for t in times]) @ basis
            )
        rates = np.degrees((relative[:-1].inv() * relative[1:]).magnitude()) / np.diff(times)
        stable[1:] = rates <= 1e-4
    if angles is not None:
        commanded = np.clip(demanded, *np.asarray(drive.travel).T)
        stable &= gimbal_error_urad(commanded, angles) <= 1
    good = visible & in_frame & (clear + 1e-8 >= sat.body_radius_m)
    reasons = Counter()
    since = None
    records = []
    for i, t in enumerate(times):
        reason = (
            "below_horizon"
            if not visible[i]
            else (
                "body_occluded"
                if clear[i] + 1e-8 < sat.body_radius_m
                else "outside_camera_fov" if not good[i] else "maneuvering" if not stable[i] else None
            )
        )
        records.append((float(t), None if angles is None else tuple(angles[i])))
        if reason:
            reasons[reason] += 1
            since = t if reason == "maneuvering" and good[i] else None
            continue
        if since is None:
            since = t
        exposure = float(since + task.settle_s)
        finish = exposure + task.exposure_s
        if t + 1e-10 < finish:
            continue
        mid = exposure + task.exposure_s / 2
        p, b = model.pose(sat.id, mid)

        def angles_at(t):
            return None if angles is None else tuple(np.interp(t, times, angles[:, j]) for j in range(2))

        a, x, y = detector_axes(camera, angles_at(mid))
        records[-1] = (finish, angles_at(finish))
        geometry = dict(
            origin_itrs_km=(p + b @ mount * 0.001).tolist(),
            axis_itrs=(b @ a).tolist(),
            right_itrs=(b @ x).tolist(),
            up_itrs=(b @ y).tolist(),
            half_fov_deg=camera.half_fov_deg,
            midpoint_s=mid,
        )
        return (float(since), exposure, finish, geometry), records, None
    return None, records, reasons.most_common(1)[0][0] if reasons else "insufficient_stable_dwell"


class ObservationRuntime:
    def __init__(self, sim, *, batch_link_updates=False):
        self.sim = sim
        self.results = {}
        self.camera_free = {}
        self.image_stores = {}
        self.camera_head = {}
        self.body_commands = {}
        self.gpu_free = {}
        self.qwen_queues = {}
        self.photo_plans = {}
        self.fixed_photo_devices = {}
        self.commands = []
        self.first_motion = None
        self.pending_projection = set()
        self.requested_link_batching = batch_link_updates
        self.batch_link_updates = False
        self.link_update_pending = False
        self.attitude_before_sample = {}
        self.projection_wall_s = 0.
        self.projection_count = 0
        self.projection_updates = []
        self.changed_gates = set()
        self.changed_budgets = set()
        self.changed_satellites = set()
        self.probe_count = 0
        self.probe_wall_s = 0.

    def plan_batch(self, plans, allocated, fixed_devices=None):
        self.photo_plans = plans
        self.fixed_photo_devices = fixed_devices or {}
        # Before the first maneuver, simultaneous small command uploads see exactly
        # the same physical poses. Publish their combined future topology once.
        config = self.sim.config
        if self.requested_link_batching:
            physical = self.sim.physical
            self.batch_link_updates = (
                physical.pointing.sample_hold
                and not physical.pointing.shared_drives
                and not physical.spec.dynamic_islsim_pointing_loss
                and not physical.spec.faults
                and not (config.observations or config.requests or config.migrations)
            )
        if self.batch_link_updates:
            return
        if len(allocated) < 2 or config.observations or config.requests or config.migrations:
            return
        booked = [plans[t.id] for t in allocated]
        first = min(p["attitude"]["slew_start_s"] for p in booked)
        early = {t.id for t in allocated if plans[t.id]["stages"]["uplink"]["end_s"] < first}
        if len({t.submitted_s for t in allocated}) == 1 and len(early) >= 2:
            self.first_motion = first
            self.pending_projection = early
            self.sim.loop.schedule(first, 0, "batch/pointing_projection", self.flush_projection)

    def flush_projection(self):
        if self.first_motion is not None:
            self.first_motion = None
            self.project_pointing()

    def install_pointing(self, node, sequence, now):
        if self.batch_link_updates:
            started = perf_counter()
            model = self.sim.physical.pointing
            if node not in self.attitude_before_sample:
                self.attitude_before_sample[node] = (
                    model.platforms[node], model.relative[node], model.command_times.get(node)
                )
            model.set_sequence(node, sequence)
            self.probe_wall_s += perf_counter() - started
            return
        self.install_pointing_projection(node, sequence, now)

    def install_pointing_projection(self, node, sequence, now):
        from .state.pointing_update import install_sequence
        started = perf_counter()
        gates, budgets, count = install_sequence(self.sim.physical, node, sequence, now)
        self.changed_gates.update(gates)
        self.changed_budgets.update(budgets)
        self.changed_satellites.add(node)
        self.probe_count += count
        self.probe_wall_s += perf_counter() - started

    def project_pointing(self):
        from .state.pointing_update import publish
        started = perf_counter()
        now = float(self.sim.loop.now_s)
        changed = publish(self.sim.physical, self.changed_gates, self.changed_budgets, now)
        if changed:
            self.sim.host.net._project(changed)
            self.sim.host.schedule_reallocation()
        elapsed = perf_counter() - started + self.probe_wall_s
        self.projection_updates.append(dict(time_s=now, satellites=len(self.changed_satellites),
            link_checks=self.probe_count, allocation_candidates=len(self.changed_gates),
            budget_candidates=len(self.changed_budgets), updated_links=len(changed), wall_s=elapsed,
            **self.sim.physical.pointing_repair_counts))
        self.projection_wall_s += elapsed
        self.projection_count += 1
        self.changed_gates.clear()
        self.changed_budgets.clear()
        self.changed_satellites.clear()
        self.probe_count = 0
        self.probe_wall_s = 0.

    def pointing_changed(self, identity, plans):
        if self.batch_link_updates:
            self.publish_sampled_link_updates()
            return
        if self.first_motion is None:
            self.project_pointing()
            return
        self.pending_projection.discard(identity)
        first = min(p["slew_start_s"] for p in plans.values())
        if not self.pending_projection or first < self.first_motion:
            self.flush_projection()

    def publish_sampled_link_updates(self):
        from bisect import bisect_right
        from .clock import Time

        if self.link_update_pending:
            return
        # Photo commands immediately update the attitude used for exposures.
        # With held link eligibility, combine the network publication just
        # before the next sample, while the current link sample still holds.
        now = self.sim.loop.now_s
        samples = self.sim.physical.pointing.sample_times
        index = bisect_right(samples, float(now))
        if index == len(samples):
            self.flush_sampled_link_updates()
            return
        barrier = Time.from_ticks(Time(float(samples[index])).ticks - 1)
        if barrier <= now:
            self.flush_sampled_link_updates()
            return

        self.link_update_pending = True
        self.sim.loop.schedule(barrier, 0, "photo/link_updates", self.flush_sampled_link_updates)

    def flush_sampled_link_updates(self):
        self.link_update_pending = False
        snapshots = self.attitude_before_sample
        self.attitude_before_sample = {}
        if snapshots:
            model = self.sim.physical.pointing
            final = {node: model.platforms[node].attitude for node in snapshots}
            # Compare the last published attitude with the final attitude
            # of the entire interval. No event observes these intermediate
            # comparisons, and versions always advance to isolate caches.
            for node, (platform, rotation, times) in snapshots.items():
                model.platforms[node] = platform
                model.relative[node] = rotation
                if times is None:
                    model.command_times.pop(node, None)
                else:
                    model.command_times[node] = times
                model.attitude_versions[node] = model.attitude_versions.get(node, 0) + 1
            now = float(self.sim.loop.now_s)
            for node, sequence in final.items():
                self.install_pointing_projection(node, sequence, now)
        self.project_pointing()

    def planned_photo_device(self, task_id):
        processing = self.photo_plans.get(task_id, {}).get("stages", {}).get("processing")
        return processing["device"] if processing else self.fixed_photo_devices.get(task_id)

    def release(self, task, stage, callback):
        scheduled = self.photo_plans.get(task.id, {}).get("stages", {}).get(stage)
        if scheduled and scheduled["start_s"] > self.sim.loop.now_s:
            self.sim.loop.schedule(scheduled["start_s"], 2, task.id + "/release/" + stage,
                                   callback, owner_id=task.id)
        else:
            callback()

    def terminal(self, owner, selected):
        ports = [
            d
            for d in self.sim.topology.devices.values()
            if d.satellite == owner and d.kind == "terminal" and d.external_access
        ]
        if selected is not None:
            matches = [d for d in ports if selected in (d.id, d.device_id)]
            if len(matches) != 1:
                raise ValueError(f"{owner}: unknown or ambiguous downlink terminal {selected}")
            return matches[0].id
        aggregate = f"{owner}/terminal"
        if any(d.id == aggregate for d in ports):
            return aggregate
        if len(ports) > 1:
            raise ValueError(f"{owner}: select a downlink terminal for this observation")
        return ports[0].id if ports else None

    def store_image(self, sat, product):
        for device in sat.devices:
            if isinstance(device, Storage):
                key = (sat.id, device.id)
                if key not in self.image_stores:
                    self.image_stores[key] = ImageStorage(device)
                store = self.image_stores[key]
                if store.write(product):
                    return store
        return None

    def schedule(self, task):
        sim = self.sim
        model = sim.physical.pointing
        sat = model.platforms.get(task.satellite) if model else None
        devices = {d.id: d for d in sat.devices} if sat else {}
        camera = devices.get(task.camera)
        if not isinstance(camera, OpticalCamera) or task.ground_station not in sim.config.ground_owners:
            raise ValueError(f"{task.id}: unknown installed camera or receiving station")
        if isinstance(task, FixedPhoto):
            from .fixed_photo import schedule_fixed_photo
            schedule_fixed_photo(self, task, sat, camera, self.terminal(sat.id, task.source_terminal),
                                 self.terminal(task.ground_station, task.receiving_terminal))
            return
        is_strip = isinstance(task, StripObservation)
        gpu = None if is_strip else task.gpu
        if gpu and not isinstance(devices.get(gpu), GPU):
            raise ValueError(f"{task.id}: processing requires an installed GPU")
        source = self.terminal(sat.id, task.source_terminal)
        receiver = self.terminal(task.ground_station, task.receiving_terminal)
        tied = {
            d.id
            for d in sim.topology.devices.values()
            if d.satellite == sat.id and (d.device_id == gpu or d.id == f"{sat.id}/{gpu}")
        }
        if gpu and any(p.device in tied for c in sim.config.cells for p in c.placements):
            raise ValueError(f"{task.id}: GPU is reserved by a Serving Cell")
        horizon = sim.config.horizon_ns / 1e9
        if task.end_s > horizon:
            raise ValueError(f"{task.id}: observation window exceeds simulation horizon")
        product = task.id + ("/strip" if is_strip else "/image")
        row = self.results[task.id] = dict(status="pending", events=[], product=None)

        def emit(stage, **details):
            row["status"] = stage
            row["events"].append(dict(stage=stage, time_s=float(sim.loop.now_s), **details))

        def at(t, stage, callback):
            sim.loop.schedule(float(t), 1, task.id + "/" + stage, callback)

        def failed(reason):
            emit("failed", reason=str(getattr(reason, "reason", reason)))

        def transmit():
            emit("awaiting_downlink")
            if source is None or receiver is None:
                failed("no_downlink_terminal")
                return
            sim.network.communication_policy.submit_transfer(
                "observation/" + task.id,
                source,
                receiver,
                row["product"]["bytes"],
                lambda: emit("received", product_id=product),
                failed,
            )

        def captured(geometry):
            emit("captured", product_id=product)
            size = camera.pixels
            row["product"] = dict(
                id=product,
                target=task.target.name,
                geometry=geometry,
                raw_bytes=3 * size**2,
                bytes=3 * size**2,
                pixels=size,
                source_pixels=size,
            )
            if not gpu:
                transmit()
                return
            key = (sat.id, gpu)
            begin = max(float(sim.loop.now_s), self.gpu_free.get(key, 0))
            end = begin + size**2 / (1e6 * task.processing_mpix_s)
            self.gpu_free[key] = end
            if end > horizon:
                failed("processing_exceeds_horizon")
                return
            at(begin, "gpu", lambda: emit("processing", gpu=gpu))

            def processed():
                row["product"].update(bytes=3 * (size // 2) ** 2, pixels=size // 2, processing="2x2_bin")
                transmit()

            at(end, "processed", processed)

        def arm():
            emit("searching")
            key = (sat.id, camera.id)
            start = max(float(sim.loop.now_s), self.camera_free.get(key, 0))
            if is_strip:
                if start > task.start_s:
                    failed("camera_busy")
                    return
                # A strip holds the camera head in its current mechanical orientation.
                angles = self.camera_head.get(key)
                if camera.gimbal and angles is None:
                    initial = camera.gimbal.initial_az_el_deg or (0., 0.)
                    angles = np.clip([v or 0. for v in initial], *np.asarray(camera.gimbal.travel).T)
                forward, right, across = detector_axes(camera, angles)
                if angles is not None:
                    self.camera_head[key] = tuple(angles)
                    row["camera_head_samples"] = [dict(time_s=start, axis_body=forward.tolist(),
                                                       right_body=right.tolist())]
                result, reason = collect_strip(model, task, camera, forward, across)
                self.camera_free[key] = task.end_s
                emit("exposing")

                def finish_strip():
                    if reason:
                        failed(reason)
                        return
                    row["product"] = result
                    emit("captured", product_id=product)
                    transmit()

                at(task.end_s, "captured", finish_strip)
                return
            if start >= task.end_s:
                failed("camera_busy")
                return
            shot, heads, reason = acquisition(
                model, task, camera, start, task.end_s, self.camera_head.get(key)
            )
            self.camera_free[key] = shot[2] if shot else task.end_s
            if camera.gimbal:
                self.camera_head[key] = heads[-1][1]
                forward, right, _ = detector_axes(camera, [a for _, a in heads])
                row["camera_head_samples"] = [
                    dict(time_s=t, axis_body=f.tolist(), right_body=r.tolist())
                    for (t, _), f, r in zip(heads, forward, right)
                ]
            if not shot:
                at(task.end_s, "failed", lambda: failed(reason))
                return
            settled, begin, end, geometry = shot
            at(settled, "settling", lambda: emit("settling"))
            at(begin, "exposing", lambda: emit("exposing"))
            at(end, "captured", lambda: captured(geometry))

        at(task.start_s, "arm", arm)

    def finish(self):
        def seconds(event, field):
            ticks = event.get(field + "_ticks")
            return int(ticks) / 10**18 if ticks is not None else event[field + "_ns"] / 1e9

        grouped = {k: [] for k in self.results}
        for event in self.sim.network.communication_policy.trace:
            task = event.get("task") or ""
            if task.startswith("observation/") and task[12:] in grouped:
                grouped[task[12:]].append(event)
            prefix, _, identity = task.partition("/")
            if prefix in ("command", "offload") and identity in grouped:
                row = self.results[identity]
                leg = "uplink" if prefix == "command" else "offload"
                if event["kind"] in ("admit", "retry"):
                    row["events"].append(dict(stage=leg if event["kind"] == "admit" else leg + "_retry",
                        time_s=seconds(event, "time"), path=event.get("path"), attempt=event.get("attempt_id")))
                if event["kind"] == "service":
                    row.setdefault(leg + "_segments", []).append(dict(start_s=seconds(event, "start"),
                        end_s=seconds(event, "end"), bytes=event["application_bytes"], attempt=event["attempt_id"]))
        for key, row in self.results.items():
            service = [
                dict(
                    start_s=seconds(e, "start"),
                    end_s=seconds(e, "end"),
                    bytes=e["application_bytes"],
                    attempt=e["attempt_id"],
                )
                for e in grouped[key]
                if e.get("kind") == "service"
            ]
            row["downlink_segments"] = service
            for e in grouped[key]:
                if e.get("kind") in ("admit", "retry"):
                    row["events"].append(
                        dict(
                            stage="downlink" if e["kind"] == "admit" else "awaiting_downlink",
                            time_s=seconds(e, "time"),
                            attempt=e.get("attempt_id"),
                            path=e.get("path"),
                        )
                    )
            row["events"].sort(key=lambda e: e["time_s"])
            if row["status"] not in ("received", "failed", "rejected"):
                row["status"] = "failed"
                row["events"].append(
                    dict(stage="failed", time_s=self.sim.config.horizon_ns / 1e9, reason="horizon_end")
                )
        return self.results
