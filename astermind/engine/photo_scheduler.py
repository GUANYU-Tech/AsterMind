"""Deterministic offline dispatch of camera commands on a shared physical network."""
from collections import Counter, defaultdict
import math

from astermind.builder.config.observation import FixedPhoto, PhotoCommand
from astermind.engine.image_storage import ImageBooking, storage_conflict
from astermind.engine.photo_pointing import PointingConflict, pointing_plan
from astermind.engine.photo_format import raw_frame
from astermind.engine.photo_processing import (
    ProcessingUnavailable, earliest_photo_slot, photo_processors, processing_phases, vlm_workload,
)
from astermind.engine.photo_target import target_angles
from astermind.engine.state.network import NetworkUnavailable


def candidate_times(first, last):
    """One-second search from the requested start, including both exact endpoints."""
    for offset in range(math.ceil(last - first)):
        yield first + offset
    yield last


def device_slot(bookings, ready, duration):
    for start, end in sorted(bookings):
        if ready + duration <= start:
            break
        if ready < end:
            ready = end
    return ready, ready + duration


class Unavailable(ValueError):
    pass


def forecast_leg(net, stage, source, destination, ready, size):
    try:
        direct = getattr(net, "direct_mission_peers", {}).get(tuple(sorted((source, destination))))
        if direct and any(row["state"] == "UP" and row["end_s"] > ready for row in net.link_frames[direct]):
            first = net.first_departure(source, ready)
            leg = net._edge_transfer(direct, source, destination, first, size, allow_wait=False)
            try:
                if leg is not None and leg["start_s"] == first:
                    net.reserve(leg)
                    legs = (leg,)
                else:
                    _, legs = net.transfer(source, destination, first, size, "min_hops",
                                           commit=True, recompute=True, allow_wait=False)
            except NetworkUnavailable:
                _, legs = net.transfer(source, destination, ready, size, "earliest_arrival",
                                       commit=True, recompute=True)
        else:
            _, legs = net.transfer(source, destination, ready, size, "min_hops", commit=True, recompute=True)
    except NetworkUnavailable as exc:
        raise Unavailable("no_" + stage + "_window") from exc
    return dict(start_s=legs[0]["start_s"], end_s=legs[-1]["arrival_s"],
                path=[source, *(leg["target_node_id"] for leg in legs)], bytes=size)


def plan_photos(sim, *, max_exposures=1000):
    config = sim.config
    physical = sim.physical
    platforms = physical.pointing.platforms
    horizon = min(physical.end_s, config.horizon_ns / 1e9)
    allocated, decisions, bodies = [], {}, defaultdict(list)
    latest_commands = {}
    fixed_devices = {}
    device_bookings = defaultdict(list)
    storage_devices = {sat: [d for d in p.devices if d.kind == "storage"] for sat, p in platforms.items()}
    images = {(sat, d.id): raw_frame(d) for sat, p in platforms.items() for d in p.devices if d.kind == "camera"}
    image_bookings = defaultdict(list)
    reserved_blocks = defaultdict(int)
    reserved = physical.fork()

    def check_storage(sat, booking):
        devices = storage_devices[sat]
        if devices:
            first = devices[0]
            # If all booked images fit on the first disk at once there are no
            # allocation or eviction conflicts, even if they are all pinned.
            blocks = (booking.size + first.block_size_bytes - 1) // first.block_size_bytes
            if reserved_blocks[sat] + blocks <= first.capacity_bytes // first.block_size_bytes:
                return None
        return storage_conflict(devices, image_bookings[sat], booking)

    def book_storage(sat, booking):
        image_bookings[sat].append(booking)
        if storage_devices[sat]:
            first = storage_devices[sat][0]
            reserved_blocks[sat] += (booking.size + first.block_size_bytes - 1) // first.block_size_bytes

    def pointings(command):
        sat = command.satellite
        previous = latest_commands.get(sat)
        if previous and previous.id in decisions and previous.capture_s < command.capture_s:
            # Only the last return-to-nadir and the incoming maneuver can
            # change when an exposure is appended in chronological order.
            pair = pointing_plan((previous, command))
            previous_plan = decisions[previous.id]["attitude"]
            pair[previous.id] = {**previous_plan, "nadir_s": pair[previous.id]["nadir_s"]}
            return pair
        return pointing_plan([*bodies[sat], command])

    def remember(command):
        bodies[command.satellite].append(command)
        latest = latest_commands.get(command.satellite)
        if latest is None or latest.capture_s < command.capture_s:
            latest_commands[command.satellite] = command

    def evaluate(command, owner, devices, uplinks):
        sat = command.satellite
        motion = pointings(command)
        # A new exposure must also leave sufficient lead time for previous bookings.
        for identity, attitude in motion.items():
            if identity in decisions and decisions[identity]["stages"]["uplink"]["end_s"] > attitude["slew_start_s"]:
                raise PointingConflict(identity, command.id)
        # All capture times and processing choices of this request share its command upload.
        if sat not in uplinks:
            network = reserved.fork()
            try:
                leg = forecast_leg(network, "uplink", command.uplink_station or command.ground_station, sat,
                                   command.submitted_s, command.command_bytes)
            except Unavailable:
                uplinks[sat] = None
                raise
            uplinks[sat] = (network, leg)
        if uplinks[sat] is None:
            raise Unavailable("no_uplink_window")
        network, leg = uplinks[sat]
        stages = {"uplink": leg}
        if stages["uplink"]["end_s"] > motion[command.id]["slew_start_s"]:
            raise Unavailable("uplink_late")
        stages["capture"] = dict(start_s=command.capture_s, end_s=command.capture_s)
        forecast = network.fork()
        ready = command.capture_s
        image = images[sat, command.camera]
        size = image["bytes"]
        if command.processing == "remote":
            stages["offload"] = forecast_leg(forecast, "offload", sat, owner, ready, size)
            ready = stages["offload"]["end_s"]
        if devices:
            def available_slot(device, duration):
                return device_slot(device_bookings[owner, device.id], ready, duration)

            device, output, start, ready = earliest_photo_slot(command, image["metadata"], devices, available_slot)
            size = output["bytes"]
            if ready >= horizon:
                raise Unavailable("processing_exceeds_horizon")
            stages["processing"] = dict(start_s=start, end_s=ready, satellite=owner, device=device.id)
            if "phase_durations_s" in output:
                stages["processing"]["phases"] = list(processing_phases(start, output["phase_durations_s"]))
        stages["downlink"] = forecast_leg(forecast, "downlink", owner, command.ground_station, ready, size)
        if stages["downlink"]["end_s"] > horizon:
            raise Unavailable("no_downlink_window")
        if command.delivery_deadline_s is not None and stages["downlink"]["end_s"] > command.delivery_deadline_s:
            raise Unavailable("delivery_deadline_missed")
        return stages, forecast, motion

    def book_processing(stages):
        if "processing" in stages:
            step = stages["processing"]
            device_bookings[step["satellite"], step["device"]].append((step["start_s"], step["end_s"]))

    # Preassigned commands run on the same devices as scheduled requests.
    for fixed in sorted((t for t in config.observations if isinstance(t, FixedPhoto)), key=lambda t: (t.capture_s, t.id)):
        sat = fixed.satellite
        platform = platforms.get(sat)
        camera = next((d for d in platform.devices if d.kind == "camera" and d.id == fixed.camera), None) if platform else None
        if camera is None or fixed.ground_station not in config.ground_owners:
            raise ValueError(f"{fixed.id}: unknown installed camera or receiving station")
        task = fixed
        owner = task.compute_satellite or sat
        devices = photo_processors(task, platforms.get(owner))
        if task.processing == "raw" or devices:
            stages = None
            try:
                stages, forecast, _ = evaluate(task, owner, devices, {})
            except (Unavailable, ProcessingUnavailable, PointingConflict):
                # Without a predictable delivery time the image may stay pinned.
                unlock = horizon
            else:
                unlock = stages["downlink"]["end_s"]
            booking = ImageBooking(task.id, task.capture_s, unlock, images[sat, camera.id]["bytes"])
            if check_storage(sat, booking) is None:
                book_storage(sat, booking)
                if stages is not None:
                    reserved = forecast
                    book_processing(stages)
                    if "processing" in stages:
                        fixed_devices[task.id] = stages["processing"]["device"]
        remember(task)

    orders, expanded = {}, {}

    def exposures():
        reserved_ids = {t.id for t in (*config.observations, *config.photo_requests)}
        for request in sorted(config.photo_requests, key=lambda r: (r.submitted_s, r.id)):
            if request.geometry is None:
                yield request, None
                continue
            from .photo_coverage import CoverageOrder
            order = orders[request.id] = CoverageOrder(request, physical.pointing)
            for frame in order.exposures(max_exposures):
                if frame.id != request.id and frame.id in reserved_ids:
                    raise ValueError(f"展开后的拍摄编号重复: {frame.id}")
                yield frame, order

    for req, order in exposures():
        if len(expanded) >= max_exposures:
            raise ValueError(f"拆分后每次仿真最多安排 {max_exposures} 张照片，请缩小范围或分批提交")
        expanded[req.id] = req
        failures, blockers = Counter(), defaultdict(set)
        cameras = [(p, d) for p in platforms.values()
                   if req.imaging_candidates is None or p.id in req.imaging_candidates
                   for d in p.devices if d.kind == "camera"]
        processors = {p.id: photo_processors(req, p) for p in platforms.values()}
        remote = sorted(p.id for p in platforms.values() if p.kind == "compute" and processors[p.id]
                        and (req.compute_candidates is None or p.id in req.compute_candidates))
        first, last = req.capture_s, min(req.latest_capture_s or req.capture_s, horizon)
        if req.delivery_deadline_s is not None:
            last = min(last, req.delivery_deadline_s)
        uplinks = {}
        best = None
        if req.ground_station not in config.ground_owners or (req.uplink_station and req.uplink_station not in config.ground_owners):
            failures["unknown_station"] += 1
        elif first > last:
            failures["outside_horizon"] += 1
        elif not cameras:
            failures["no_camera"] += 1
        elif req.processing == "remote" and not remote:
            failures["vlm_requires_supported_gpu" if vlm_workload(req) else "no_compute_satellite"] += 1
        else:
            fields = req.model_dump(include=set(PhotoCommand.model_fields))
            for at in candidate_times(first, last):
                if at == 0:  # no command can already have arrived at the simulation epoch
                    failures["uplink_late"] += 1
                    continue
                for platform, camera in cameras:
                    sat = platform.id
                    angles = req.yaw_pitch_roll_deg
                    if req.target:
                        angles = target_angles(physical.pointing, sat, camera, req.target, at)
                        if angles is None:
                            failures["target_below_horizon"] += 1
                            continue
                    disks = storage_devices[sat]
                    size = images[sat, camera.id]["bytes"]
                    if not any(size <= (d.capacity_bytes // d.block_size_bytes) * d.block_size_bytes for d in disks):
                        failures["storage_full" if disks else "no_image_storage"] += 1
                        continue
                    owners = [n for n in remote if n != sat] if req.processing == "remote" else [sat]
                    if not owners:
                        failures["no_compute_satellite"] += 1
                    for owner in owners:
                        devices = processors[owner]
                        if req.processing != "raw" and not devices:
                            failures["vlm_requires_supported_gpu" if vlm_workload(req) else "no_image_processor"] += 1
                            continue
                        command = FixedPhoto(**(fields | dict(capture_s=at, satellite=sat, camera=camera.id, yaw_pitch_roll_deg=angles,
                                            compute_satellite=owner if req.processing == "remote" else None)))
                        try:
                            stages, bookings, motion = evaluate(command, owner, devices, uplinks)
                        except (Unavailable, ProcessingUnavailable, PointingConflict) as exc:
                            reason = str(exc)
                            failures[reason] += 1
                            if isinstance(exc, PointingConflict):
                                blockers[reason].update(identity for identity in exc.tasks if identity != command.id)
                            continue
                        delivery = stages["downlink"]["end_s"]
                        booking = ImageBooking(command.id, at, delivery, size)
                        conflict = check_storage(sat, booking)
                        if conflict is not None:
                            failures["storage_full"] += 1
                            blockers["storage_full"].update(conflict)
                            continue
                        key = (delivery, sat, camera.id, owner)
                        if best is None or key < best[0]:
                            footprint = None
                            if order is not None:
                                footprint = order.candidate(command)
                                if footprint is None or not footprint.covers(order.part):
                                    failures["incomplete_camera_coverage"] += 1
                                    continue
                            best = (key, command, stages, bookings, motion, booking, footprint)
                if best:
                    break
        if best is None:
            actionable = failures.copy()
            if len(actionable)>1:
                actionable.pop("target_below_horizon", None)
            reason = actionable.most_common(1)[0][0]
            decisions[req.id] = dict(status="rejected", reason=reason,
                                     constraints=dict(failures), blocking_tasks=sorted(blockers[reason]))
            continue
        _, task, stages, reserved, motion, booking, footprint = best
        if order is not None:
            order.remaining = order.remaining.difference(footprint)
        book_storage(task.satellite, booking)
        remember(task)
        allocated.append(task)
        decisions[req.id] = dict(status="planned", command={**task.model_dump(), "image_bytes": booking.size}, stages=stages)
        for identity, attitude in motion.items():
            if identity in decisions:
                decisions[identity]["attitude"] = attitude
        book_processing(stages)
    return allocated, decisions, fixed_devices, expanded, orders
