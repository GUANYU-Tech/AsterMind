"""Deterministic offline dispatch of camera commands on a shared physical network."""
from collections import Counter, defaultdict
import math

from astermind.builder.config.observation import FixedPhoto, PhotoCommand
from astermind.engine.image_storage import ImageBooking, storage_conflict
from astermind.engine.photo_pointing import PointingConflict, pointing_plan
from astermind.engine.photo_format import raw_frame
from astermind.engine.photo_processing import (
    ProcessingUnavailable, vlm_workload, photo_processor, processing_output, processing_phases,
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
        _, legs = net.transfer(source, destination, ready, size, "min_hops",
                               commit=True, recompute=True)
    except NetworkUnavailable as exc:
        raise Unavailable("no_" + stage + "_window") from exc
    return dict(start_s=legs[0]["start_s"], end_s=legs[-1]["arrival_s"],
                path=[source, *(leg["target_node_id"] for leg in legs)], bytes=size)


def plan_photos(sim):
    config = sim.config
    physical = sim.physical
    platforms = physical.pointing.platforms
    horizon = min(physical.end_s, config.horizon_ns / 1e9)
    allocated, decisions, bodies = [], {}, defaultdict(list)
    device_bookings = defaultdict(list)
    storage_devices = {sat: [d for d in p.devices if d.kind == "storage"] for sat, p in platforms.items()}
    images = {(sat, d.id): raw_frame(d) for sat, p in platforms.items() for d in p.devices if d.kind == "camera"}
    image_bookings = defaultdict(list)
    reserved = physical.fork()

    def evaluate(command, owner, device, uplinks):
        sat = command.satellite
        motion = pointing_plan([*bodies[sat], command])
        # A new exposure must also leave sufficient lead time for previous bookings.
        for old in bodies[sat]:
            if old.id in decisions and decisions[old.id]["stages"]["uplink"]["end_s"] > motion[old.id]["slew_start_s"]:
                raise PointingConflict(old.id, command.id)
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
        if device:
            duration, output = processing_output(command, image["metadata"], device)
            size = output["bytes"]
            start, ready = device_slot(device_bookings[owner, device.id], ready, duration)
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
        device = photo_processor(task, platforms.get(owner))
        if task.processing == "raw" or device:
            stages = None
            try:
                stages, forecast, _ = evaluate(task, owner, device, {})
            except (Unavailable, ProcessingUnavailable, PointingConflict):
                # Without a predictable delivery time the image may stay pinned.
                unlock = horizon
            else:
                unlock = stages["downlink"]["end_s"]
            booking = ImageBooking(task.id, task.capture_s, unlock, images[sat, camera.id]["bytes"])
            if storage_conflict(storage_devices[sat], image_bookings[sat], booking) is None:
                image_bookings[sat].append(booking)
                if stages is not None:
                    reserved = forecast
                    book_processing(stages)
        bodies[sat].append(task)

    for req in sorted(config.photo_requests, key=lambda r: (r.submitted_s, r.id)):
        failures, blockers = Counter(), defaultdict(set)
        cameras = [(p, d) for p in platforms.values()
                   if req.imaging_candidates is None or p.id in req.imaging_candidates
                   for d in p.devices if d.kind == "camera"]
        processors = {p.id: photo_processor(req, p) for p in platforms.values()}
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
            failures["vlm_requires_h200" if vlm_workload(req) else "no_compute_satellite"] += 1
        else:
            fields = req.model_dump(include=set(PhotoCommand.model_fields))
            for at in candidate_times(first, last):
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
                        device = processors[owner]
                        if req.processing != "raw" and not device:
                            failures["vlm_requires_h200" if vlm_workload(req) else "no_image_processor"] += 1
                            continue
                        command = FixedPhoto(**(fields | dict(capture_s=at, satellite=sat, camera=camera.id, yaw_pitch_roll_deg=angles,
                                            compute_satellite=owner if req.processing == "remote" else None)))
                        try:
                            stages, bookings, motion = evaluate(command, owner, device, uplinks)
                        except (Unavailable, ProcessingUnavailable, PointingConflict) as exc:
                            reason = str(exc)
                            failures[reason] += 1
                            if isinstance(exc, PointingConflict):
                                blockers[reason].update(identity for identity in exc.tasks if identity != command.id)
                            continue
                        delivery = stages["downlink"]["end_s"]
                        booking = ImageBooking(command.id, at, delivery, size)
                        conflict = storage_conflict(disks, image_bookings[sat], booking)
                        if conflict is not None:
                            failures["storage_full"] += 1
                            blockers["storage_full"].update(conflict)
                            continue
                        key = (delivery, sat, camera.id, owner)
                        if best is None or key < best[0]:
                            best = (key, command, stages, bookings, motion, booking)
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
        _, task, stages, reserved, motion, booking = best
        image_bookings[task.satellite].append(booking)
        bodies[task.satellite].append(task)
        allocated.append(task)
        decisions[req.id] = dict(status="planned", command={**task.model_dump(), "image_bytes": booking.size}, stages=stages)
        for booked in bodies[task.satellite]:
            if booked.id in decisions:
                decisions[booked.id]["attitude"] = motion[booked.id]
        book_processing(stages)
    return allocated, decisions
