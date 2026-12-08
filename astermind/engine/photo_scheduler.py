"""Deterministic offline dispatch of camera commands on a shared physical network."""
from collections import Counter, defaultdict
import math

from astermind.builder.config.observation import FixedPhoto, PhotoCommand
from astermind.engine.photo_pointing import PointingConflict, pointing_plan
from astermind.engine.photo_processing import estimate_processing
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
    reserved = physical.fork()
    for command in config.observations:
        if isinstance(command, FixedPhoto):
            bodies[command.satellite].append(command)

    def evaluate(command, owner, device):
        sat = command.satellite
        motion = pointing_plan([*bodies[sat], command])
        # A new exposure must also leave sufficient lead time for previous bookings.
        for old in bodies[sat]:
            if old.id in decisions and decisions[old.id]["stages"]["uplink"]["end_s"] > motion[old.id]["slew_start_s"]:
                raise PointingConflict(old.id, command.id)
        forecast = reserved.fork()
        stages = {}
        stages["uplink"] = forecast_leg(forecast, "uplink", command.uplink_station or command.ground_station, sat,
                                        command.submitted_s, command.command_bytes)
        if stages["uplink"]["end_s"] > motion[command.id]["slew_start_s"]:
            raise Unavailable("uplink_late")
        stages["capture"] = dict(start_s=command.capture_s, end_s=command.capture_s)
        ready, size = command.capture_s, command.image_bytes
        if command.processing == "remote":
            stages["offload"] = forecast_leg(forecast, "offload", sat, owner, ready, size)
            ready = stages["offload"]["end_s"]
        if device:
            duration, size, _ = estimate_processing(command, size, device)
            start, ready = device_slot(device_bookings[owner, device.id], ready, duration)
            if ready >= horizon:
                raise Unavailable("processing_exceeds_horizon")
            stages["processing"] = dict(start_s=start, end_s=ready, satellite=owner, device=device.id)
        stages["downlink"] = forecast_leg(forecast, "downlink", owner, command.ground_station, ready, size)
        if stages["downlink"]["end_s"] > horizon:
            raise Unavailable("no_downlink_window")
        return stages, forecast, motion

    for req in sorted(config.photo_requests, key=lambda r: (r.submitted_s, r.id)):
        failures, blockers = Counter(), set()
        cameras = [(p, d) for p in platforms.values()
                   if req.imaging_candidates is None or p.id in req.imaging_candidates
                   for d in p.devices if d.kind == "camera"]
        processors = {p.id: next((d for d in p.devices if d.kind in ("cpu", "gpu")), None)
                for p in platforms.values()}
        remote = sorted(p.id for p in platforms.values() if p.kind == "compute" and processors[p.id]
                        and (req.compute_candidates is None or p.id in req.compute_candidates))
        first, last = req.capture_s, min(req.latest_capture_s or req.capture_s, horizon)
        best = None
        if req.ground_station not in config.ground_owners or (req.uplink_station and req.uplink_station not in config.ground_owners):
            failures["unknown_station"] += 1
        elif first > last:
            failures["outside_horizon"] += 1
        elif not cameras:
            failures["no_camera"] += 1
        elif req.processing == "remote" and not remote:
            failures["no_compute_satellite"] += 1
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
                    owners = [n for n in remote if n != sat] if req.processing == "remote" else [sat]
                    if not owners:
                        failures["no_compute_satellite"] += 1
                    for owner in owners:
                        device = processors[owner] if req.processing != "raw" else None
                        if req.processing != "raw" and not device:
                            failures["no_image_processor"] += 1
                            continue
                        command = FixedPhoto(**(fields | dict(capture_s=at, satellite=sat, camera=camera.id, yaw_pitch_roll_deg=angles,
                                            image_bytes=req.image_bytes or camera.raw_image_bytes,
                                            compute_satellite=owner if req.processing == "remote" else None)))
                        try:
                            stages, bookings, motion = evaluate(command, owner, device)
                        except (Unavailable, PointingConflict) as exc:
                            reason = str(exc)
                            failures[reason] += 1
                            if isinstance(exc, PointingConflict):
                                blockers.update(identity for identity in exc.tasks if identity != command.id)
                            continue
                        key = (stages["downlink"]["end_s"], sat, camera, owner)
                        if best is None or key < best[0]:
                            best = (key, command, stages, bookings, motion)
                if best:
                    break
        if best is None:
            actionable = failures.copy()
            if len(actionable)>1:
                actionable.pop("target_below_horizon", None)
            decisions[req.id] = dict(status="rejected", reason=actionable.most_common(1)[0][0],
                                     constraints=dict(failures), blocking_tasks=sorted(blockers))
            continue
        _, task, stages, reserved, motion = best
        bodies[task.satellite].append(task)
        allocated.append(task)
        decisions[req.id] = dict(status="planned", command=task.model_dump(), stages=stages)
        for booked in bodies[task.satellite]:
            if booked.id in decisions:
                decisions[booked.id]["attitude"] = motion[booked.id]
        if "processing" in stages:
            step = stages["processing"]
            device_bookings[step["satellite"], step["device"]].append((step["start_s"], step["end_s"]))
    return allocated, decisions
