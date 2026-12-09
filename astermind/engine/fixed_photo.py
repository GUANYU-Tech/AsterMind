"""Execute one time-tagged camera command on the shared orbit and transport clock."""

from bisect import bisect_left, bisect_right

from scipy.spatial.transform import Rotation

from astermind.builder.config.platform import Storage

from .photo_pointing import accept_pointing, pointing_plan, rotation
from .photo_processing import deliver_photo
from .photo_format import raw_frame


def schedule_fixed_photo(runtime, task, sat, camera, source, ground):
    sim = runtime.sim
    clock = sim.loop
    model = sim.physical.pointing
    transport = sim.network.communication_policy
    target = rotation(task)
    single = pointing_plan([task])[task.id]
    horizon = sim.config.horizon_ns / 1e9
    if task.capture_s > horizon:
        raise ValueError("capture time exceeds simulation horizon")
    uplink_id = "command/" + task.id
    row = runtime.results[task.id] = dict(status="pending", events=[], product=None,
        plan=single)
    command = dict(authorized=False, reason="uplink_late")
    camera_key = (sat.id, task.camera)
    uplink_ground = (runtime.terminal(task.uplink_station, None) if task.uplink_station else ground)

    def record(stage, **details):
        row["events"].append(dict(stage=stage, time_s=float(clock.now_s), **details))

    def schedule(t, stage, callback, priority=2):
        clock.schedule(t, priority, task.id + "/" + stage, callback, owner_id=task.id)

    def received_command():
        record("uplink_received", bytes=task.command_bytes, **(dict(station=task.uplink_station) if task.uplink_station else {}))
        try:
            accept_pointing(runtime, task, sat)
        except ValueError as exc:
            if str(exc) not in {"attitude_conflict", "uplink_late"}:
                raise
            command["reason"] = str(exc)
            return
        command["authorized"] = True

    def latest_start():
        _, accepted = runtime.body_commands.get(sat.id, (None, {}))
        try:
            if accepted:
                last = next(reversed(accepted.values()))
                if last.capture_s < task.capture_s:
                    return pointing_plan((last, task))[task.id]["slew_start_s"]
            return pointing_plan([*accepted.values(), task])[task.id]["slew_start_s"]
        except ValueError:
            return task.capture_s - task.settle_s

    def submit():
        record("submitted", satellite=sat.id, camera=task.camera, **(dict(station=task.uplink_station) if task.uplink_station else {}))
        if latest_start() < task.submitted_s and not any(
            other.id != task.id and other.satellite == sat.id for other in runtime.commands
        ):
            command["reason"] = "insufficient_lead_time"
        elif uplink_ground is None or source is None:
            command["reason"] = "no_uplink_terminal"
        else:
            record("awaiting_uplink")
            def upload_failed(error):
                command["reason"] = "uplink_late"
                record("uplink_failed", reason=error.reason)
            def send():
                transport.submit_transfer(uplink_id, uplink_ground, source, task.command_bytes, received_command, upload_failed)
                schedule(max(clock.now_s, latest_start()), "uplink_cutoff", cutoff, priority=4)
            def cutoff():
                if uplink_id not in transport.tasks:
                    return
                due = latest_start()
                if due > clock.now_s:
                    schedule(due, "uplink_cutoff", cutoff, priority=4)
                else:
                    transport.cancel(uplink_id, "uplink_late")
            runtime.release(task, "uplink", send)

    def capture():
        reason = None
        if not command["authorized"]:
            reason = command["reason"]
        elif runtime.camera_free.get(camera_key, -1) > task.capture_s:
            reason = "camera_busy"
        else:
            # Include intermediate commanded knots when checking the stable dwell.
            arrived = task.capture_s - task.settle_s
            knots = model.command_times[sat.id]
            first = bisect_right(knots, arrived)
            last = bisect_left(knots, task.capture_s)
            for t in (arrived, *knots[first:last], task.capture_s):
                _, body = model.pose(sat.id, t)
                actual = Rotation.from_matrix(model.orbit_basis(sat.id, t).T @ body)
                if (target.inv() * actual).magnitude() > 1e-7:
                    reason = "attitude_unsettled"
                    break
        geometry = {}
        if not reason and task.target:
            from .photo_target import observed_target
            visible, geometry = observed_target(model, sat.id, camera, task.target, task.capture_s)
            if not visible:
                reason = "target_outside_camera"
        if reason:
            row["status"] = "failed"
            record("failed", reason=reason)
            return
        product = dict(id=task.id + "/image", mode="fixed_photo", satellite=sat.id, **raw_frame(camera))
        row["acquisition"] = dict(satellite=sat.id, camera=task.camera, captured_s=task.capture_s,
                                  half_fov_deg=camera.half_fov_deg, body_to_orbit_xyzw=actual.as_quat().tolist(),
                                  **geometry)
        record("captured", product_id=product["id"], bytes=product["bytes"])
        store = runtime.store_image(sat, product)
        if store is None:
            row["status"] = "failed"
            reason = "storage_full" if any(isinstance(d, Storage) for d in sat.devices) else "no_image_storage"
            record("failed", reason=reason)
            return
        record("image_ready", satellite=sat.id, product_id=product["id"], bytes=product["bytes"],
               storage=store.state())
        if row["plan"]["nadir_s"] is not None:
            record("returning")
        deliver_photo(runtime, task, row, product, source, ground, record, store)

    schedule(task.submitted_s, "submitted", submit)
    schedule(task.capture_s, "capture", capture, priority=5)
