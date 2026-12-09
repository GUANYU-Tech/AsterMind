"""Build a body-to-orbit pointing sequence from commands actually received onboard."""
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from astermind.builder.config.platform import Attitude, AttitudeSample


def rotation(task):
    return Rotation.from_euler("ZYX", task.yaw_pitch_roll_deg, degrees=True)


class PointingConflict(ValueError):
    def __init__(self, first, second):
        super().__init__("attitude_conflict")
        self.tasks = (first, second)


def pointing_plan(tasks):
    plans = {}
    previous = None
    previous_rotation = None
    for task in sorted(tasks, key=lambda t: (t.capture_s, t.id)):
        target = rotation(task)
        travel = math.degrees(target.magnitude()) / task.slew_rate_deg_s
        settled = task.capture_s - task.settle_s
        start = settled - travel
        if previous is not None and (previous.capture_s == task.capture_s or plans[previous.id]["nadir_s"] > start):
            start = previous.capture_s
            direct = math.degrees((previous_rotation.inv() * target).magnitude()) / task.slew_rate_deg_s
            if start == task.capture_s or start + direct > settled + 1e-9:
                raise PointingConflict(previous.id, task.id)
            settled = min(settled, start + direct)
            plans[previous.id]["nadir_s"] = None
        plans[task.id] = dict(slew_start_s=start, settle_start_s=settled, capture_s=task.capture_s,
                              nadir_s=task.capture_s + travel)
        previous = task
        previous_rotation = target
    return plans


def accept_pointing(runtime, task, sat):
    sim = runtime.sim
    model = sim.physical.pointing
    now = float(sim.loop.now_s)
    base, accepted = runtime.body_commands.get(sat.id, (sat.attitude, {}))
    old = model.platforms[sat.id].attitude
    if accepted and base.mode == "nadir" and old.mode == "sequence":
        previous = next(reversed(accepted.values()))
        if (previous.capture_s < task.capture_s
                and old.samples[-1].time_s == runtime.results[previous.id]["plan"]["nadir_s"]):
            append_pointing(runtime, task, sat, now, base, accepted, old, previous)
            return
    tasks = sorted([*accepted.values(), task], key=lambda t: (t.capture_s, t.id))
    plans = pointing_plan(tasks)
    if plans[task.id]["slew_start_s"] < now:
        raise ValueError("uplink_late")
    if base.mode == "free" or any(base.yaw_pitch_roll_deg):
        raise ValueError("attitude_conflict")
    identity = [0., 0., 0., 1.]
    base_keys = {s.time_s:s.quaternion_xyzw for s in base.samples}
    base_rotation = Slerp(list(base_keys), Rotation.from_quat(list(base_keys.values()))) if base_keys else None
    keys = dict(base_keys)
    keys.setdefault(0., identity)
    previous = None
    previous_quat = identity
    for item in tasks:
        plan = plans[item.id]
        start, settled, end = plan["slew_start_s"], plan["settle_start_s"], plan["nadir_s"]
        last = end if end is not None else item.capture_s
        overlap = [t for t in base_keys if start <= t <= last]
        if base_rotation is not None and any(base_rotation(min(t, base_rotation.times[-1])).magnitude() > 1e-7
                                             for t in [start, *overlap, last]):
            raise ValueError("attitude_conflict")
        for t in overlap:
            keys.pop(t, None)
        target = rotation(item).as_quat()
        keys[start] = previous_quat if previous and plans[previous.id]["nadir_s"] is None else identity
        keys[settled] = keys[item.capture_s] = target
        if end is not None:
            keys[end] = identity
        previous = item
        previous_quat = target
    sequence = Attitude(mode="sequence", samples=[dict(time_s=t, quaternion_xyzw=q) for t,q in sorted(keys.items())])
    # A new command may replace future motion but never a maneuver already executed.
    candidate = Slerp([s.time_s for s in sequence.samples], Rotation.from_quat([s.quaternion_xyzw for s in sequence.samples]))
    history = {now, *(s.time_s for s in old.samples if s.time_s < now), *(t for t in keys if t < now)}
    if old.mode == "sequence":
        # Both sequences are orbit-relative. Compare the same historical knots
        # directly, without projecting each one to Earth-fixed coordinates and back.
        times = np.asarray(sorted(history))
        executed = model.relative[sat.id]
        actual = executed(np.minimum(times, executed.times[-1]))
        expected = candidate(np.minimum(times, candidate.times[-1]))
        if np.any((actual.inv() * expected).magnitude() > 1e-7):
            raise ValueError("attitude_conflict")
    else:
        for t in history:
            _, body = model.pose(sat.id, t)
            actual = Rotation.from_matrix(model.orbit_basis(sat.id, t).T @ body)
            if (actual.inv() * candidate(min(t, candidate.times[-1]))).magnitude() > 1e-7:
                raise ValueError("attitude_conflict")

    install_plan(runtime, task, sat, now, base, accepted, sequence, plans,
                 {item.id: item for item in tasks})


def append_pointing(runtime, task, sat, now, base, accepted, old, previous):
    plans = pointing_plan((previous, task))
    next_plan = plans[task.id]
    start = next_plan["slew_start_s"]
    if start < now:
        raise ValueError("uplink_late")
    return_at = plans[previous.id]["nadir_s"]
    plans[previous.id] = {**runtime.results[previous.id]["plan"], "nadir_s": return_at}

    # Appending can only remove the former return to nadir or start after
    # that return. In either case it retains the executed attitude history.
    prefix = old.samples
    previous_quat = (0., 0., 0., 1.)
    if return_at is None:
        if prefix[-1].time_s > previous.capture_s:
            prefix = prefix[:-1]
        previous_quat = prefix[-1].quaternion_xyzw
    target = rotation(task).as_quat()
    keys = {start: previous_quat, next_plan["settle_start_s"]: target,
            task.capture_s: target, next_plan["nadir_s"]: (0., 0., 0., 1.)}
    if prefix[-1].time_s == start:
        prefix = prefix[:-1]
    extra = tuple(AttitudeSample(time_s=t, quaternion_xyzw=q) for t, q in sorted(keys.items()))
    sequence = old.model_copy(update={"samples": prefix + extra})
    install_plan(runtime, task, sat, now, base, accepted, sequence, plans, {**accepted, task.id: task})


def install_plan(runtime, task, sat, now, base, accepted, sequence, plans, command_map):
    sim = runtime.sim
    runtime.install_pointing(sat.id, sequence, now)
    runtime.body_commands[sat.id] = base, command_map
    physical = sim.physical
    runtime.pointing_changed(task.id, plans)

    def mark(row, field, stage, t):
        if row["plan"][field] == t:
            row["events"].append(dict(stage=stage, time_s=float(sim.loop.now_s)))

    for identity, plan in plans.items():
        item = command_map[identity]
        row = runtime.results[identity]
        old_plan = row.get("plan", {}) if identity in accepted else {}
        row["plan"] = plan
        for field, stage, priority in [("slew_start_s","slewing",6), ("settle_start_s","settling",6), ("nadir_s","nadir",7)]:
            t = row["plan"][field]
            if t is not None and now <= t <= physical.end_s and old_plan.get(field) != t:
                # Settle before an exposure with zero dwell. A direct slew follows its preceding exposure.
                priority = 3 if t == item.capture_s and stage != "nadir" else priority
                sim.loop.schedule(t, priority, item.id + "/" + stage,
                    lambda r=row,f=field,s=stage,at=t: mark(r, f, s, at), owner_id=item.id)
