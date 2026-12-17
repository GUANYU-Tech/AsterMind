"""Satellite power and battery accounting. Load intervals use watts and simulation seconds."""
from collections import Counter, defaultdict
from itertools import pairwise
from math import ceil, fsum

import numpy as np

from astermind.engine.setup.sun_geometry import sun_visible


def generation(position, body, sun, normal, peak_w):
    if not sun_visible(position, sun):
        return 0.
    if normal == "tracking":
        return peak_w
    direction = np.subtract(sun, position)
    axis = np.asarray(body)[:, "XYZ".index(normal[1])]
    cosine = float(axis @ direction) / np.linalg.norm(direction)
    return peak_w * max(0., min(1., cosine if normal[0] == "+" else -cosine))


def _power_summary(steps, total_wh, duration):
    """Steps hold until the next timestamp. Power is measured before distribution losses."""
    return dict(power_samples=steps, total_energy_wh=total_wh, average_power_w=total_wh*3600/duration,
                peak_power_w=max(w for _, w in steps))


def fleet_totals(satellites, duration):
    """Combine power changes at the same instant before finding the constellation peak."""
    changes = defaultdict(list)
    for sat in satellites.values():
        previous = 0.
        for at, watts in sat["power_samples"]:
            changes[at].append(watts - previous)
            previous = watts
    power = 0.
    steps = []
    for at in sorted(changes):
        power = max(0., power + fsum(changes[at]))
        if not steps or power != steps[-1][1]:
            steps.append([at, power])
    total = fsum(s["total_energy_wh"] for s in satellites.values())
    return dict(**_power_summary(steps or [[0., 0.]], total, duration),
                served_wh=fsum(s["served_wh"] for s in satellites.values()),
                unmet_wh=fsum(s["unmet_wh"] for s in satellites.values()))


def integrate(capacity, config, base, ports, loads, solar, duration):
    """Split held PV samples at every load boundary, including sub-second bursts."""
    changes = defaultdict(Counter)
    for start, end, key, value in loads:
        if start < end and start < duration and end > 0:
            changes[max(0., start)][key] += value
            changes[min(end, duration)][key] -= value
    battery = capacity * config.initial_soc
    minimum = battery
    reserve = capacity * config.reserve_soc
    balance = Counter()
    generated = demand = served = unmet = spilled = 0.
    samples = [[0., battery, 0., 0., 0.]]
    steps = []
    power = Counter()
    pv = 0.
    for start, end in pairwise(sorted({0., duration, *solar, *changes})):
        pv = solar.get(start, pv)
        if not steps or start in changes:
            power.update(changes.get(start, {}))
            components = base.copy()
            for key, value in power.items():
                if key in ports:
                    value = sum(ports[key][:max(0, round(value))])
                components[key] += max(0., value)
            watts = sum(components.values())
            if not steps or watts != steps[-1][1]:
                steps.append([start, watts])
        hours = (end - start) / 3600
        for key, value in components.items():
            balance[key] += value * hours
        energy = watts * hours / config.load_efficiency
        net = pv * hours - energy
        shortfall = 0.
        if net >= 0:
            accepted = min(net, (capacity - battery) / config.charge_efficiency)
            battery = min(capacity, battery + accepted * config.charge_efficiency)
            spilled += net - accepted
            fraction = accepted / net if net else 1.
        else:
            supplied = min(-net, (battery - reserve) * config.discharge_efficiency)
            battery = max(reserve, battery - supplied / config.discharge_efficiency)
            shortfall = -net - supplied
            unmet += shortfall
            fraction = supplied / -net
        # Keep the kink so the replay cursor interpolates correctly after
        # reaching full charge or the reserve in the middle of a time step.
        crossing = start + (end - start) * fraction
        if 0 < fraction < 1 and start < crossing < end:
            samples.append([crossing, battery, demand + energy * fraction, generated + pv * hours * fraction,
                            served + energy * fraction])
        demand += energy
        served += energy - shortfall
        generated += pv * hours
        minimum = min(minimum, battery)
        samples.append([end, battery, demand, generated, served])
    return dict(samples=samples, minimum_wh=minimum, unmet_wh=unmet, curtailed_wh=spilled,
                component_wh=dict(balance), served_wh=served,
                **_power_summary(steps, fsum(balance.values()), duration))


def constellation_energy(physical, platforms, loads, duration, frames):
    """Apply a common energy model to each platform using time-tagged device loads."""
    model = physical.pointing
    sun_times, positions = zip(*physical.sun_positions)
    sun_times = np.asarray(sun_times)
    coords = np.array(positions).T
    step = max(1, ceil(duration / 2880))
    suns = {at: [np.interp(at, sun_times, axis) for axis in coords] for at in range(0, duration, step)}
    report = {}
    for node, platform in platforms.items():
        cfg = platform.energy
        base, ports, budget = platform.power_loads()
        cards = sum(d.kind == "gpu" for d in platform.devices)
        capacity = cfg.capacity_wh if cfg.capacity_wh is not None else 2500. * max(1, cards)
        flux = 1361 * cfg.solar_efficiency * cfg.pv_efficiency
        area = cfg.area_m2 if cfg.area_m2 is not None else ceil(100 * budget / (flux * cfg.load_efficiency)) / 100
        normal = cfg.normal
        peak = area * flux
        cached = {r["time_s"]: r for r in frames.get(node, {}).get("frames", ())}
        times = set(suns)
        times.update(s.time_s for s in platform.attitude.samples if 0 <= s.time_s < duration)
        solar = {}
        missing = sorted(times - cached.keys())
        if missing and hasattr(model, "replay_states"):
            positions, bodies, _ = model.replay_states(node, missing)
            cached.update((at, dict(position=p, body=b)) for at, p, b in zip(missing, positions, bodies, strict=True))
        for at in sorted(times):
            if at in cached:
                pos, body = cached[at]["position"], cached[at]["body"]
            else:
                pos, body = model.pose(node, at)
            sun = suns.get(at) or [np.interp(at, sun_times, axis) for axis in coords]
            solar[at] = generation(pos, body, sun, normal, peak)
        report[node] = dict(kind=platform.kind, gpu_count=cards, capacity_wh=capacity, area_m2=area, normal=normal,
                            budget_w=budget, **integrate(capacity, cfg, base, ports, loads.get(node, ()), solar, duration))
    return dict(solar_step_s=step, satellites=report, fleet=fleet_totals(report, duration))
