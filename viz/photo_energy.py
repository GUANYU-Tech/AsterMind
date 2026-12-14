"""Read-only energy accounting for completed observation simulations (W, s, Wh)."""
from collections import Counter, defaultdict
from itertools import pairwise
from math import ceil
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, FiniteFloat, model_validator

from astermind.common.contracts import Contract
from astermind.engine.compute.fast_mode import earthdial, qwen_vl
from astermind.engine.compute.fast_mode.hardware import Hardware
from astermind.engine.compute.fast_mode.vision_language import PHASES
from astermind.engine.setup.sun_geometry import sun_visible

Power = Annotated[FiniteFloat, Field(ge=0, le=1e9)]
Efficiency = Annotated[FiniteFloat, Field(gt=0, le=1)]
Fraction = Annotated[FiniteFloat, Field(ge=0, le=1)]
Normal = Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z", "tracking"]


class SatelliteEnergy(Contract):
    capacity_wh: Annotated[FiniteFloat, Field(gt=0, le=1e12)] | None = None
    area_m2: Power | None = None
    normal: Normal | None = None


class EnergySettings(Contract):
    satellites: dict[str, SatelliteEnergy] = Field(default_factory=dict)
    normal: Normal = "-Z"
    solar_efficiency: Efficiency = .22
    initial_soc: Fraction = .8
    reserve_soc: Fraction = .6
    pv_efficiency: Efficiency = .92
    load_efficiency: Efficiency = .924
    charge_efficiency: Efficiency = .95
    discharge_efficiency: Efficiency = .95
    platform_w: Power = 105
    host_per_gpu_w: Power = 78.75
    laser_idle_w: Power = 15
    laser_active_w: Power = 70
    rf_idle_w: Power = 4
    rf_active_w: Power = 14

    @model_validator(mode="after")
    def bounds(self):
        if self.initial_soc < self.reserve_soc:
            raise ValueError("Initial SOC must be at least the reserve SOC")
        if self.laser_active_w < self.laser_idle_w or self.rf_active_w < self.rf_idle_w:
            raise ValueError("Active terminal power must cover idle power")
        return self


class WorkMeter(Hardware):
    """Replay pure VLM arithmetic with a pair of counters instead of elapsed time.

    The decoder's affine span sums and layer repetitions apply to both counters.
    This object never enters a simulation or changes any real Hardware instance.
    """
    def roofline(self, flops, memory, *, fp8=False):
        return np.array([flops, memory], dtype=float)


def vlm_work(items):
    demos, products = zip(*items)
    meter = WorkMeter()
    if products[0]["model_id"] == qwen_vl.MODEL_ID:
        totals = qwen_vl.estimate_qwen_vl_batch(
            tuple(d.qwen_vl for d in demos), hardware=meter,
            image_sizes=tuple(p["model_input"]["model_image_px"] for p in products))
    else:
        job = demos[0].earthdial
        totals = earthdial.estimate_earthdial(
            job.prompt_tokens, job.output_tokens, hardware=meter,
            image_tiles=products[0]["model_input"]["image_tiles"])
    return dict(zip(PHASES, totals, strict=True))


# Idle and active board scenarios. H200 VLM uses GH200 FP16 activity prices
# as BF16 proxies unless the user explicitly provides a whole-board rating.
BOARDS = {"nvidia_h200": (72., 700.), "nvidia_a800": (54., 400.), "metax_c500": (54., 350.)}


def board(device):
    idle, active = BOARDS.get(device.hardware_id, (54., 350.)) if device.kind == "gpu" else (0., 200.)
    if device.electrical_power_w is not None:
        active = device.electrical_power_w
    return min(idle, active), active


def activity(requests, observations, platforms):
    """Group actual executions once per GPU batch and service intervals by physical peer."""
    loads = defaultdict(list)
    groups = defaultdict(list)
    links = defaultdict(list)
    for task in requests:
        row = observations[task.id]
        events = row["events"]
        stages = {e["stage"]: e for e in events}
        if "processing" in stages and "processed" in stages:
            start = stages["processing"]
            batch_id = start.get("gpu_batch_id")
            key = (start["satellite"], start["device"], ("batch", batch_id) if batch_id else ("task", task.id))
            groups[key].append((task.processing_demo, row["product"], stages))

        for leg in ("uplink", "offload", "downlink"):
            paths = {e["attempt"]: e["path"] for e in events if e["stage"] == leg and e.get("path")}
            for seg in row.get(leg + "_segments", ()):
                path = paths.get(seg["attempt"], ())
                nodes = [n.partition("/terminal")[0] for n in path]
                for a, b in pairwise(nodes):
                    if a == b:
                        continue
                    for node, peer in ((a, b), (b, a)):
                        if node in platforms:
                            kind = "laser" if peer in platforms else "rf"
                            links[node, kind, peer].append((seg["start_s"], seg["end_s"]))

    for (node, device_id, _), members in groups.items():
        device = next(d for d in platforms[node].devices if d.id == device_id)
        idle, active = board(device)
        _, product, stages = members[0]
        if (device.kind == "gpu" and device.hardware_id == "nvidia_h200"
                and device.electrical_power_w is None and product.get("model_input")):
            work = vlm_work([(demo, p) for demo, p, _ in members])
            for phase, counts in work.items():
                if phase not in stages or not stages[phase]["duration_s"]:
                    continue
                event = stages[phase]
                start, seconds = event["time_s"], event["duration_s"]
                for name, count, price in zip(("matrix", "memory"), counts, (.52, 93.44), strict=True):
                    loads[node].append((start, start + seconds, name, float(count) * price * 1e-12 / seconds))
        else:
            loads[node].append((stages["processing"]["time_s"], stages["processed"]["time_s"],
                                device.kind + "_active", active - idle))

    # Concurrent flows sharing a peer use the same terminal. Count distinct peers
    # up to the number of installed terminals (the trace does not export port IDs).
    for (node, kind, _), intervals in links.items():
        last = 0.
        for start, end in sorted(intervals):
            if end > max(start, last):
                loads[node].append((max(start, last), end, kind, 1))
                last = end
    return loads


def device_loads(platform, config):
    base = Counter(platform=config.platform_w)
    ports = {"laser": [], "rf": []}
    for device in platform.devices:
        kind = device.kind
        if kind == "gpu":
            base["gpu_idle"] += board(device)[0]
            base["host"] += config.host_per_gpu_w
        elif kind in ports:
            idle = getattr(config, kind + "_idle_w")
            active = device.electrical_power_w
            if active is None:
                active = getattr(config, kind + "_active_w")
            base[kind] += min(idle, active)
            ports[kind].append(max(0., active - idle))
        elif kind != "cpu":
            base["auxiliary"] += device.electrical_power_w or 0.
    return base, ports


def generation(position, body, sun, normal, peak_w):
    if not sun_visible(position, sun):
        return 0.
    if normal == "tracking":
        return peak_w
    direction = np.subtract(sun, position)
    axis = np.asarray(body)[:, "XYZ".index(normal[1])]
    cosine = float(axis @ direction) / np.linalg.norm(direction)
    return peak_w * max(0., min(1., cosine if normal[0] == "+" else -cosine))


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
    power = Counter()
    pv = 0.
    for start, end in pairwise(sorted({0., duration, *solar, *changes})):
        pv = solar.get(start, pv)
        power.update(changes.get(start, {}))
        hours = (end - start) / 3600
        components = base.copy()
        for key, value in power.items():
            if key in ports:
                value = sum(ports[key][:max(0, round(value))])
            components[key] += max(0., value)
        balance.update({key: watts * hours for key, watts in components.items()})
        energy = sum(components.values()) * hours / config.load_efficiency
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
                component_wh=dict(balance), served_wh=served)


def energy_report(physical, requests, observations, config, duration, frames):
    model = physical.pointing
    unknown = config.satellites.keys() - model.platforms.keys()
    if unknown:
        raise ValueError(f"Unknown energy satellite IDs: {sorted(unknown)}")
    loads = activity(requests, observations, model.platforms)
    sun_times, positions = zip(*physical.sun_positions)
    sun_times = np.asarray(sun_times)
    coords = np.array(positions).T
    step = max(1, ceil(duration / 2880))
    suns = {at: [np.interp(at, sun_times, axis) for axis in coords] for at in range(0, duration, step)}
    report = {}
    for node, platform in model.platforms.items():
        override = config.satellites.get(node, SatelliteEnergy())
        cards = sum(d.kind == "gpu" for d in platform.devices)
        capacity = override.capacity_wh or 2500. * max(1, cards)
        area = override.area_m2 if override.area_m2 is not None else 6.58 * max(1, cards)
        normal = override.normal or config.normal
        peak = 1361 * area * config.solar_efficiency * config.pv_efficiency
        cached = {r["time_s"]: r for r in frames.get(node, {}).get("frames", ())}
        times = set(suns)
        times.update(s.time_s for s in platform.attitude.samples if 0 <= s.time_s < duration)
        solar = {}
        for at in sorted(times):
            if at in cached:
                pos, body = cached[at]["position"], cached[at]["body"]
            else:
                pos, body = model.pose(node, at)
            sun = suns.get(at) or [np.interp(at, sun_times, axis) for axis in coords]
            solar[at] = generation(pos, body, sun, normal, peak)
        base, ports = device_loads(platform, config)
        report[node] = dict(gpu_count=cards, capacity_wh=capacity, area_m2=area, normal=normal,
                            **integrate(capacity, config, base, ports, loads[node], solar, duration))
    return dict(settings=config.model_dump(mode="json"), solar_step_s=step, satellites=report)
