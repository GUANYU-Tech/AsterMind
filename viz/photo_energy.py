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


class TerminalPower(Contract):
    idle_w: Power
    active_w: Power

    @model_validator(mode="after")
    def bounds(self):
        if self.active_w < self.idle_w:
            raise ValueError("Active terminal power must cover idle power")
        return self


class SatelliteEnergy(Contract):
    capacity_wh: Annotated[FiniteFloat, Field(ge=0, le=1e12)] | None = None
    area_m2: Power | None = None
    terminals: dict[str, TerminalPower] = Field(default_factory=dict)
    presets: dict[str, str] = Field(default_factory=dict)
    normal: Normal = "-Z"
    solar_efficiency: Efficiency = .22
    initial_soc: Fraction = .8
    reserve_soc: Fraction = .6
    pv_efficiency: Efficiency = .92
    load_efficiency: Efficiency = .924
    charge_efficiency: Efficiency = .95
    discharge_efficiency: Efficiency = .95
    platform_w: Power = 105
    host_per_gpu_w: Power | None = None  # Legacy explicit override for saved API requests.
    laser_idle_w: Power = 15
    laser_active_w: Power = 70
    rf_idle_w: Power = 4
    rf_active_w: Power = 14

    @model_validator(mode="after")
    def bounds(self):
        if self.laser_active_w < self.laser_idle_w or self.rf_active_w < self.rf_idle_w:
            raise ValueError("Active terminal power must cover idle power")
        return self


class EnergySettings(SatelliteEnergy):
    satellites: dict[str, SatelliteEnergy] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_soc(self):
        for cfg in [self, *(self.resolve(node) for node in self.satellites)]:
            if cfg.initial_soc < cfg.reserve_soc:
                raise ValueError("Initial SOC must be at least the reserve SOC")
        return self

    def resolve(self, node):
        override = self.satellites.get(node)
        if override is None:
            return self
        # The editor sends the complete device inventory for a customized satellite.
        return self.model_copy(update={k: getattr(override, k) for k in override.model_fields_set})


# Sizing assumptions in watts. Presets are editor metadata, never simulator inputs.
RATINGS = {"gpu": 350, "cpu": 200, "epyc-9654": 360, "xeon-8480": 350, "a64fx": 200,
           "h200-sxm": 700, "rtx-5090": 575, "mtt-s80": 255, "metax-c500": 350,
           "a100": 400, "nvidia_a800": 400, "nvidia_h200": 700, "metax_c500": 350}


# Eight-card reference node. An installed CPU is already metered by its own events.
HOST_AUX_PER_GPU_W = (30 + 100 + 300) / 8  # memory, NIC/SSD, NVSwitch
HOST_CPU_PER_GPU_W = 200 / 8


def energy_defaults():
    return dict(ratings=RATINGS, config=SatelliteEnergy().model_dump(mode="json"),
                host_aux_per_gpu_w=HOST_AUX_PER_GPU_W, host_cpu_per_gpu_w=HOST_CPU_PER_GPU_W)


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


def board(device, config):
    hardware = getattr(device, "hardware_id", None)
    preset = config.presets.get(device.id, hardware)
    rating = RATINGS.get(preset, RATINGS[device.kind])
    idle = (72. if hardware == "nvidia_h200" else 54.) if device.kind == "gpu" else 0.
    return idle, rating


def activity(requests, observations, platforms, settings=None):
    """Group actual executions once per GPU batch and service intervals by physical peer."""
    settings = settings or EnergySettings()
    compute = {node for node, p in platforms.items() if p.kind == "compute"}
    loads = defaultdict(list)
    groups = defaultdict(list)
    links = defaultdict(list)
    for task in requests:
        row = observations[task.id]
        events = row["events"]
        stages = {e["stage"]: e for e in events}
        if "processed" in stages and stages.get("processing", {}).get("satellite") in compute:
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
                        if node in compute:
                            kind = "laser" if peer in platforms else "rf"
                            links[node, kind, peer].append((seg["start_s"], seg["end_s"]))

    for (node, device_id, _), members in groups.items():
        device = next(d for d in platforms[node].devices if d.id == device_id)
        idle, active = board(device, settings.resolve(node))
        _, product, stages = members[0]
        if (device.kind == "gpu" and device.hardware_id == "nvidia_h200"
                and product.get("model_input")):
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
    peak = config.platform_w
    host_per_gpu = config.host_per_gpu_w
    if host_per_gpu is None:
        host_per_gpu = HOST_AUX_PER_GPU_W
        if not any(d.kind == "cpu" for d in platform.devices):
            host_per_gpu += HOST_CPU_PER_GPU_W
    for device in platform.devices:
        kind = device.kind
        if kind in ("gpu", "cpu"):
            idle, rating = board(device, config)
            peak += rating
            if kind == "gpu":
                base["gpu_idle"] += idle
                base["host"] += host_per_gpu
                peak += host_per_gpu
        elif kind in ports:
            terminal = config.terminals.get(device.id)
            if terminal:
                idle, active = terminal.idle_w, terminal.active_w
            else:
                idle = getattr(config, kind + "_idle_w")
                active = device.electrical_power_w
                if active is None:
                    active = getattr(config, kind + "_active_w")
            base[kind] += min(idle, active)
            ports[kind].append(max(0., active - idle))
            peak += active
        elif kind in ("camera", "sar"):
            base[kind] += device.electrical_power_w or 0.
            peak += device.electrical_power_w or 0.
    return base, ports, peak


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
    loads = activity(requests, observations, model.platforms, config)
    sun_times, positions = zip(*physical.sun_positions)
    sun_times = np.asarray(sun_times)
    coords = np.array(positions).T
    step = max(1, ceil(duration / 2880))
    suns = {at: [np.interp(at, sun_times, axis) for axis in coords] for at in range(0, duration, step)}
    report = {}
    for node, platform in model.platforms.items():
        if platform.kind != "compute":
            continue
        cfg = config.resolve(node)
        base, ports, budget = device_loads(platform, cfg)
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
        for at in sorted(times):
            if at in cached:
                pos, body = cached[at]["position"], cached[at]["body"]
            else:
                pos, body = model.pose(node, at)
            sun = suns.get(at) or [np.interp(at, sun_times, axis) for axis in coords]
            solar[at] = generation(pos, body, sun, normal, peak)
        report[node] = dict(gpu_count=cards, capacity_wh=capacity, area_m2=area, normal=normal,
                            budget_w=budget, **integrate(capacity, cfg, base, ports, loads[node], solar, duration))
    return dict(settings=config.model_dump(mode="json"), solar_step_s=step, satellites=report)
