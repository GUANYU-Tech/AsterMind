"""Read-only energy accounting for completed observation simulations (W, s, Wh)."""
from collections import defaultdict
from itertools import pairwise
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from astermind.builder.config.energy import (
    HOST_AUX_PER_GPU_W, HOST_CPU_PER_GPU_W, HOST_STORAGE_PER_GPU_W,
    HOST_SWITCH_PER_GPU_W, RATINGS, SatelliteEnergy,
)
from astermind.engine.energy import constellation_energy
from astermind.engine.compute.fast_mode import earthdial, qwen_vl
from astermind.engine.compute.fast_mode.hardware import Hardware
from astermind.engine.compute.fast_mode.vision_language import PHASES


class EnergySettings(SatelliteEnergy):
    by_kind: dict[Literal["remote_sensing", "communication", "compute", "custom"], SatelliteEnergy] = Field(default_factory=dict)
    satellites: dict[str, SatelliteEnergy] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_soc(self):
        self.check_charge()
        for cfg in self.by_kind.values():
            self._resolve(SatelliteEnergy(), cfg)
        return self

    def _resolve(self, base, *overrides):
        # A device map replaces the previous level's inventory, including an empty one.
        fields = {}
        for cfg in (self, *overrides):
            if cfg is not None:
                fields.update({k: getattr(cfg, k) for k in cfg.model_fields_set if k in SatelliteEnergy.model_fields})
        if not fields:
            return base
        merged = SatelliteEnergy.model_validate({**dict(base), **fields})
        merged.check_charge()
        return merged

    def configure(self, platform):
        supply = self._resolve(platform.energy, self.by_kind.get(platform.kind), self.satellites.get(platform.id))
        return platform.model_copy(update={"energy": supply})


def energy_defaults():
    return dict(ratings=RATINGS, config=SatelliteEnergy().model_dump(mode="json"),
                host_storage_per_gpu_w=HOST_STORAGE_PER_GPU_W, host_switch_per_gpu_w=HOST_SWITCH_PER_GPU_W,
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


def activity(requests, observations, platforms):
    """Group actual executions once per GPU batch and service intervals by physical peer."""
    loads = defaultdict(list)
    groups = defaultdict(list)
    intervals = defaultdict(list)
    devices = {(node, d.id): d for node, p in platforms.items() for d in p.devices}
    for task in requests:
        row = observations[task.id]
        events = row["events"]
        stages = {e["stage"]: e for e in events}
        if "captured" in stages and "acquisition" in row:
            taken = row["acquisition"]
            node = taken["satellite"]
            sensor = devices[node, taken["camera"]]
            if sensor.capture_extra_w:
                start = stages["captured"]["time_s"]
                intervals[node, sensor.kind + "_active", sensor.id, sensor.capture_extra_w].append(
                    (start, start + sensor.capture_duration_s))
        if "processed" in stages and stages.get("processing", {}).get("satellite") in platforms:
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
                            intervals[node, kind, peer, 1].append((seg["start_s"], seg["end_s"]))

    for (node, device_id, _), members in groups.items():
        device = devices[node, device_id]
        idle, active = device.power_levels(platforms[node].energy)
        _, product, stages = members[0]
        if (device.kind == "gpu" and device.hardware_id == "nvidia_h200" and device.electrical_power_w is None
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
            intervals[node, device.kind + "_active", device_id, active - idle].append(
                (stages["processing"]["time_s"], stages["processed"]["time_s"]))

    # One physical device or peer draws its active increment only once during overlap.
    for (node, kind, _, watts), spans in intervals.items():
        last = 0.
        for start, end in sorted(spans):
            if end > max(start, last):
                loads[node].append((max(start, last), end, kind, watts))
                last = end
    return loads


def energy_report(physical, requests, observations, config, duration, frames):
    model = physical.pointing
    unknown = config.satellites.keys() - model.platforms.keys()
    if unknown:
        raise ValueError(f"Unknown energy satellite IDs: {sorted(unknown)}")
    platforms = {node: config.configure(p) for node, p in model.platforms.items()}
    loads = activity(requests, observations, platforms)
    # Persist the effective configuration with the replay, leaving cached platforms immutable.
    for node, entry in frames.items():
        if "platform" in entry and node in platforms:
            entry["platform"]["energy"] = platforms[node].energy.model_dump(mode="json")
    report = constellation_energy(physical, platforms, loads, duration, frames)
    nested = {"by_kind", "satellites"}
    settings = config.model_dump(mode="json", exclude=nested)
    settings.update(config.model_dump(mode="json", include=nested, exclude_unset=True))
    return dict(settings=settings, **report)
