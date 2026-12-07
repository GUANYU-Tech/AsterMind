"""A bounded, zero-Cell assembly experiment using the production orbit and link engines."""
from dataclasses import replace
from bisect import bisect_right
from functools import lru_cache
from itertools import combinations
from importlib.metadata import version
from math import gcd
import numpy as np
from tempfile import TemporaryDirectory
from typing import Annotated

from pydantic import Field, FiniteFloat, model_validator

from astermind.builder.config.platform import Platform
from astermind.builder.orbit import generate_orbit_trace, walker_delta_elements
from astermind.common.contracts import Contract
from astermind.engine import LinkProfile, NetworkNodeSpec, NetworkSpec, NetworkState

EPOCH = "2026-05-01T00:00:00.000000Z"


class Orbiter(Contract):
    platform: Platform
    phase_deg: Annotated[FiniteFloat, Field(ge=-180, le=180)]


class Experiment(Contract):
    satellites: Annotated[tuple[Orbiter, ...], Field(min_length=1, max_length=2)]
    altitude_km: Annotated[FiniteFloat, Field(ge=200, le=2000)] = 550
    inclination_deg: Annotated[FiniteFloat, Field(ge=0, le=180)] = 53
    duration_s: Annotated[int, Field(ge=10, le=600)] = 120

    @model_validator(mode="after")
    def valid_experiment(self):
        if len({s.platform.id for s in self.satellites}) != len(self.satellites):
            raise ValueError("请选择两颗不同的卫星")
        if len({s.phase_deg % 360 for s in self.satellites}) != len(self.satellites):
            raise ValueError("两星轨道相位重合，请调整相位")
        for sat in self.satellites:
            p = sat.platform
            if len(p.devices) > 24 or sum(d.kind == "laser" for d in p.devices) > 4:
                raise ValueError("单星实验最多支持 24 件设备和 4 台激光终端")
            rate = sum(x*x for x in p.attitude.omega_body_deg_s)**.5
            inertia = p.attitude.principal_inertia_kg_m2
            if rate * (max(inertia)/min(inertia))**.5 > 30:
                raise ValueError("此交互实验的角速度上界为 30 °/s")
        return self


@lru_cache(maxsize=8)
def _trace(orbits, altitude, inclination, duration):
    bundle = walker_delta_elements(name="lab", altitude_km=altitude, inclination_deg=inclination,
                                   planes=1, satellites_per_plane=1, epoch_utc=EPOCH)
    seed = bundle.satellites[0]
    satellites = tuple(replace(seed, satellite_id=name, satnum=i + 1, mean_anomaly_deg=phase % 360)
                       for i, (name, phase) in enumerate(orbits))
    bundle = replace(bundle, satellites=satellites)
    ids = tuple(sorted(s.satellite_id for s in satellites))
    result = []
    ticks = range(0, duration + 1, gcd(duration, 10))
    with TemporaryDirectory() as root:
        generate_orbit_trace(root, elements=bundle, simulation_epoch_utc=EPOCH, sample_times_s=ticks,
                             ground_ingresses=[], isl_pairs=list(combinations(ids, 2)),
                             _bundle_sink=result)
    return result[0]


def simulate(payload):
    config = Experiment.model_validate(payload)
    sats = [s.platform for s in config.satellites]
    trace = _trace(tuple((s.platform.id, s.phase_deg) for s in config.satellites),
                   config.altitude_km, config.inclination_deg, config.duration_s)
    pairs = [tuple(s.id for s in sats)] if len(sats) == 2 else []
    nodes = tuple(NetworkNodeSpec(s.id, "communication", platform=s.model_dump()) for s in sats)
    spec = NetworkSpec(nodes, {"communication_isl": LinkProfile(1e9, 2.)},
                       communication_topology="explicit", explicit_pairs=pairs)
    actual = NetworkState(trace, spec)
    baseline_nodes = tuple(replace(n, platform=None, isl_terminals=1) for n in nodes)
    baseline = NetworkState(trace, replace(spec, nodes=baseline_nodes))
    frames = []
    from astermind.engine.state.pointing import az_el, head_axis_body

    endpoints = tuple(sorted(s.id for s in sats))
    mounted_lasers = [actual.pointing.terminals(n, "laser") for n in endpoints]
    link = actual.edges[0]["link_id"] if len(endpoints) == 2 else None
    for t in range(0, config.duration_s + 1):
        poses = {}
        for s in sats:
            pos, basis = actual.pointing.pose(s.id, t)
            poses[s.id] = {"position_itrs_km": pos.tolist(), "body_to_itrs": basis.tolist(),
                           "velocity_itrs_km_s": actual.pointing.orbits[s.id](t, 1).tolist()}
        if link is not None:
            row = actual.link_frames[link][bisect_right(actual.link_times[link], t) - 1]
            pair = row.get("terminal_pair")
            if pair or all(len(ds) == 1 for ds in mounted_lasers):
                devices = (tuple(next(d for d in ds if d.id == key) for ds, key in zip(mounted_lasers, pair))
                           if pair else tuple(ds[0] for ds in mounted_lasers))
                rays = actual.pointing.line(endpoints, devices, t)
                for i, (node, dev) in enumerate(zip(endpoints, devices)):
                    if dev.gimbal and rays is not None:
                        demand = np.array(az_el(dev, rays[i]))
                        angles = actual.pointing.head_command(node, dev, endpoints[1-i], devices[1-i].id,
                                                             None, demand, t)
                        poses[node]["laser_head"] = dict(device_id=dev.id, az_el_deg=angles.tolist(),
                                                         axis_body=head_axis_body(dev, angles).tolist())
        frames.append(poses)
    return {"epoch": EPOCH, "frame": "ITRS", "step_s": 1, "frames": frames,
            "orbit_events": baseline.events, "mounted_events": actual.events,
            "endpoints": sorted(s.id for s in sats),
            "platforms": [s.model_dump() for s in sats],
            "versions": {name: version(name) for name in ("bsk", "sgp4")}}
