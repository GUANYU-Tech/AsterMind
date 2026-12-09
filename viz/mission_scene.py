"""Editable Walker shells and installed equipment for the observation workbench."""
from dataclasses import asdict
from itertools import product
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, StrictBool, model_validator

from astermind.builder.config.platform import CPU, InstalledDevice, read_platform
from astermind.builder.orbit import walker_delta_elements
from astermind.builder.orbit.sgp4.geometry import Sgp4GroundIngress
from astermind.common.contracts import Contract, Identifier
from viz.observation_lab import DEFAULT_SATELLITE, EPOCH, STATION, compute_platform, orbit

PREFIX = {"remote_sensing": "EO", "compute": "CPU", "communication": "COM"}
DEMO_EFFECTIVE_GOPS = 1_000


class Shell(Contract):
    kind: Literal["remote_sensing", "compute", "communication"]
    planes: Annotated[int, Field(gt=0)]
    satellites_per_plane: Annotated[int, Field(gt=0)]
    altitude_km: Annotated[FiniteFloat, Field(gt=0)]
    inclination_deg: Annotated[FiniteFloat, Field(ge=0, le=180)]
    walker_phase: Annotated[int, Field(ge=0)] = 0
    raan0_deg: FiniteFloat = 0
    u0_deg: FiniteFloat = 0
    devices: tuple[InstalledDevice, ...]
    overrides: dict[Identifier, tuple[InstalledDevice, ...]] = Field(default_factory=dict)


class MissionScene(Contract):
    duration_s: Annotated[int, Field(gt=0)]
    step_s: Annotated[int, Field(gt=0)]
    dynamic_islsim_pointing_loss: StrictBool = True
    pointing_sampling: Literal["continuous", "sample_hold"] = "continuous"
    shells: Annotated[tuple[Shell, ...], Field(min_length=1, max_length=3)]
    stations: Annotated[tuple[Sgp4GroundIngress, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_scene(self):
        if self.duration_s % self.step_s:
            raise ValueError("仿真时长必须是拓扑时间片的整数倍")
        if sum(s.planes*s.satellites_per_plane for s in self.shells) > 339999:
            raise ValueError("卫星数超出轨道模型支持的卫星编号范围")
        if len({s.kind for s in self.shells}) != len(self.shells):
            raise ValueError("同一星座类型重复")
        if not any(s.kind == "communication" for s in self.shells):
            raise ValueError("星地接入需要启用通信星座")
        if len({s.ingress_id for s in self.stations}) != len(self.stations):
            raise ValueError("地面站编号重复")
        return self

    def manifest(self):
        sites = [asdict(s) for s in self.stations]
        nodes = [dict(node_id=s.ingress_id, role="ground", sgl_terminals=4) for s in self.stations]
        elements = None
        satellites, imagers, relays = [], [], []
        grid = None
        for shell in self.shells:
            prefix = PREFIX[shell.kind]
            bundle = walker_delta_elements(name=prefix, epoch_utc=EPOCH, start_satnum=len(satellites)+1,
                **shell.model_dump(exclude={"kind", "devices", "overrides"})).to_dict()
            if elements is None:
                elements = bundle
            ids = set()
            if shell.kind == "communication":
                grid = (shell.planes, shell.satellites_per_plane)
            for index, row in enumerate(bundle["satellites"]):
                plane, slot = divmod(index, shell.satellites_per_plane)
                identity = f"{prefix}-{plane+1:02}-{slot+1:02}"
                ids.add(identity)
                satellites.append(dict(row, satellite_id=identity))
                platform = read_platform(dict(id=identity, kind=shell.kind, body_radius_m=.5,
                    devices=shell.overrides.get(identity, shell.devices)))
                node = dict(node_id=identity, role="compute" if shell.kind=="compute" else "communication",
                            platform=platform.model_dump(mode="json"))
                if shell.kind == "communication":
                    node.update(plane=plane, slot=slot)
                    relays.append(identity)
                elif shell.kind == "remote_sensing":
                    imagers.append(identity)
                nodes.append(node)
            unknown = shell.overrides.keys() - ids
            if unknown:
                raise ValueError(f"单星设备配置对应的卫星不存在: {', '.join(sorted(unknown))}")
        if len({n["node_id"] for n in nodes}) != len(nodes):
            raise ValueError("地面站编号与卫星编号冲突")
        elements["satellites"] = satellites
        laser = dict(bandwidth_bps=20e6, setup_time_s=2, max_distance_km=4000)
        return dict(schema_version="orbitserve.network_experiment.v1", elements=elements,
            time=dict(epoch_utc=EPOCH, duration_s=self.duration_s, step_s=self.step_s), ground_ingresses=sites,
            network=dict(nodes=nodes, ground_roles=[],
                dynamic_islsim_pointing_loss=self.dynamic_islsim_pointing_loss,
                pointing_sampling=self.pointing_sampling,
                communication_topology="grid", communication_grid_shape=grid,
                explicit_pairs=[*product(imagers, relays), *product((site["ingress_id"] for site in sites), relays)],
                link_profiles=dict(communication_isl=laser,
                    cross_layer=laser, sgl=dict(bandwidth_bps=2e6, setup_time_s=.1, max_distance_km=2500))))


def editor_defaults():
    from viz.global_photo import stations
    base = orbit()[0].satellites[0]
    imager = read_platform(DEFAULT_SATELLITE)
    camera, rf, gpu, storage = (d.model_dump(mode="json", exclude_none=True) for d in imager.devices)
    storage.update(capacity_bytes=10**9, block_size_bytes=10**6)
    forward = dict(id="ISL-F", kind="laser", mount=dict(position_m=[.6,0,0],axis=[1,0,0]))
    compute = [d.model_dump(mode="json", exclude_none=True) for d in read_platform(compute_platform("template")).devices]
    gpu["effective_gops"] = compute[0]["effective_gops"] = DEMO_EFFECTIVE_GOPS
    devices = dict(remote_sensing=[camera, rf, gpu, storage, forward, compute[1]], compute=compute,
                   communication=[rf, forward, compute[1]])
    return dict(duration_s=180, step_s=2, dynamic_islsim_pointing_loss=True, pointing_sampling="continuous",
        stations=[dict(STATION, min_elevation_deg=30)],
        station_catalog=stations(), device_catalog={d["kind"]: d for d in [camera, rf, gpu, storage, forward,
            CPU(id="CPU").model_dump(mode="json", exclude_none=True),dict(id="SWITCH",kind="switch"),
            dict(id="SAR",kind="sar",mount=camera["mount"])]},
        shells=[dict(kind=kind, planes=1, satellites_per_plane=1, altitude_km=550, inclination_deg=53,
            walker_phase=0, raan0_deg=base.raan_deg, u0_deg=base.mean_anomaly_deg+offset,
            devices=devices[kind], overrides={}) for kind,offset in zip(PREFIX,(0,2,-2))])
