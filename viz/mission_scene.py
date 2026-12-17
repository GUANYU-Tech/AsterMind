"""Editable Walker shells and installed equipment for the observation workbench."""
from dataclasses import dataclass
from itertools import groupby
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, StrictBool, model_validator
from scipy.spatial import cKDTree

from astermind.builder.config.platform import ACCESS_LASER, BACKBONE_LASERS, CPU, InstalledDevice, read_platform
from astermind.builder.orbit import propagate_sgp4_teme, walker_delta_elements
from astermind.builder.orbit.sgp4.geometry import Sgp4GroundIngress
from astermind.common.contracts import Contract, Identifier
from viz.observation_lab import DEFAULT_SATELLITE, EPOCH, STATION, compute_platform, orbit
from viz.photo_links import PhotoLinkRates

PREFIX = {"remote_sensing": "EO", "compute": "CPU", "communication": "COM"}
DEMO_EFFECTIVE_GOPS = 1_000


def mission_network(nodes, elements, sites, grid, duration_s, step_s, *, dynamic_pointing=True,
                    pointing_sampling="continuous", direct_with_backbone=False, orbit_work=None, link_rates=None):
    kinds = {n["node_id"]: n["platform"] for n in nodes if n["role"] != "ground"}
    def equipped(kind, device):
        return [identity for identity, p in kinds.items() if p["kind"] == kind and
                any(d["kind"] == device and not d.get("grid_port") for d in p["devices"])]
    imagers = equipped("remote_sensing", "laser")
    computes = equipped("compute", "laser")
    relays = equipped("communication", "laser")
    direct = grid is None or direct_with_backbone
    ground_peers = equipped("communication", "rf")
    if direct:
        ground_peers += equipped("remote_sensing", "rf") + equipped("compute", "rf")
    profiles = (link_rates or PhotoLinkRates()).profiles("communication_isl", "cross_layer")
    access_range = profiles["cross_layer"]["max_distance_km"]
    access_pairs, direct_pairs = set(), set()
    groups = [(imagers + computes, relays, access_pairs)]
    if direct:
        groups.append((imagers, computes, direct_pairs))
    groups = [(left, right, pairs) for left, right, pairs in groups if left and right]
    if groups:
        times = range(0, duration_s + 1, step_s)
        if orbit_work is not None:
            positions = orbit_work.positions(elements, EPOCH, times)
            order = {name: i for i, name in enumerate(orbit_work.ids)}
            for left, right, pairs in groups:
                left_idx, right_idx = [order[n] for n in left], [order[n] for n in right]
                for frame in positions:
                    nearby = cKDTree(frame[right_idx]).query_ball_point(frame[left_idx], access_range + 1e-6)
                    pairs.update((node, right[i]) for node, hits in zip(left, nearby) for i in hits)
        else:
            chunk = max(1, 50_000 // len(elements["satellites"]))
            for start in range(0, len(times), chunk):
                trace = propagate_sgp4_teme(elements, simulation_epoch_utc=EPOCH, sample_times_s=times[start:start+chunk])
                for _, rows in groupby(trace.samples, key=lambda sample: sample.time_s):
                    pos = {sample.satellite_id: sample.position_teme_km for sample in rows}
                    for left, right, pairs in groups:
                        tree = cKDTree([pos[n] for n in right])
                        nearby = tree.query_ball_point([pos[n] for n in left], access_range + 1e-6)
                        pairs.update((node, right[i]) for node, hits in zip(left, nearby) for i in hits)
    return dict(nodes=nodes, ground_roles=[], dynamic_islsim_pointing_loss=dynamic_pointing,
                pointing_sampling=pointing_sampling,
                communication_topology="grid" if grid else "explicit", communication_grid_shape=grid,
                relay_access_pairs=sorted(access_pairs), direct_imaging_compute_pairs=sorted(direct_pairs),
                ground_peer_ids=ground_peers,
                link_profiles=profiles)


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


@dataclass(frozen=True)
class MissionStation(Sgp4GroundIngress):
    terminal_count: Annotated[int, Field(strict=True, ge=0)] = 4


class MissionScene(Contract):
    duration_s: Annotated[int, Field(gt=0)]
    step_s: Annotated[int, Field(gt=0)]
    dynamic_islsim_pointing_loss: StrictBool = True
    direct_with_backbone: StrictBool = True
    link_rates: PhotoLinkRates = Field(default_factory=PhotoLinkRates)
    pointing_sampling: Literal["continuous", "sample_hold"] = "continuous"
    shells: Annotated[tuple[Shell, ...], Field(min_length=1, max_length=3)]
    stations: Annotated[tuple[MissionStation, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_scene(self):
        if self.duration_s % self.step_s:
            raise ValueError("仿真时长必须是拓扑时间片的整数倍")
        if sum(s.planes*s.satellites_per_plane for s in self.shells) > 339999:
            raise ValueError("卫星数超出轨道模型支持的卫星编号范围")
        if len({s.kind for s in self.shells}) != len(self.shells):
            raise ValueError("同一星座类型重复")
        if len({s.ingress_id for s in self.stations}) != len(self.stations):
            raise ValueError("地面站编号重复")
        return self

    def manifest(self, *, orbit_work=None):
        sites = [s.to_dict() for s in self.stations]
        nodes = [dict(node_id=s.ingress_id, role="ground", sgl_terminals=s.terminal_count) for s in self.stations]
        elements = None
        satellites = []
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
                nodes.append(node)
            unknown = shell.overrides.keys() - ids
            if unknown:
                raise ValueError(f"单星设备配置对应的卫星不存在: {', '.join(sorted(unknown))}")
        if len({n["node_id"] for n in nodes}) != len(nodes):
            raise ValueError("地面站编号与卫星编号冲突")
        elements["satellites"] = satellites
        return dict(schema_version="orbitserve.network_experiment.v1", elements=elements,
            time=dict(epoch_utc=EPOCH, duration_s=self.duration_s, step_s=self.step_s), ground_ingresses=sites,
            network=mission_network(nodes, elements, sites, grid, self.duration_s, self.step_s,
                                    dynamic_pointing=self.dynamic_islsim_pointing_loss, pointing_sampling=self.pointing_sampling,
                                    direct_with_backbone=self.direct_with_backbone, orbit_work=orbit_work, link_rates=self.link_rates))


def china_station_catalog(world, shanghai):
    # City-centre examples, reusing shared station IDs and antenna settings.
    shared = {s["ingress_id"]: s for s in world}
    common = [shanghai, *(shared["GS-" + city] for city in
              ("Beijing", "Harbin", "Guangzhou", "Chengdu", "Kunming", "Urumqi", "Lhasa"))]
    additional = (
        ("Shenyang", 41.8, 123.4), ("Hohhot", 40.8, 111.7), ("Kashgar", 39.5, 76.0),
        ("Lanzhou", 36.1, 103.8), ("Xining", 36.6, 101.8), ("Xian", 34.3, 108.9),
        ("Zhengzhou", 34.7, 113.6), ("Wuhan", 30.6, 114.3), ("Hangzhou", 30.3, 120.2),
        ("Fuzhou", 26.1, 119.3), ("Nanning", 22.8, 108.3), ("Haikou", 20.0, 110.3),
    )
    return common + [dict(ingress_id="GS-" + city, lat_deg=lat, lon_deg=lon, altitude_km=0.,
                          min_elevation_deg=10., terminal_count=4) for city, lat, lon in additional]


def editor_defaults():
    from viz.global_photo import stations
    base = orbit()[0].satellites[0]
    imager = read_platform(DEFAULT_SATELLITE)
    camera, rf, gpu, storage = (d.model_dump(mode="json", exclude_none=True) for d in imager.devices)
    storage.update(capacity_bytes=10**9, block_size_bytes=10**6)
    access = ACCESS_LASER.model_dump(mode="json", exclude_none=True)
    compute = [d.model_dump(mode="json", exclude_none=True) for d in read_platform(compute_platform("template")).devices]
    gpu["effective_gops"] = compute[0]["effective_gops"] = DEMO_EFFECTIVE_GOPS
    devices = dict(remote_sensing=[camera, rf, gpu, storage, access], compute=[compute[0], access, compute[2]],
                   communication=[rf, *(d.model_dump(mode="json", exclude_none=True) for d in BACKBONE_LASERS)])
    shanghai = dict(STATION, min_elevation_deg=30, terminal_count=4)
    # Importing the global list into an editable scene must reuse its default Shanghai endpoint.
    catalog = [shanghai.copy() if s["ingress_id"] == "GS-Shanghai" else dict(s, terminal_count=4) for s in stations()]
    return dict(duration_s=180, step_s=2, direct_with_backbone=True, dynamic_islsim_pointing_loss=True, pointing_sampling="continuous",
        link_rates=PhotoLinkRates().model_dump(), stations=[shanghai],
        station_catalog=catalog, china_station_catalog=china_station_catalog(catalog, shanghai),
        device_catalog={d["kind"]: d for d in [camera, rf, gpu, storage, access,
            CPU(id="CPU").model_dump(mode="json", exclude_none=True),dict(id="SWITCH",kind="switch"),
            dict(id="SAR",kind="sar",mount=camera["mount"])]},
        shells=[dict(kind=kind, planes=1, satellites_per_plane=1, altitude_km=550, inclination_deg=53,
            walker_phase=0, raan0_deg=base.raan_deg, u0_deg=base.mean_anomaly_deg+offset,
            devices=devices[kind], overrides={}) for kind,offset in zip(PREFIX,(0,2,-2))])
