"""Run local or worldwide photo batches and archive their events and orbit replay."""
from collections import Counter
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from threading import Lock
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, model_validator
from scipy.spatial.transform import Rotation

from astermind.builder.config.observation import PhotoRequest
from astermind.builder.physical.network import run_network_experiment
from astermind.builder.scene import build_scene
from astermind.common.contracts import Contract
from astermind.engine.simulation import Simulation
from astermind.engine.state.network import ground_position_km
from viz.observation_lab import DEFAULT_SATELLITE, DURATION, EPOCH, STATION, compute_platform, orbit
from viz.photo_records import archived_now, database
from viz.paths import RUNTIME
from viz.mission_scene import MissionScene


class Outage(Contract):
    target_type: Literal["node", "link"]
    target_id: Annotated[str, Field(min_length=1)]
    start_s: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    end_s: Annotated[float, Field(gt=0, allow_inf_nan=False)]


class Batch(Contract):
    scenario: Literal["local", "global-photo-v1", "custom"] = "local"
    definition: MissionScene | None = None
    requests: Annotated[tuple[PhotoRequest, ...], Field(min_length=1, max_length=1000)]
    faults: tuple[Outage, ...] = ()

    @model_validator(mode="after")
    def check_definition(self):
        if (self.scenario == "custom") != (self.definition is not None):
            raise ValueError("自定义场景需要提供与本次运行对应的星座、设备和地面站配置")
        return self


_demo_lock = Lock()


def global_demo():
    from viz.global_photo import GLOBAL, demo_requests
    with _demo_lock:
        return latest_hundred(global_only=True, baseline=True, relay_only=True) or save(
            dict(scenario=GLOBAL, requests=demo_requests()))


def scenario():
    elements = orbit()[0].to_dict()
    seed = elements["satellites"][0]
    elements["satellites"] = []
    station = dict(STATION, min_elevation_deg=30)
    nodes = [dict(node_id=station["ingress_id"], role="ground", sgl_terminals=4)]
    for i, (identity, phase) in enumerate([("SW-EO-01", 0), ("SW-EO-02", -.6),
                                           ("SW-CPU-01", 2), ("SW-CPU-02", 2.6)]):
        elements["satellites"].append(dict(seed, satellite_id=identity, satnum=seed["satnum"] + i,
                                           mean_anomaly_deg=(seed["mean_anomaly_deg"] + phase) % 360))
        if i < 2:
            platform = dict(deepcopy(DEFAULT_SATELLITE), id=identity)
            platform["devices"].append(dict(id="ISL-F", kind="laser",
                                            mount=dict(position_m=[.6, 0, 0], axis=[1, 0, 0])))
        else:
            platform = compute_platform(identity)
        laser = next(d for d in platform["devices"] if d["kind"] == "laser")
        platform["devices"].append(dict(laser, id=laser["id"] + "-2"))
        nodes.append(dict(node_id=identity, role="communication" if i < 2 else "compute", platform=platform))
    return dict(schema_version="orbitserve.network_experiment.v1", elements=elements,
                time=dict(epoch_utc=EPOCH, duration_s=DURATION, step_s=2), ground_ingresses=[station],
                network=dict(nodes=nodes, ground_roles=["communication", "compute"], communication_topology="explicit",
                             link_profiles=dict(sgl=dict(bandwidth_bps=2e6, setup_time_s=.1, max_distance_km=2500),
                                                cross_layer=dict(bandwidth_bps=20e6, setup_time_s=2, max_distance_km=4000))))


def fault_links(scenario_id, node, definition=None):
    from viz import global_photo
    if scenario_id == "custom":
        manifest = MissionScene.model_validate(definition).manifest()
    elif scenario_id in ("local", global_photo.GLOBAL):
        manifest = global_photo.scenario() if scenario_id == global_photo.GLOBAL else scenario()
    else:
        raise ValueError("未知遥感场景")
    return [dict(id=e["link_id"], peer=e["endpoint_b"] if e["endpoint_a"] == node else e["endpoint_a"])
            for e in manifest_edges(manifest) if node in (e["endpoint_a"], e["endpoint_b"])]


def manifest_edges(manifest):
    from astermind.builder.config.network import NetworkSpec
    from astermind.engine.policies.connection import candidate_links
    return candidate_links(NetworkSpec.from_value(manifest["network"]))


def run_batch(payload, *, preset_pointing_loss=True):
    from viz import global_photo
    batch = Batch.model_validate(payload)
    if len({req.id for req in batch.requests}) != len(batch.requests):
        raise ValueError("批次内的请求编号必须唯一")
    global_scene = batch.scenario == global_photo.GLOBAL
    manifest = batch.definition.manifest() if batch.definition else global_photo.scenario() if global_scene else scenario()
    if batch.definition is None:
        manifest["network"]["dynamic_islsim_pointing_loss"] = preset_pointing_loss
    duration = manifest["time"]["duration_s"]
    faults = [fault.model_dump() for fault in batch.faults]
    if any(not f["start_s"] < f["end_s"] <= duration for f in faults):
        raise ValueError(f"故障需要满足 0 ≤ 中断时刻 < 恢复时刻 ≤ {duration} 秒")
    if faults:
        nodes = {n["node_id"] for n in manifest["network"]["nodes"]}
        links = {e["link_id"] for e in manifest_edges(manifest)} if any(f["target_type"]=="link" for f in faults) else set()
        for fault in faults:
            if fault["target_id"] not in (nodes if fault["target_type"]=="node" else links):
                raise ValueError(f"故障对象不在当前场景中: {fault['target_id']}")
    if any(req.submitted_s > duration for req in batch.requests):
        raise ValueError("提交时刻超过场景终点")
    start = perf_counter()
    scratch = RUNTIME / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as folder:
        dataset = Path(folder) / "physical"
        run_network_experiment(manifest, dataset, _workers=1, export_mode="core")
        config = build_scene(dataset, photo_requests=batch.requests, runtime_network={"faults": faults} if faults else {})
        with Simulation(config) as sim:
            before = perf_counter()
            result = sim.run()
            simulation_s = perf_counter() - before - result["photo_planning_wall_s"]
            fault_events = [e for e in sim.host.log if e["kind"] in {"fault_injected", "fault_restored"}] if faults else []
            model = sim.physical.pointing
            scene = {}
            for identity, platform in model.platforms.items():
                frames = []
                times = set(range(0, duration + 1, 2 if global_scene else 1))
                times.update(s.time_s for s in platform.attitude.samples if s.time_s <= duration)
                for at in sorted(times):
                    pos, body = model.pose(identity, at)
                    relative = Rotation.from_matrix(model.orbit_basis(identity, at).T @ body)
                    frames.append(dict(time_s=at, position=pos.tolist(), body=body.tolist(),
                                       body_to_orbit_xyzw=relative.as_quat().tolist()))
                scene[identity] = dict(platform=platform.model_dump(mode="json"), frames=frames)
    missions = [dict(request=req.model_dump(), plan=result["photo_plans"][req.id],
                     observation=result["observations"][req.id]) for req in batch.requests]
    summary = dict(id="batch-" + uuid4().hex, epoch=EPOCH, duration_s=duration, missions=missions, scenario=batch.scenario,
                   faults=faults, fault_events=fault_events, dynamic_islsim_pointing_loss=manifest["network"]["dynamic_islsim_pointing_loss"],
                   stations=manifest["ground_ingresses"],
                   **(dict(ground_access="relay_only") if batch.definition or global_scene else {}),
                   **(dict(definition=batch.definition.model_dump(mode="json")) if batch.definition else {}),
                   counts=dict(Counter(m["observation"]["status"] for m in missions)), audit=result["photo_audit"],
                   planning_wall_s=result["photo_planning_wall_s"], simulation_wall_s=simulation_s,
                   total_wall_s=perf_counter() - start)
    return summary, scene


def save(payload, *, source_batch=None, preset_pointing_loss=True):
    summary, scene = run_batch(payload, preset_pointing_loss=preset_pointing_loss)
    summary["created_at"] = archived_now()
    if source_batch:
        summary["source_batch"] = source_batch
    with closing(database()) as db, db:
        db.execute("INSERT INTO photo_batches VALUES (?,?,?)", (
            summary["id"], json.dumps(summary, allow_nan=False), json.dumps(scene, allow_nan=False)))
    return summary


def inject(payload):
    source = lookup(payload["batch"])
    if not source:
        raise ValueError("未找到源批次")
    faults = (*source.get("faults", ()), Outage.model_validate(payload["fault"]).model_dump())
    pointing_loss = source.get("dynamic_islsim_pointing_loss", False)
    definition = source.get("definition")
    if definition is not None:
        definition = {"dynamic_islsim_pointing_loss": pointing_loss, **definition}
    return save(dict(scenario=source["scenario"], definition=definition,
                     requests=[m["request"] for m in source["missions"]], faults=faults),
                source_batch=source["id"], preset_pointing_loss=pointing_loss)


def lookup_task(batch_id, task_id):
    summary = lookup(batch_id)
    return next((m for m in (summary or {}).get("missions", ()) if m["request"]["id"] == task_id), None)


def latest_hundred(*, global_only=False, baseline=False, relay_only=False):
    with closing(database()) as db:
        row = db.execute("SELECT summary FROM photo_batches WHERE json_array_length(summary, '$.missions')=100 "
                         "AND (?=0 OR json_extract(summary, '$.scenario')='global-photo-v1') "
                         "AND (?=0 OR coalesce(json_array_length(summary, '$.faults'),0)=0) "
                         "AND (?=0 OR json_extract(summary, '$.ground_access')='relay_only') ORDER BY rowid DESC LIMIT 1",
                         (int(global_only), int(baseline), int(relay_only))).fetchone()
    return json.loads(row[0]) if row else None


def replay_scene(batch_id):
    with closing(database()) as db:
        row = db.execute("SELECT scene,json_extract(summary, '$.stations') FROM photo_batches WHERE id=?", (batch_id,)).fetchone()
    if not row:
        return None
    sites=json.loads(row[1]) if row[1] else [STATION]
    return dict(actors=json.loads(row[0]), station=sites[0]["ingress_id"], station_itrs_km=ground_position_km(sites[0]),
                stations=[dict(s,position=ground_position_km(s)) for s in sites])


def lookup(batch_id, task_id=None):
    with closing(database()) as db:
        row = db.execute("SELECT summary, CASE WHEN ? IS NULL THEN NULL ELSE scene END FROM photo_batches WHERE id=?",
                         (task_id, batch_id)).fetchone()
    if not row:
        return None
    summary = json.loads(row[0])
    if task_id is None:
        return summary
    item = next((m for m in summary["missions"] if m["request"]["id"] == task_id), None)
    if not item or item["plan"]["status"] != "planned":
        return None
    actors = json.loads(row[1])
    task = item["plan"]["command"]
    actor = actors[task["satellite"]]
    frames = actor["frames"]
    compute = actors.get(task["compute_satellite"])
    if compute:
        # Compute platforms stay nadir-pointing. Interpolate their sampled poses at EO maneuver knots.
        import numpy as np
        from scipy.spatial.transform import Slerp
        source = compute["frames"]
        times = [f["time_s"] for f in source]
        positions = np.array([f["position"] for f in source])
        attitude = Slerp(times, Rotation.from_matrix([f["body"] for f in source]))
        for f in frames:
            t = f["time_s"]
            f["compute"] = dict(position=[np.interp(t, times, axis) for axis in positions.T],
                                body=attitude(t).as_matrix().tolist())
    sites={s["ingress_id"]:s for s in summary.get("stations",[dict(STATION,min_elevation_deg=30)])}
    station=sites[task["ground_station"]]
    origin=sites[task.get("uplink_station") or task["ground_station"]]
    return dict(batch_id=batch_id, epoch=summary["epoch"], duration_s=summary["duration_s"], task=task,
                observation=item["observation"], platform=actor["platform"], frames=frames, cells=0,
                station=station, station_itrs_km=ground_position_km(station),uplink_station=origin,
                uplink_itrs_km=ground_position_km(origin), contacts=[],
                target_itrs_km=ground_position_km(task["target"]) if task.get("target") else None,
                **(dict(compute_platform=compute["platform"]) if compute else {}))
