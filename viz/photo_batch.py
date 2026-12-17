"""Run local or worldwide photo batches and archive their events and orbit replay."""
from collections import Counter
from contextlib import closing
from copy import deepcopy
from datetime import datetime
import json
import hashlib
import zlib
from pathlib import Path
from math import ceil
from tempfile import TemporaryDirectory
from time import perf_counter
from threading import Lock
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, FiniteFloat, ValidationInfo, model_validator
from scipy.spatial.transform import Rotation

from astermind.builder.config.observation import PhotoRequest
from astermind.builder.physical.network import prepare_mission_network
from astermind.builder.scene import build_scene
from astermind.common.contracts import Contract
from astermind.engine.simulation import Simulation
from astermind.engine.state.network import ground_position_km
from viz.observation_lab import DEFAULT_SATELLITE, DURATION, EPOCH, STATION, compute_platform, orbit
from viz.photo_records import archived_now, database, prune_history
from viz.paths import RUNTIME
from viz.mission_scene import MissionScene
from viz.photo_energy import EnergySettings, energy_report
from viz.photo_links import PhotoLinkRates


class Outage(Contract):
    target_type: Literal["node", "link"]
    target_id: Annotated[str, Field(min_length=1)]
    start_s: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    end_s: Annotated[float, Field(gt=0, allow_inf_nan=False)]


class RegionalPhotoRequest(PhotoRequest):
    """Expand one target and product choice into independent single exposures."""

    capture_count: Annotated[int, Field(strict=True, ge=1, le=1000)] = 1
    capture_interval_s: Annotated[FiniteFloat, Field(gt=0)] = 5
    name: Annotated[str, Field(min_length=1)] | None = None
    product: Literal["Flexible Tasking"] | None = None

    def exposures(self):
        fields = self.model_dump(exclude={"capture_count", "capture_interval_s", "name", "product"})
        if self.capture_count == 1:
            yield PhotoRequest.model_validate(fields), None
            return
        if self.geometry is not None:
            raise ValueError("geometry 由相机视场决定分景数量，不能同时设置连拍次数")
        for index in range(self.capture_count):
            offset = index * self.capture_interval_s
            earliest = self.capture_s + offset
            latest = self.latest_capture_s
            if latest is not None:
                latest += offset
                if self.delivery_deadline_s is not None:
                    latest = min(latest, self.delivery_deadline_s)
            yield (
                PhotoRequest.model_validate(dict(fields, id=f"{self.id}/shot-{index + 1:04d}",
                                                 capture_s=earliest, latest_capture_s=latest)),
                dict(id=self.id, index=index + 1, count=self.capture_count),
            )


class Batch(Contract):
    energy: EnergySettings | None = Field(default_factory=EnergySettings)
    scenario: Literal["local", "global-photo-v1", "custom"] = "local"
    definition: MissionScene | None = None
    requests: Annotated[tuple[RegionalPhotoRequest, ...], Field(min_length=1, max_length=10000)]
    faults: tuple[Outage, ...] = ()
    replay_step_s: Annotated[int, Field(strict=True, gt=0)] | None = None

    @model_validator(mode="before")
    @classmethod
    def tasking_orders(cls, payload):
        if not isinstance(payload, dict):
            return payload
        if "geometry" in payload and "requests" not in payload:
            item = dict(payload)
            payload = {"requests": [item]}
            if "energy" in item:
                payload["energy"] = item.pop("energy")
        rows = payload.get("requests")
        if not isinstance(rows, (list, tuple)):
            return payload
        epoch = datetime.fromisoformat(EPOCH)
        default = payload.get("scenario", "local") == "local"
        requests = []
        for index, row in enumerate(rows, 1):
            if not isinstance(row, dict) or row.get("geometry") is None:
                requests.append(row)
                continue
            item = dict(row)
            if "name" in item:
                item.setdefault("id", f"order-{index:04d}")
            if default:
                item.setdefault("ground_station", STATION["ingress_id"])
            use_window = "start_time" in item or "capture_s" not in item
            for key, field in (("start_time", "capture_s"), ("end_time", "latest_capture_s")):
                if key not in item:
                    continue
                if field in item:
                    raise ValueError(f"{key} 与 {field} 不能同时指定")
                value = item.pop(key)
                moment = datetime.fromisoformat(value) if isinstance(value, str) else None
                if moment is None or moment.tzinfo is None:
                    raise ValueError(f"{key} 需要包含时区的 ISO 8601 时间")
                item[field] = (moment - epoch).total_seconds()
            if use_window:
                from viz.global_photo import SPAN
                definition = payload.get("definition") or {}
                duration = definition.get("duration_s") if isinstance(definition, dict) else definition.duration_s
                item.setdefault("latest_capture_s", duration or (DURATION if default else SPAN))
                item.setdefault("capture_s", item.get("submitted_s", 0))
            requests.append(item)
        return {**payload, "requests": requests}

    @model_validator(mode="after")
    def check_definition(self, info: ValidationInfo):
        if (self.scenario == "custom") != (self.definition is not None):
            raise ValueError("自定义场景需要提供与本次运行对应的星座、设备和地面站配置")
        limit = (info.context or {}).get("max_exposures", 1000)
        if sum(req.capture_count for req in self.requests) > limit:
            raise ValueError(f"每次仿真最多安排 {limit} 张照片")
        if len({req.id for req in self.requests}) != len(self.requests):
            raise ValueError("批次内的请求编号必须唯一")
        return self


_demo_lock = Lock()
# Only a run generated by the current example can be reused by its launch button.
GLOBAL_DEMO_REVISION = 8

# One immutable offline scene per server. Each run forks its attitude, faults
# and communication state. Publish only after successful preparation.
_physical_lock = Lock()
_physical_cache = None


def _mission_physics(manifest, folder, orbit_work):
    global _physical_cache
    from astermind.builder.physical.network_inputs import snapshot_network_input
    start = perf_counter()
    frozen = snapshot_network_input(manifest, bind_islsim=True)
    key = hashlib.sha256(json.dumps(frozen, sort_keys=True, allow_nan=False).encode()).digest()
    snapshot_s = perf_counter() - start
    with _physical_lock:
        wait_s = perf_counter() - start - snapshot_s
        inputs = dict(input_snapshot_and_key_s=snapshot_s, physical_lock_wait_s=wait_s)
        if _physical_cache is not None and key == _physical_cache[0]:
            return _physical_cache[1], dict(inputs, cache_hit=True)
        network, timing = prepare_mission_network(frozen, folder, orbit_work=orbit_work, _frozen=True)
        _physical_cache = key, network
        return network, dict(timing, **inputs, cache_hit=False)


def global_demo():
    from viz.global_photo import GLOBAL, demo_requests
    with _demo_lock:
        return latest_hundred(global_only=True, baseline=True, relay_only=True) or save(
            dict(scenario=GLOBAL, requests=demo_requests()), demo_revision=GLOBAL_DEMO_REVISION)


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
                             link_profiles=PhotoLinkRates().profiles("cross_layer")))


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


def replay_frame(model, identity, mode, at):
    basis = model.orbit_basis(identity, at)
    if mode in ("sequence", "nadir"):
        pos = model.orbits[identity](at)
        attitude = model.relative[identity]
        if mode == "sequence":
            attitude = attitude(min(at, attitude.times[-1]))
        body = basis @ attitude.as_matrix()
    else:
        pos, body = model.pose(identity, at)
    relative = Rotation.from_matrix(basis.T @ body)
    return dict(time_s=at, position=pos.tolist(), body=body.tolist(), body_to_orbit_xyzw=relative.as_quat().tolist())


def run_batch(payload, *, preset_pointing_loss=True, include_replay=True, max_exposures=1000,
              prepared_physical=None, batch_photo_link_updates=False):
    from astermind.builder.orbit.sgp4.mission_parallel import MissionOrbitWork
    scratch = RUNTIME / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as folder, closing(MissionOrbitWork(folder)) as orbit_work:
        return _run_batch(payload, preset_pointing_loss, include_replay, max_exposures,
                          prepared_physical, batch_photo_link_updates, folder, orbit_work)


_definition_cache = None


def _run_batch(payload, preset_pointing_loss, include_replay, max_exposures,
               prepared_physical, batch_photo_link_updates, folder, orbit_work):
    global _definition_cache
    start = perf_counter()
    from viz import global_photo
    batch = Batch.model_validate(payload, context={"max_exposures": max_exposures})
    exposures = tuple(item for req in batch.requests for item in req.exposures())
    requests = tuple(req for req, _ in exposures)
    if len({req.id for req in requests}) != len(requests):
        raise ValueError("展开后的拍摄编号必须唯一")
    global_scene = batch.scenario == global_photo.GLOBAL
    if prepared_physical is not None:
        manifest, dataset = prepared_physical
    elif batch.definition is not None or global_scene:
        key = batch.definition.model_dump_json() if batch.definition is not None else global_photo.GLOBAL
        cached = _definition_cache
        if cached is not None and cached[0] == key:
            manifest = cached[1]
        else:
            manifest = (batch.definition.manifest(orbit_work=orbit_work) if batch.definition is not None
                        else global_photo.scenario(orbit_work=orbit_work))
            _definition_cache = key, manifest
    else:
        manifest = scenario()
    # A camera delivering its own image needs its access head for the relay.
    # A batch with a compute offload still gives the direct compute path priority.
    if (prepared_physical is None and manifest["network"].get("relay_access_pairs")
            and manifest["network"].get("direct_imaging_compute_pairs")
            and not any(req.processing == "remote" for req in requests)):
        manifest = {**manifest, "network": {**manifest["network"], "prefer_imaging_relay": True}}
    if batch.definition is None:
        manifest = {**manifest, "network": {**manifest["network"], "dynamic_islsim_pointing_loss": preset_pointing_loss}}
    duration = manifest["time"]["duration_s"]
    replay_step = batch.replay_step_s or max(2 if global_scene else 1, ceil(duration / 2880))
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
    if any(series and (req.capture_s > duration or (req.latest_capture_s or 0) > duration)
           for req, series in exposures):
        raise ValueError("连续拍摄的时段超过场景终点")
    physical_start = perf_counter()
    input_timing = dict(orbit_work.timings)
    baseline = None
    physical_timing = {}
    if prepared_physical is None:
        baseline, physical_timing = _mission_physics(manifest, Path(folder) / "physical", orbit_work)
        close_start = perf_counter()
        orbit_work.close()
        physical_timing["worker_shutdown_s"] = perf_counter() - close_start
    scene_start = perf_counter()
    config = build_scene(baseline if baseline is not None else dataset, photo_requests=requests,
                         runtime_network={"faults": faults} if faults else {})
    init_start = perf_counter()
    with Simulation(config, prepared_network=baseline) as sim:
        before = perf_counter()
        result = sim.run(batch_photo_link_updates=batch_photo_link_updates, max_exposures=max_exposures)
        replay_start = perf_counter()
        planning_s = result["photo_planning_wall_s"]
        simulation_s = replay_start - before - planning_s
        fault_events = [e for e in sim.host.log if e["kind"] in {"fault_injected", "fault_restored"}] if faults else []
        scene = {}
        reused = changed_attitudes = 0
        if include_replay:
            model = sim.physical.pointing
            original = baseline.pointing if baseline is not None else None
            for identity, platform in model.platforms.items():
                times = set(range(0, duration + 1, replay_step))
                times.add(duration)
                times.update(s.time_s for s in platform.attitude.samples if 0 <= s.time_s <= duration)
                grid = tuple(sorted(times))
                if original is not None and model.attitude_versions.get(identity) == original.attitude_versions.get(identity):
                    cached = original.replay_cache.get(identity)
                    if cached is None or cached[0] != grid:
                        numeric = original.replay_states(identity, grid)
                        original.replay_cache[identity] = grid, numeric
                    else:
                        reused += 1
                        numeric = cached[1]
                else:
                    changed_attitudes += int(bool(model.attitude_versions.get(identity)))
                    numeric = model.replay_states(identity, grid)
                frames = [dict(time_s=t, position=p, body=b, body_to_orbit_xyzw=q)
                          for t, p, b, q in zip(grid, *(a.tolist() for a in numeric))]
                scene[identity] = dict(platform=platform.model_dump(mode="json"), frames=frames)
        replay_end = perf_counter() if include_replay else replay_start
        energy = None
        if batch.energy is not None and (include_replay or "energy" in batch.model_fields_set):
            # Events belong to individual exposures, including split lines and polygons.
            tasks = requests
            if "photo_exposures" in result:
                tasks = (PhotoRequest.model_validate(shot) for shot in result["photo_exposures"].values())
            energy = energy_report(sim.physical, tasks, result["observations"], batch.energy, duration, scene)
        energy_end = perf_counter() if energy is not None else replay_end
    orders = result.get("photo_orders", {})
    names = {req.id: req.name for req in batch.requests if req.name}
    missions = []
    for req, series in exposures:
        order = orders.get(req.id)
        if order and req.id in names:
            order["name"] = names[req.id]
        for identity in order["shot_ids"] if order else [req.id]:
            missions.append(dict(
                request=result["photo_exposures"][identity] if order else req.model_dump(),
                plan=result["photo_plans"][identity], observation=result["observations"][identity],
                **({"order_id": req.id} if order else {}),
                **({"capture_series": series} if series is not None else {})))
    access = "relay_only"
    if batch.definition:
        has_relay = any(shell.kind == "communication" for shell in batch.definition.shells)
        access = ("direct_and_relay" if batch.definition.direct_with_backbone else "relay_only") if has_relay else "imager_direct"
    summary = dict(id="batch-" + uuid4().hex, epoch=EPOCH, duration_s=duration, missions=missions, scenario=batch.scenario,
                   **(dict(orders=orders, order_counts=dict(Counter(o["status"] for o in orders.values()))) if orders else {}),
                   faults=faults, fault_events=fault_events, dynamic_islsim_pointing_loss=manifest["network"]["dynamic_islsim_pointing_loss"],
                   stations=manifest["ground_ingresses"],
                   **(dict(replay_step_s=replay_step) if include_replay else {}),
                   **(dict(ground_access=access) if batch.definition or global_scene else {}),
                   **(dict(definition=batch.definition.model_dump(mode="json")) if batch.definition else {}),
                   counts=dict(Counter(m["observation"]["status"] for m in missions)), audit=result["photo_audit"],
                   planning_wall_s=planning_s, simulation_wall_s=simulation_s)
    measured = result["measurement"]
    communication = result["communication_runtime_stats"]
    events = measured["photo_events_wall_s"]
    projection = measured["photo_projection_wall_s"]
    audit = measured["photo_audit_wall_s"]
    end = perf_counter()
    summary.update(total_wall_s=end-start, phase_wall_s=dict(
        inputs=physical_start-start, physical=scene_start-physical_start, scene=init_start-scene_start,
        initialization=before-init_start, planning=planning_s, pointing_topology=projection,
        other_events=events-projection, audit=audit, run_setup_reporting=simulation_s-events-audit,
        replay_frames=replay_end-replay_start, cleanup_summary=end-energy_end),
        physical_timing_s=physical_timing, input_timing_s=input_timing, startup_stages=measured["startup_stages"],
        replay_counts=dict(actors=len(scene), unchanged_reused=reused, commanded=changed_attitudes,
                           frames=sum(len(actor["frames"]) for actor in scene.values())),
        communication_timing=result["communication_runtime_stats"], routing_timing=sim.host.net.path_route_cache_info(),
        event_timing=sim.host.event_timings,
        communication_frames={"count": communication.get("network_frame_builds", 0),
                              "wall_s": communication.get("network_frame_wall_s", 0.)},
        pointing_rebuilds=measured["photo_projection_count"],
        pointing_updates=measured["photo_projection_updates"])
    if energy is not None:
        summary["energy"] = energy
        summary["phase_wall_s"]["energy"] = energy_end - replay_end
    return summary, scene


def save(payload, *, preset_pointing_loss=True, demo_revision=None, max_exposures=1000,
         prepared_physical=None, batch_photo_link_updates=False):
    summary, scene = run_batch(payload, preset_pointing_loss=preset_pointing_loss, max_exposures=max_exposures,
                               prepared_physical=prepared_physical, batch_photo_link_updates=batch_photo_link_updates)
    started = perf_counter()
    if demo_revision is not None:
        summary["demo_revision"] = demo_revision
    encoded_scene = zlib.compress(json.dumps(scene, allow_nan=False, separators=(",", ":")).encode(), 1)
    with closing(database()) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            summary["created_at"] = archived_now()
            record = (summary["id"], json.dumps(summary, allow_nan=False), encoded_scene)
            encoded = perf_counter()
            db.execute("INSERT INTO photo_batches VALUES (?,?,?)", record)
            prune_history(db)
        archive_times = (encoded - started, perf_counter() - encoded)
        with db:
            db.execute("INSERT INTO photo_archive_timing SELECT id,?,? FROM photo_batches WHERE id=?",
                       (*archive_times, summary["id"]))
    add_archive_timing(summary, archive_times)
    return summary


def add_archive_timing(summary, times):
    if times is not None:
        summary["phase_wall_s"].update(archive_encode=times[0], archive_write=times[1])
        summary["total_wall_s"] += sum(times)


def read_summary(db, encoded):
    summary = json.loads(encoded)
    times = db.execute("SELECT encode_s,write_s FROM photo_archive_timing WHERE id=?", (summary["id"],)).fetchone()
    add_archive_timing(summary, times)
    return summary


def lookup_task(batch_id, task_id):
    summary = lookup(batch_id)
    order = (summary or {}).get("orders", {}).get(task_id)
    if order:
        return {**order, "missions": [m for m in summary["missions"] if m.get("order_id") == task_id]}
    return next((m for m in (summary or {}).get("missions", ()) if m["request"]["id"] == task_id), None)


def latest_hundred(*, global_only=False, baseline=False, relay_only=False):
    with closing(database()) as db:
        row = db.execute("SELECT summary FROM photo_batches WHERE json_array_length(summary, '$.missions')=100 "
                         "AND (?=0 OR json_extract(summary, '$.scenario')='global-photo-v1') "
                         "AND (?=0 OR (coalesce(json_array_length(summary, '$.faults'),0)=0 "
                         "AND json_extract(summary, '$.demo_revision')=?)) "
                         "AND (?=0 OR json_extract(summary, '$.ground_access')='relay_only') ORDER BY rowid DESC LIMIT 1",
                         (int(global_only), int(baseline), GLOBAL_DEMO_REVISION, int(relay_only))).fetchone()
        return read_summary(db, row[0]) if row else None


def replay_scene(batch_id):
    with closing(database()) as db:
        row = db.execute("SELECT scene,json_extract(summary, '$.stations') FROM photo_batches WHERE id=?", (batch_id,)).fetchone()
    if not row:
        return None
    sites=json.loads(row[1]) if row[1] else [STATION]
    return dict(actors=_decode_scene(row[0]), station=sites[0]["ingress_id"], station_itrs_km=ground_position_km(sites[0]),
                stations=[dict(s,position=ground_position_km(s)) for s in sites])


def _decode_scene(encoded):
    return json.loads(zlib.decompress(encoded) if isinstance(encoded, bytes) else encoded)


def lookup(batch_id, task_id=None):
    with closing(database()) as db:
        row = db.execute("SELECT summary, CASE WHEN ? IS NULL THEN NULL ELSE scene END FROM photo_batches WHERE id=?",
                         (task_id, batch_id)).fetchone()
        if not row:
            return None
        summary = read_summary(db, row[0])
    if task_id is None:
        return summary
    item = next((m for m in summary["missions"] if m["request"]["id"] == task_id), None)
    if not item or item["plan"]["status"] != "planned":
        return None
    actors = _decode_scene(row[1])
    task = item["plan"]["command"]
    actor = actors[task["satellite"]]
    frames = actor["frames"]
    compute = actors.get(task["compute_satellite"])
    if compute:
        # Compute platforms stay nadir-pointing. Interpolate their sampled poses at EO maneuver knots.
        import numpy as np
        from scipy.spatial.transform import Rotation, Slerp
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
