"""Build and execute the Hangzhou optical pass through the ordinary scenario builder and engine."""

import math
import base64
import hashlib
import io
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import numpy as np
from pydantic import Field, FiniteFloat
from scipy.spatial.transform import Rotation
from astermind.common.contracts import Contract
from astermind.builder.config.platform import AttitudeSample, Platform, read_platform
from astermind.builder.config.observation import FixedPhoto, GroundTarget, Observation, StripObservation
from astermind.builder.orbit import walker_delta_elements, propagate_sgp4_teme, transform_sgp4_teme_to_itrs
from astermind.builder.physical.network import run_network_experiment
from astermind.builder.scene import build_scene
from astermind.engine.simulation import Simulation
from astermind.engine.optical_strip import ground_hits, lon_lat
from astermind.engine.state.network import ground_position_km
from astermind.engine.state.pointing import unit

EPOCH = "2026-05-01T00:00:00.000000Z"
DURATION = 180
AIM = 95
STATION = dict(
    ingress_id="Shanghai-RX", lat_deg=31.23, lon_deg=121.47, altitude_km=0.0, min_elevation_deg=75.0
)
COMPUTE_ID = "SW-CPU-01"
DEFAULT_SATELLITE = dict(
    id="SW-EO-01",
    kind="remote_sensing",
    body_radius_m=0.5,
    devices=[
        dict(id="PAN-1", kind="camera", mount=dict(position_m=[0, 0, 0.6], axis=[0, 0, 1]), pixels=1536),
        dict(
            id="RF-1",
            kind="rf",
            mount=dict(position_m=[0, 0.25, 0.6], axis=[0, 0, 1]),
            capture_deg=75,
            track_deg=80,
        ),
        dict(id="GPU-1", kind="gpu", hardware_id="nvidia_a800"),
        dict(id="SSD-1", kind="storage"),
    ],
)


def compute_platform(identity):
    return dict(id=identity, kind="compute", body_radius_m=.5, devices=[
        dict(id="GPU-C", kind="gpu"),
        dict(id="ISL-A", kind="laser", mount=dict(position_m=[-.6, 0, 0], axis=[-1, 0, 0])),
        dict(id="RF-C", kind="rf", mount=dict(position_m=[0, 0, .6], axis=[0, 0, 1]), capture_deg=75, track_deg=80)])


class Preview(Contract):
    lat_deg: Annotated[FiniteFloat, Field(ge=-90, le=90)] = 30.274
    lon_deg: Annotated[FiniteFloat, Field(ge=-180, le=180)] = 120.155
    use_gpu: bool = True
    samples: Annotated[tuple[AttitudeSample, ...], Field(max_length=2048)] | None = None
    platform: Platform | None = None
    strip: StripObservation | None = None
    fixed_photo: FixedPhoto | None = None
    next_photo: FixedPhoto | None = None


@lru_cache(maxsize=1)
def orbit():
    # Fix the orbit once. Editing the target never moves the satellite or the receiving station.
    def elements(raan):
        return walker_delta_elements(
            name="SW",
            altitude_km=550,
            inclination_deg=53,
            planes=1,
            satellites_per_plane=1,
            epoch_utc=EPOCH,
            raan0_deg=raan,
            u0_deg=32.8,
        )

    def state(bundle):
        return transform_sgp4_teme_to_itrs(
            propagate_sgp4_teme(bundle, simulation_epoch_utc=EPOCH, sample_times_s=[AIM])
        ).samples[0]

    center = state(elements(0)).position_itrs_km
    lon = math.degrees(math.atan2(center[1], center[0]))
    bundle = elements((120.78 - lon) % 360)
    return bundle, state(bundle)


def generate_samples(camera, target):
    _, sample = orbit()
    p = np.asarray(sample.position_itrs_km)
    v = np.asarray(sample.velocity_itrs_km_s) + np.cross([0, 0, 7.292115e-5], p)
    z = -unit(p)
    y = unit(np.cross(z, v))
    basis = np.column_stack((np.cross(y, z), y, z))
    ray = basis.T @ unit(np.asarray(ground_position_km(target.model_dump())) - p)
    axis = np.asarray(camera.mount.axis)
    cross = np.cross(axis, ray)
    angle = min(math.atan2(np.linalg.norm(cross), np.dot(axis, ray)), math.radians(30))
    if np.linalg.norm(cross) < 1e-12:
        cross = np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0])
    aim = Rotation.from_rotvec(unit(cross) * angle).as_quat().tolist()
    neutral = [0, 0, 0, 1]
    duration = max(1.0, math.degrees(angle))  # commanded slew rate 1 degree/s
    return [
        dict(time_s=t, quaternion_xyzw=q)
        for t, q in [
            (0, neutral),
            (AIM - 5 - duration, neutral),
            (AIM - 5, aim),
            (AIM + 5, aim),
            (AIM + 5 + duration, neutral),
            (DURATION, neutral),
        ]
    ]


def simulate(payload):
    options = Preview.model_validate(payload)
    return _run(options.model_dump_json())


@lru_cache(maxsize=8)
def _run(encoded):
    options = Preview.model_validate_json(encoded)
    platform = options.platform or read_platform(DEFAULT_SATELLITE)
    strip = options.strip
    fixed = options.fixed_photo
    following = options.next_photo
    if following and (not fixed or following.satellite != fixed.satellite or following.id == fixed.id
                      or following.capture_s <= fixed.capture_s):
        raise ValueError("连续拍摄需要同星、独立任务 ID 和递增的拍摄时刻")
    remote = any(t and t.processing == "remote" for t in (fixed, following))
    requested = fixed or strip
    if fixed and (strip or options.samples is not None):
        raise ValueError("定时拍照使用任务指定姿态")
    cam = next((d for d in platform.devices if d.kind == "camera" and (not requested or d.id == requested.camera)), None)
    gpu = next((d for d in platform.devices if d.kind == "gpu"), None)
    if cam is None or (not requested and options.use_gpu and gpu is None):
        raise ValueError("请选择装有光学相机的卫星；本星处理还需要 GPU")
    target = GroundTarget(name="AOI-01", lat_deg=options.lat_deg, lon_deg=options.lon_deg)
    if strip:
        if math.ceil((strip.end_s - strip.start_s) * strip.line_rate_hz) > 8192:
            raise ValueError("strip PNG preview supports up to 8192 scan lines")
        region = strip.target
        target = GroundTarget(name=region.name, lat_deg=(region.south_deg + region.north_deg) / 2,
                              lon_deg=(region.west_deg + region.longitude_span / 2 + 180) % 360 - 180)
    sat = platform.model_dump(mode="json")
    if fixed:
        sat["attitude"] = {"mode": "nadir"}
    else:
        samples = (generate_samples(cam, target) if options.samples is None
                   else [s.model_dump() for s in options.samples])
        sat["attitude"] = {"mode": "sequence", "samples": samples}
    sat = read_platform(sat).model_dump(mode="json")
    bundle, _ = orbit()
    elements = bundle.to_dict()
    elements["satellites"][0]["satellite_id"] = sat["id"]
    manifest = dict(
        schema_version="orbitserve.network_experiment.v1",
        time=dict(epoch_utc=EPOCH, duration_s=DURATION, step_s=2),
        elements=elements,
        ground_ingresses=[dict(STATION, min_elevation_deg=30) if fixed else STATION],
        network=dict(
            nodes=[
                dict(node_id=sat["id"], role="communication", platform=sat),
                dict(node_id=STATION["ingress_id"], role="ground", sgl_terminals=1),
            ],
            communication_topology="explicit",
            link_profiles={"sgl": dict(bandwidth_bps=2e6, setup_time_s=0.1, max_distance_km=2500)},
        ),
    )
    if remote:
        if any(t and t.processing == "remote" and t.compute_satellite != COMPUTE_ID for t in (fixed, following)):
            raise ValueError("预演算力星为 " + COMPUTE_ID)
        if options.platform is None:
            sat["devices"].append(dict(id="ISL-F", kind="laser", mount=dict(position_m=[.6,0,0], axis=[1,0,0])))
        if not any(d["kind"] == "laser" for d in sat["devices"]):
            raise ValueError("跨星处理需要在遥感星安装激光终端")
        seed = elements["satellites"][0]
        elements["satellites"].append(dict(seed, satellite_id=COMPUTE_ID, satnum=seed["satnum"]+1,
                                          mean_anomaly_deg=(seed["mean_anomaly_deg"]+2) % 360))
        compute = compute_platform(COMPUTE_ID)
        net = manifest["network"]
        net["nodes"][1]["sgl_terminals"] = 2
        net["nodes"].append(dict(node_id=COMPUTE_ID, role="compute", platform=compute))
        net["ground_roles"] = ["communication", "compute"]
        net["link_profiles"]["cross_layer"] = dict(bandwidth_bps=20e6, setup_time_s=2, max_distance_km=4000)
    task = requested or Observation(
        id="EO-001",
        satellite=sat["id"],
        camera=cam.id,
        target=target,
        ground_station=STATION["ingress_id"],
        gpu=gpu.id if options.use_gpu else None,
        start_s=AIM - 6,
        end_s=AIM + 14,
        settle_s=2,
        exposure_s=3,
    )
    with TemporaryDirectory(prefix="astermind-observation-") as temp:
        dataset = Path(temp) / "physical"
        run_network_experiment(manifest, dataset, _workers=1, export_mode="core")
        tasks = [task, following] if following else [task]
        config = build_scene(dataset, {}, observations=tasks)
        with Simulation(config) as sim:
            result = sim.run()
            model = sim.physical.pointing
            frames = []
            frame_times = set(range(DURATION + 1))
            if fixed:
                frame_times.update(s.time_s for s in model.platforms[sat["id"]].attitude.samples if s.time_s <= DURATION)
            for t in sorted(frame_times):
                p, b = model.pose(sat["id"], t)
                frame = dict(time_s=t, position=p.tolist(), body=b.tolist())
                if fixed:
                    relative = Rotation.from_matrix(model.orbit_basis(sat["id"], t).T @ b)
                    frame["body_to_orbit_xyzw"] = relative.as_quat().tolist()
                if remote:
                    cp, cb = model.pose(COMPUTE_ID, t)
                    frame["compute"] = dict(position=cp.tolist(), body=cb.tolist())
                frames.append(frame)
            row = result["observations"][task.id]
            if row["product"] and not fixed:
                render_image(row["product"])
            rf = next((edge for edge in sim.physical.edges if edge["kind"] == "sgl"
                       and sat["id"] in (edge["endpoint_a"], edge["endpoint_b"])), None)
            contacts = []
            for r in sim.physical.link_frames[rf["link_id"]] if rf else ():
                if r["state"] != "UP" or r["end_s"] <= r["time_s"]:
                    continue
                if contacts and contacts[-1][1] == r["time_s"]:
                    contacts[-1][1] = r["end_s"]
                else:
                    contacts.append([r["time_s"], r["end_s"]])
            return dict(
                epoch=EPOCH,
                duration_s=DURATION,
                frames=frames,
                platform=model.platforms[sat["id"]].model_dump(mode="json"),
                cells=len(result["cells"]),
                task=task.model_dump(),
                observation=row,
                **({"missions":[dict(task=item.model_dump(), observation=result["observations"][item.id])
                                for item in tasks]} if following else {}),
                **({"compute_platform":model.platforms[COMPUTE_ID].model_dump(mode="json")} if remote else {}),
                contacts=contacts,
                target_itrs_km=None if fixed else ground_position_km(target.model_dump()),
                station_itrs_km=ground_position_km(STATION),
                station=manifest["ground_ingresses"][0],
            )


def render_image(product):
    """Sample the Earth texture through a frame exposure or per-line pushbroom poses."""
    from PIL import Image

    with Image.open(Path(__file__).parent / "cell/assets/earth-blue-marble.jpg") as texture:
        earth = np.asarray(texture.convert("RGB"))
    h, w = earth.shape[:2]
    geo = product["geometry"]
    strip = product.get("mode") == "pushbroom"
    if strip:
        width, height = product["width_pixels"], product["height_pixels"]
        rows = geo["scanline_indices"]
        origins, axes, across = (np.asarray(geo[key])[rows, None, :]
                                 for key in ("origins_itrs_km", "axes_itrs", "across_itrs"))
    else:
        width = height = product["source_pixels"]
        origin = np.asarray(geo["origin_itrs_km"])
    offsets = (2 * (np.arange(width) + 0.5) / width - 1) * math.tan(math.radians(geo["half_fov_deg"]))
    if not strip:
        columns = np.asarray(geo["axis_itrs"]) + offsets[:, None] * geo["right_itrs"]
    data = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(0, height, 32):
        block = slice(i, i + 32)
        if strip:
            hits = ground_hits(origins[block], axes[block] + offsets[None, :, None] * across[block])
        else:
            rays = columns[None, :, :] - offsets[block, None, None] * geo["up_itrs"]
            hits = ground_hits(origin, rays)
        lon, lat = np.moveaxis(np.nan_to_num(lon_lat(hits)), -1, 0)
        x = (lon / 360 + 0.5) * w - 0.5
        y = np.clip((0.5 - lat / 180) * h - 0.5, 0, h - 1)
        ix = np.floor(x).astype(int) % w
        iy = np.floor(y).astype(int)
        fx = (x - np.floor(x))[:, :, None]
        fy = (y - iy)[:, :, None]
        top = earth[iy, ix] * (1 - fx) + earth[iy, (ix + 1) % w] * fx
        bottom = (
            earth[np.minimum(iy + 1, h - 1), ix] * (1 - fx)
            + earth[np.minimum(iy + 1, h - 1), (ix + 1) % w] * fx
        )
        data[i : i + 32] = np.where(
            np.isfinite(hits[..., :1]), top * (1 - fy) + bottom * fy, 0
        ).round()
    raster = Image.fromarray(data)
    if product.get("processing") == "2x2_bin":
        raster = raster.reduce(2)
    raw = raster.tobytes()
    if len(raw) != product["bytes"]:
        raise ValueError("product pixel buffer does not match the downlink byte count")
    product["sha256"] = hashlib.sha256(raw).hexdigest()
    out = io.BytesIO()
    raster.save(out, format="PNG")
    product["image_url"] = "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")
