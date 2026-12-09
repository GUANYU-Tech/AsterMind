"""Run a 24-hour mixed imaging stress test over multiple orbital planes."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from astermind.builder.orbit import propagate_sgp4_teme, transform_sgp4_teme_to_itrs
from astermind.builder.physical.network import run_network_experiment
from astermind.engine.optical_strip import ground_hits, lon_lat

from viz.mission_scene import MissionScene, editor_defaults
from viz.photo_scale import DURATION_S, PRODUCTS, SHOTS, measure


PASS_CENTERS = tuple(range(3_300, DURATION_S - 1_000, 7_200))
INTERVAL_S = 1.4
UPLOAD_LEAD_S = 230
STEP_S = 120
CAMERA_PIXELS = 1024


def subpoints(manifest, requests):
    elements = manifest["elements"]
    by_id = {row["satellite_id"]: row for row in elements["satellites"]}
    coords = {}
    for satellite, seconds in requests.items():
        query = propagate_sgp4_teme(dict(elements, satellites=[by_id[satellite]]),
                                    simulation_epoch_utc=manifest["time"]["epoch_utc"],
                                    sample_times_s=sorted(seconds))
        for item in transform_sgp4_teme_to_itrs(query).samples:
            p = np.asarray(item.position_itrs_km)
            lon, lat = lon_lat(ground_hits(p, -p / np.linalg.norm(p)))
            coords[satellite, item.time_s] = float(lat), float(lon)
    return coords


def fleet(satellites, lane_spacing_s=0):
    defaults = editor_defaults()
    definition = {key: defaults[key] for key in MissionScene.model_fields}
    definition.update(duration_s=DURATION_S, step_s=STEP_S, pointing_sampling="sample_hold",
                      dynamic_islsim_pointing_loss=False)
    for shell in definition["shells"]:
        shell.update(planes=2, satellites_per_plane=satellites // 2)
        for device in shell["devices"]:
            if device["kind"] == "camera":
                device.update(pixels=CAMERA_PIXELS, bands=3)
            elif device["kind"] == "storage":
                device.update(capacity_bytes=32_000_000_000)
            elif device["kind"] == "gpu" and shell["kind"] == "compute":
                device.update(hardware_id="nvidia_h200", qwen_max_batch_size=4)
            elif device["kind"] == "laser":
                device.pop("gimbal", None)
                device.pop("fine_pointing", None)
                device.update(capture_deg=78, track_deg=82, max_track_deg_s=70)
    preliminary = MissionScene.model_validate(definition).manifest()
    by_role = {prefix: [n["node_id"] for n in preliminary["network"]["nodes"]
                        if n["node_id"].startswith(prefix)] for prefix in ("EO-", "COM-", "CPU-")}
    lanes = tuple(zip(by_role["EO-"], by_role["COM-"], by_role["CPU-"], strict=True))
    centers = [tuple(center + (index - (len(lanes) - 1) / 2) * lane_spacing_s for center in PASS_CENTERS)
               for index in range(len(lanes))]
    if any(times[0] < UPLOAD_LEAD_S or times[-1] + 450 > DURATION_S for times in centers):
        raise ValueError("spacing places an upload or delivery window outside the day")
    coordinates = subpoints(preliminary, {
        relay: {*times, *(center - UPLOAD_LEAD_S for center in times)}
        for (_, relay, _), times in zip(lanes, centers, strict=True)
    })
    stations, pairs = [], []
    for index, (imaging, relay, _) in enumerate(lanes):
        pairs.append((imaging, relay))
        for window, center in enumerate(centers[index]):
            for suffix, at in (("UP", center - UPLOAD_LEAD_S), ("RX", center)):
                name = f"{suffix}-{index + 1:02d}-{window + 1:02d}"
                lat, lon = coordinates[relay, at]
                stations.append(dict(ingress_id=name, lat_deg=lat, lon_deg=lon,
                                     min_elevation_deg=10, altitude_km=0))
                pairs.append((name, relay))
    definition["stations"] = stations
    manifest = MissionScene.model_validate(definition).manifest()
    network = manifest["network"]
    network["explicit_pairs"] = pairs
    network["link_profiles"]["sgl"]["bandwidth_bps"] = 40e6
    network["link_profiles"]["communication_isl"]["bandwidth_bps"] = 80e6
    network["link_profiles"]["cross_layer"]["bandwidth_bps"] = 80e6
    return definition, manifest, lanes, centers


def workload(definition, manifest, lanes, centers, count):
    if not 0 < count <= 10_000 or count % SHOTS:
        raise ValueError("choose a positive multiple of 5 up to 10000")
    waves = [(index, window) for window in range(len(PASS_CENTERS)) for index in range(len(lanes))]
    assignments = Counter(waves[i % len(waves)] for i in range(count // SHOTS))
    groups = []
    wanted = {eo: set() for eo, _, _ in lanes}
    for (index, window), region_count in assignments.items():
        center = centers[index][window]
        for region in range(region_count):
            middle = center + (region - (region_count - 1) / 2) * SHOTS * INTERVAL_S
            wanted[lanes[index][0]].add(middle)
            groups.append((index, window, region, middle))
    coords = subpoints(manifest, {node: times for node, times in wanted.items() if times})
    requests = []
    for index, window, region, middle in groups:
        imaging, _, compute = lanes[index]
        context = f"{index + 1:02d}-{window + 1:02d}"
        center = centers[index][window]
        lat, lon = coords[imaging, middle]
        product = PRODUCTS[(region + window + index) % len(PRODUCTS)]
        name = f"pass-{window + 1:02d}-{index + 1:02d}-{region + 1:03d}-{product}"
        request = dict(id=name, capture_s=middle - (SHOTS // 2) * INTERVAL_S,
                       capture_count=SHOTS, capture_interval_s=INTERVAL_S,
                       ground_station=f"RX-{context}", uplink_station=f"UP-{context}",
                       submitted_s=center - UPLOAD_LEAD_S, slew_rate_deg_s=30, settle_s=0.1,
                       imaging_candidates=[imaging], target=dict(name=name, lat_deg=lat, lon_deg=lon),
                       delivery_deadline_s=center + 450, processing="raw")
        if product == "compress":
            request.update(processing="local", processing_demo=dict(method="compress", reduction_ratio=4, duration_s=0.15))
        elif product == "qwen":
            request.update(processing="remote", compute_candidates=[compute],
                           processing_demo=dict(method="vlm", result_bytes=128,
                                                qwen_vl=dict(prompt_tokens=32, output_tokens=32)))
        requests.append(request)
    return dict(scenario="custom", definition=definition, replay_step_s=STEP_S, requests=requests)


def prepare(manifest, output, workers):
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    dataset = output / ("physical-" + sha256(encoded).hexdigest()[:12])
    if (dataset / "network_result.json").is_file():
        print(f"Using completed physical dataset at {dataset}", flush=True)
        return dataset
    start = perf_counter()
    result = run_network_experiment(manifest, dataset, _workers=workers, export_mode="core",
                                    progress=lambda phase: print(phase, flush=True))
    (output / "physical-timing.json").write_text(json.dumps({
        "wall_s": perf_counter() - start, "phases_s": result["timing_s"], "dataset": str(dataset)
    }, indent=2), encoding="utf-8")
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--satellites-per-role", type=int, default=8, choices=(2, 4, 8, 16))
    parser.add_argument("--counts", nargs="+", type=int, default=(1000, 10_000))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lane-spacing-s", type=int, default=0,
                        help="Stagger submissions and observation windows between imaging lanes")
    parser.add_argument("--link-mode", choices=("per-command", "batched", "compare"), default="batched")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-output", type=Path, help="Reuse or build the matching physical dataset here")
    arguments = parser.parse_args()
    output = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    if arguments.lane_spacing_s < 0:
        parser.error("--lane-spacing-s must be nonnegative")
    definition, manifest, lanes, centers = fleet(arguments.satellites_per_role, arguments.lane_spacing_s)
    dataset = prepare(manifest, arguments.physical_output or output, arguments.workers)
    modes = ("per-command", "batched") if arguments.link_mode == "compare" else (arguments.link_mode,)
    for count in arguments.counts:
        payload = workload(definition, manifest, lanes, centers, count)
        for mode in modes:
            location = output / mode
            location.mkdir(exist_ok=True)
            print(f"Link mode {mode}", flush=True)
            measure(count, location, workload=payload, max_exposures=10_000,
                    prepared_physical=(manifest, dataset), batch_photo_link_updates=mode == "batched")


if __name__ == "__main__":
    main()
