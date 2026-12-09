"""Exercise the supported photo workflow over a full day with reproducible requests."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from astermind.builder.orbit import propagate_sgp4_teme, transform_sgp4_teme_to_itrs
from astermind.engine.optical_strip import ground_hits, lon_lat

from viz.mission_scene import MissionScene, editor_defaults
from viz.photo_batch import replay_scene, save


DURATION_S = 86_400
SHOTS = 5
INTERVAL_S = 3
TRACK_CENTERS = tuple(range(3_600, DURATION_S, 7_200))
PRODUCTS = ("raw", "compress", "qwen")
STATION_ELEVATION_DEG = 10


def daily_workload(count):
    if not 0 < count <= 1000 or count % SHOTS:
        raise ValueError("choose a positive multiple of 5 up to 1000")
    defaults = editor_defaults()
    definition = {key: defaults[key] for key in MissionScene.model_fields}
    definition.update(duration_s=DURATION_S, step_s=60, pointing_sampling="sample_hold",
                      dynamic_islsim_pointing_loss=False)
    shells = {shell["kind"]: shell for shell in definition["shells"]}
    camera = next(d for d in shells["remote_sensing"]["devices"] if d["kind"] == "camera")
    camera.update(pixels=448, bands=3)
    gpu = next(d for d in shells["compute"]["devices"] if d["kind"] == "gpu")
    gpu.update(hardware_id="nvidia_h200", qwen_max_batch_size=4)

    station_template = definition["stations"][0]
    for shell in shells.values():
        for device in shell["devices"]:
            if device["kind"] == "laser":
                device.update(capture_deg=75, track_deg=80, max_track_deg_s=60)
    manifest = MissionScene.model_validate(definition).manifest()
    elements = manifest["elements"]
    eo = next(row for row in elements["satellites"] if row["satellite_id"].startswith("EO-"))
    region_count = count // SHOTS
    slots = [index % len(TRACK_CENTERS) for index in range(region_count)]
    remaining = Counter(slots)
    placed = Counter()
    groups = []
    for index, slot in enumerate(slots):
        center = TRACK_CENTERS[slot]
        at = center + int((placed[slot] - (remaining[slot] - 1) / 2) * SHOTS * INTERVAL_S)
        groups.append((index, slot, at))
        placed[slot] += 1
    times = sorted({*TRACK_CENTERS, *(at for _, _, at in groups)})
    trace = transform_sgp4_teme_to_itrs(propagate_sgp4_teme(
        dict(elements, satellites=[eo]), simulation_epoch_utc=manifest["time"]["epoch_utc"],
        sample_times_s=times))
    coordinates = {}
    for sample in trace.samples:
        position = np.asarray(sample.position_itrs_km)
        lon, lat = lon_lat(ground_hits(position, -position / np.linalg.norm(position)))
        coordinates[sample.time_s] = (float(lat), float(lon))

    definition["stations"] = []
    for slot, center in enumerate(TRACK_CENTERS):
        lat, lon = coordinates[center]
        definition["stations"].append(dict(station_template, ingress_id=f"Station-{slot + 1:02d}",
                                           lat_deg=lat, lon_deg=lon, min_elevation_deg=STATION_ELEVATION_DEG))
    requests = []
    for index, slot, at in groups:
        lat, lon = coordinates[at]
        station = definition["stations"][slot]["ingress_id"]
        product = PRODUCTS[(index + index // len(TRACK_CENTERS)) % len(PRODUCTS)]
        request = dict(id=f"{product}-region-{index + 1:03d}", capture_s=at - (SHOTS // 2) * INTERVAL_S,
                       capture_count=SHOTS, capture_interval_s=INTERVAL_S, ground_station=station,
                       submitted_s=TRACK_CENTERS[slot] - 240, slew_rate_deg_s=25, settle_s=0.1,
                       target=dict(name=f"Region-{index + 1:03d}", lat_deg=lat, lon_deg=lon),
                       delivery_deadline_s=TRACK_CENTERS[slot] + 400, processing="raw")
        if product == "compress":
            request.update(processing="local", processing_demo=dict(method="compress", reduction_ratio=4, duration_s=0.15))
        elif product == "qwen":
            request.update(processing="remote", processing_demo=dict(method="vlm", result_bytes=128,
                           qwen_vl=dict(prompt_tokens=32, output_tokens=32)))
        requests.append(request)
    return dict(scenario="custom", definition=definition, replay_step_s=60, requests=requests)


def measure(count, output, *, workload=None, **options):
    if workload is None:
        workload = daily_workload(count)
    (output / f"input-{count}.json").write_text(json.dumps(workload, indent=2), encoding="utf-8")
    print(f"Starting {count} exposures over {DURATION_S} simulated seconds", flush=True)
    summary = save(workload, **options)
    replay = replay_scene(summary["id"])
    frames = {key: len(actor["frames"]) for key, actor in replay["actors"].items()}
    if summary["duration_s"] != DURATION_S or not frames or any(
        actor["frames"][0]["time_s"] != 0 or actor["frames"][-1]["time_s"] != DURATION_S
        for actor in replay["actors"].values()
    ):
        raise RuntimeError("day replay is incomplete")
    routes = {product: Counter() for product in PRODUCTS}
    reasons = Counter()
    raw_bytes = downlink_bytes = 0
    exposures = []
    for mission in summary["missions"]:
        row = mission["observation"]
        demo = mission["request"].get("processing_demo")
        product = "raw" if not demo else "qwen" if demo["qwen_vl"] else demo["method"]
        routes[product][row["status"]] += 1
        events = {event["stage"]: event for event in row["events"]}
        raw_bytes += events.get("captured", {}).get("bytes", 0)
        if row["status"] == "received":
            downlink_bytes += row["product"]["bytes"]
        if "captured" in events:
            exposures.append(events["captured"]["time_s"])
        reason = events.get("failed", events.get("rejected", {})).get("reason")
        if reason:
            reasons[reason] += 1
    report = dict(requests=count, groups=len(workload["requests"]), batch_id=summary["id"],
                  duration_s=summary["duration_s"], counts=summary["counts"], routes=routes,
                  failure_reasons=reasons, audit=summary["audit"], frames_by_satellite=frames,
                  recorded_capture_count=len(exposures), occupied_capture_hours=len({int(t) // 3600 for t in exposures}),
                  capture_span_s=[min(exposures), max(exposures)] if exposures else None,
                  captured_bytes=raw_bytes, received_bytes=downlink_bytes,
                  wall_s=summary["total_wall_s"], simulation_wall_s=summary["simulation_wall_s"],
                  phases_s=summary["phase_wall_s"], pointing_updates=summary["pointing_rebuilds"],
                  communication_frames=summary["communication_frames"])
    (output / f"report-{count}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if summary["audit"] or len(summary["missions"]) != count or any(not route["received"] for route in routes.values()):
        raise RuntimeError("benchmark failed the audit or a delivery path was not exercised")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", nargs="+", type=int, default=[100, 300, 1000])
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    for count in arguments.counts:
        measure(count, arguments.output)


if __name__ == "__main__":
    main()
