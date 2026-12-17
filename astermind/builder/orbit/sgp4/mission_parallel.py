"""Request-scoped orbital samples shared by candidate screening and offline geometry."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter, deque
from dataclasses import replace
from itertools import islice
from math import ceil
import multiprocessing
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .elements import load_sgp4_element_bundle
from .propagation import Sgp4TemeSample, propagate_sgp4_teme


def _sample(job):
    path, bundle, epoch, times, offset = job
    result = propagate_sgp4_teme(bundle, simulation_epoch_utc=epoch, sample_times_s=times)
    data = np.load(path, mmap_mode="r+")
    rows = data[offset : offset + len(times)].reshape(-1, 6)
    for row, sample in zip(rows, result.samples, strict=True):
        row[:3], row[3:] = sample.position_teme_km, sample.velocity_teme_km_s
    return replace(result, samples=())


def _teme_states(path, ids, template, times, offset):
    data = np.load(path, mmap_mode="r")
    return replace(template, samples=tuple(
        Sgp4TemeSample(t, name, tuple(row[:3]), tuple(row[3:]))
        for t, frame in zip(times, data[offset : offset + len(times)], strict=True)
        for name, row in zip(ids, frame, strict=True)))


def _earth_states(job):
    from .frames import compute_sgp4_sun_positions_itrs, transform_sgp4_teme_to_itrs
    path, earth_path, ids, template, times, offset = job
    earth = transform_sgp4_teme_to_itrs(_teme_states(path, ids, template, times, offset))
    # The Sun depends on the epoch, so one validated satellite per instant suffices.
    sun = compute_sgp4_sun_positions_itrs(replace(earth, samples=earth.samples[::len(ids)]))
    data = np.load(earth_path, mmap_mode="r+")
    for dest, sample in zip(data[offset:offset+len(times)].reshape(-1, 6), earth.samples, strict=True):
        dest[:3], dest[3:] = sample.position_itrs_km, sample.velocity_itrs_km_s
    return replace(earth, samples=()), sun


def _windows(job):
    from .frames import Sgp4ItrsSample
    from .geometry import sampled_ground_windows, sampled_isl_windows
    from .trace import _geometry_partition, _sgp4_trace_payload

    path, earth_path, ids, template, bundle, times, offset, stations, pairs, earth, sun = job
    propagation = _teme_states(path, ids, template, times, offset)
    data = np.load(earth_path, mmap_mode="r")
    earth = replace(earth, samples=tuple(
        Sgp4ItrsSample(t, name, tuple(row[:3]), tuple(row[3:]))
        for t, frame in zip(times, data[offset:offset+len(times)], strict=True)
        for name, row in zip(ids, frame, strict=True)))
    geometry = _geometry_partition((earth, (), (), sun, True))
    payload = _sgp4_trace_payload(bundle, propagation, earth, geometry, False, (), True)
    payload["sgl_windows"] = sampled_ground_windows(earth, times, stations)
    payload["isl_windows"] = sampled_isl_windows(earth, times, pairs)
    return payload


class MissionOrbitWork:
    def __init__(self, folder, workers=None):
        self.path = str(Path(folder) / "orbital-states.npy")
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        self.limit = max(1, available)
        self.requested_workers = workers
        self.workers = 1
        self.pool = None
        self.template = None
        self.timings = {}
        self.pointing_counts = {}

    def map(self, function, jobs):
        if self.pool is None:
            yield from map(function, jobs)
            return
        jobs = iter(jobs)
        pending = deque(self.pool.submit(function, job) for job in islice(jobs, self.workers * 2))
        while pending:
            yield pending.popleft().result()
            for job in islice(jobs, 1):
                pending.append(self.pool.submit(function, job))

    def close(self):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)
            self.pool = None

    def positions(self, elements, epoch, times):
        bundle = load_sgp4_element_bundle(elements)
        times = tuple(map(float, times))
        if self.template is None:
            self.bundle, self.times, self.epoch = bundle, times, epoch
            self.ids = tuple(sorted(row.satellite_id for row in bundle.satellites))
            size = len(self.ids) * len(times)
            target = self.requested_workers or max(1, size // 4000)
            self.workers = max(1, min(self.limit, len(times) - 1, target))
            if self.workers > 1:
                for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                    os.environ[key] = "1"
                # The web service keeps TMPDIR on the experiment volume. WSL's
                # Windows mounts support our memory maps but not forkserver's Unix socket.
                self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))
            start = perf_counter()
            buffer = np.lib.format.open_memmap(
                self.path, mode="w+", dtype=np.float64, shape=(len(times), len(self.ids), 6)
            )
            del buffer
            step = max(1, min(ceil(len(times) / self.workers), 50_000 // len(self.ids)))
            jobs = ((self.path, bundle, epoch, times[i : i + step], i) for i in range(0, len(times), step))
            self.template, *_ = self.map(_sample, jobs)
            self.timings.update(
                position_s=perf_counter() - start, position_samples=size, offline_workers=self.workers
            )
        elif (bundle, times, epoch) != (self.bundle, self.times, self.epoch):
            raise ValueError("orbital samples do not match this physical scene")
        return np.load(self.path, mmap_mode="r")[:, :, :3]

    def pointing(self, network):
        from .mission_pointing import build_body_samples, pointing_partition
        from astermind.engine.setup.islsim import feasible_range_bracket

        if self.pool is None or network.pointing is None:
            return None
        model = network.pointing
        times = np.asarray(network.environment_times)
        items = [
            (e, network.windows.get((e["endpoint_a"], e["endpoint_b"]), ()))
            for e in network.edges
            if network._uses_pointing(e)
        ]
        step = max(1, ceil(len(items) / (2 * self.workers)))
        limits = {}
        positions = {}
        if (network.physical_attributes is None and not network.manual_disabled_links
                and not network.observed_faults and all(t == network.environment_times for t in network.sample_times.values())):
            for name, profile in network.spec.link_profiles.items():
                bracket = feasible_range_bracket(profile) if profile.capacity_model == "islsim" else None
                if profile.sun_exclusion_angle_deg is None and (profile.capacity_model == "fixed" or bracket is not None):
                    limits[name] = profile.max_distance_km, bracket
            if limits:
                positions = {n: np.asarray([p for _, p in rows]) for n, rows in network.samples.items()}
                positions.update({n: np.asarray([p]) for n, p in network.ground_positions.items()})
        members = sorted({e[key] for e, windows in items if windows for key in ("endpoint_a", "endpoint_b")
                          if e[key] in model.platforms})
        indices = {node: i for i, node in enumerate(members)}
        body_path = None
        if members and hasattr(model, "sample_times") and len(members) * len(model.sample_times) * 288 <= 256 * 1024**2:
            body_path = str(Path(self.path).with_name("body-frames.npy"))
            storage = np.lib.format.open_memmap(body_path, mode="w+", dtype=np.float64,
                                                shape=(len(members), len(model.sample_times)*3, 4, 3))
            del storage
            batch = ceil(len(members) / self.workers)
            groups = (members[i:i+batch] for i in range(0, len(members), batch))
            for _ in self.map(build_body_samples, (
                (model.worker_state(nodes), [(n, indices[n]) for n in nodes], body_path, model.sample_times)
                for nodes in groups
            )):
                pass

        def jobs():
            for i in range(0, len(items), step):
                part = items[i : i + step]
                nodes = {n for edge, _ in part for n in (edge["endpoint_a"], edge["endpoint_b"])}
                body = (body_path, {n: indices[n] for n in nodes if n in indices}, model.sample_times) if body_path else None
                yield model.worker_state(nodes), part, times, {n: positions[n] for n in nodes if n in positions}, limits, body

        probes, counts = {}, Counter()
        for piece, stats in self.map(pointing_partition, jobs()):
            probes.update(piece)
            counts.update(stats)
        self.pointing_counts = dict(counts, shared_body_satellites=len(members) if body_path else 0)
        return probes

    def trace(self, elements, epoch, times, stations, pairs, timings):
        from astermind.builder.orbit.trace import write_orbit_trace
        from .trace import _merge_sample_windows, _uniform_step

        sampled_before_trace = self.template is not None
        self.positions(elements, epoch, times)
        timings.update({k:v for k,v in self.timings.items() if k != "position_s" or not sampled_before_trace})
        start = perf_counter()
        n = len(times) - 1
        step = max(
            1,
            min(
                120,
                ceil(n / self.workers),
                100_000 // len(self.ids),
                # SGL visibility uses a spatial index, not a station × satellite matrix.
                1_000_000 // max(1, len(pairs) + len(stations)),
            ),
        )
        offsets = range(0, n, step)
        earth_path = str(Path(self.path).with_name("itrs-states.npy"))
        storage = np.lib.format.open_memmap(earth_path, mode="w+", dtype=np.float64,
                                            shape=(len(times), len(self.ids), 6))
        del storage
        unique_jobs = ((self.path, earth_path, self.ids, self.template, times[i:i+step], i)
                       for i in range(0, len(times), step))
        sun_samples = []
        predictive = False
        for earth, sun in self.map(_earth_states, unique_jobs):
            sun_samples.extend(sun.samples)
            predictive |= earth.earth_orientation_quality == "predictive"
        quality = "predictive" if predictive else "definitive"
        earth = replace(earth, earth_orientation_quality=quality)
        sun = replace(sun, earth_orientation_quality=quality)
        self.sun_positions = [sample.to_dict() for sample in sun_samples]
        timings["coordinate_transform_s"] = perf_counter() - start
        timings["transformed_satellite_samples"] = len(times) * len(self.ids)
        timings["geometry_chunks"] = len(offsets)
        start = perf_counter()
        jobs = (
            (self.path, earth_path, self.ids, self.template, self.bundle, times[i:i+step+1], i, stations, pairs,
             earth, replace(sun, samples=tuple(sun_samples[i:i+step+1])))
            for i in offsets
        )
        rows = []
        windows = {"sgl_windows": [], "isl_windows": [], "sunlight_windows": []}
        first = None
        for offset, payload in zip(offsets, self.map(_windows, jobs), strict=True):
            if first is None:
                first = payload
            rows.extend(r for r in payload["ephemeris_samples"] if not offset or r["time_s"] > times[offset])
            for key, store in windows.items():
                store.extend(payload[key])
        timings["visibility_windows_s"] = perf_counter() - start
        start = perf_counter()
        first["time"].update(
            start_s=times[0], end_s=times[-1], duration_s=times[-1] - times[0], step_s=_uniform_step(times)
        )
        first["ephemeris_samples"] = rows
        for key, store in windows.items():
            first[key] = _merge_sample_windows(store, key) if len(offsets) > 1 else store
        timings["window_merge_s"] = perf_counter() - start
        start = perf_counter()
        sink = []
        write_orbit_trace(None, **first, _bundle_sink=sink, _compact=True, _ordered_sgp4=True)
        timings["orbit_trace_validation_s"] = perf_counter() - start
        return sink[0]
