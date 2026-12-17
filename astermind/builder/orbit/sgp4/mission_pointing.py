"""Offline PAT for sample-held orbit windows and continuous terminal motion."""

import math
import numpy as np

from astermind.engine.state.pointing import PointingModel


def _model(state):
    model = object.__new__(PointingModel)
    model.__dict__.update(state)
    model._install_caches(model.earth.times)
    return model


def build_body_samples(job):
    state, nodes, path, sample_times = job
    model = _model(state)
    data = np.load(path, mmap_mode="r+")
    for node, index in nodes:
        pos, frames = model._body_frames(node, sample_times)
        data[index, :, 0] = pos
        data[index, :, 1:] = frames


def _full_window(model, edge, windows, times):
    probes, crossings, ticks = {}, set(), set()
    for window in windows:
        low, high = float(window["start_s"]), float(window["end_s"])
        if not model.sample_hold:
            crossings.update(model.changes(edge, low, high, samples=probes))
        ticks.add(low)
        ticks.update(times[times.searchsorted(low):times.searchsorted(high)])
    ticks.update(crossings)
    missing = sorted(ticks - probes.keys())
    if missing:
        probes.update(zip(missing, model.probe_options(edge, missing)))
    return sorted(crossings), {t: probes[t] for t in ticks}, None


def _screened(model, edge, windows, times, positions, limits, counts):
    # Only use the fast path for uniform, aligned, non-overlapping orbit windows.
    # Fractional windows, uncertain BER thresholds and custom budgets use the reference path.
    spans = []
    for window in windows:
        bounds = (window["start_s"], window["end_s"])
        lo, hi = times.searchsorted(bounds)
        if (hi >= len(times) or lo >= hi or times[lo] != bounds[0] or times[hi] != bounds[1]
                or (spans and lo < spans[-1][1])):
            return None
        spans.append((lo, hi))
    a, b = edge["endpoint_a"], edge["endpoint_b"]
    distance = np.linalg.norm(positions[a] - positions[b], axis=1)
    maximum, bracket = limits
    reasons = np.zeros(len(times) - 1, dtype=np.int8)
    # Codes: outside geometry, needs PAT, out of equipment range, nominal BER infeasible.
    for lo, hi in spans:
        d = distance[lo:hi]
        code = reasons[lo:hi]
        code[:] = 1
        if bracket is not None:
            lower, upper = bracket
            if np.any(d <= 0) or (math.isfinite(upper) and np.any((d >= lower-1e-8) & (d <= upper+1e-8))):
                return None
            code[d >= upper] = 3
        if maximum is not None:
            if np.any(np.abs(d - maximum) < 1e-8):
                return None
            code[d > maximum] = 2

    breaks = np.r_[0, np.flatnonzero(reasons[1:] != reasons[:-1]) + 1, len(reasons)]
    rows, crossings = [], set()
    labels = ("geometry_blocked", None, "out_of_range", "link_budget_infeasible")
    window_index = 0
    viable = 0
    for start, stop in zip(breaks, breaks[1:]):
        reason = labels[reasons[start]]
        if reason is not None:
            rows.append((times[start], reason, None, None))
            continue
        while start < stop:
            while spans[window_index][1] <= start:
                window_index += 1
            wlo, whi = spans[window_index]
            end = min(stop, whi)
            viable += end - start
            low, high = times[start], times[end]
            probes = {}
            ticks = set(times[start:end])
            if not model.sample_hold:
                # Preserve the exact original refinement brackets on both sides of a
                # range transition, even if attitude and orbit use different clocks.
                left, right = times[wlo], times[whi]
                if low > left or high < right:
                    grid = model.probe_times(edge, left, right)
                    left = grid[max(0, grid.searchsorted(low) - 1)]
                    right = grid[grid.searchsorted(high)]
                for at in model.changes(edge, left, right, samples=probes):
                    if low <= at <= high:
                        crossings.add(at)
                        if at < high:
                            ticks.add(at)
            missing = sorted(ticks - probes.keys())
            if missing:
                probes.update(zip(missing, model.probe_options(edge, missing)))
            for t in sorted(ticks):
                capture, track, why = probes[t]
                fields = (None if track else why, capture, track)
                if not rows or rows[-1][1:] != fields:
                    rows.append((t, *fields))
            start = end
    visible = sum(hi - lo for lo, hi in spans)
    counts["screened_links"] += 1
    counts["visible_link_intervals"] += int(visible)
    counts["range_or_budget_blocked_intervals"] += int(visible - viable)
    return sorted(crossings), {}, tuple(rows)


def pointing_partition(job):
    state, items, times, positions, limits, body = job
    model = _model(state)
    if body:
        path, indices, model.sample_times = body
        data = np.load(path, mmap_mode="r")
        def ports(node, kind):
            if node not in indices:
                return model._sampled_ports(node, kind)
            rows = data[indices[node]]
            return model._mounted_ports(node, kind, rows[:, 0], rows[:, 1:])
        model.sampled_ports = model._attitude_cache(ports, (0,))
    result = {}
    counts = dict(screened_links=0, visible_link_intervals=0, range_or_budget_blocked_intervals=0)
    for edge, windows in items:
        rule = limits.get(edge.get("profile_id", edge["kind"]))
        screened = None
        if rule is not None and not edge.get("topology_patch"):
            screened = _screened(model, edge, windows, times, positions, rule, counts)
        result[edge["link_id"]] = screened if screened is not None else _full_window(model, edge, windows, times)
    return result, counts
