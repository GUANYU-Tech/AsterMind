"""Incremental publication of an onboard attitude command to the physical network."""
from bisect import bisect_right
from collections import defaultdict
from copy import copy
from itertools import pairwise
from math import isfinite

import numpy as np


class PointingLinks:
    def __init__(self, net):
        self.edges = net.edges
        self.by_node = defaultdict(list)
        self.resources = defaultdict(list)
        self.competitors = defaultdict(list)
        self.finite_drive = set()
        self.shared_drive = set()
        self.variable_budget = set()
        self.static_boundaries = set(net.environment_times)
        self.static_boundaries.update(t for profile in net.spec.link_profiles.values()
                                      for t, _ in profile.capacity_schedule if net.start_s < t < net.end_s)
        model = net.pointing
        for edge in self.edges:
            for window in net.windows.get((edge["endpoint_a"], edge["endpoint_b"]), ()):
                self.static_boundaries.update(t for t in (window["start_s"], window["end_s"])
                                              if net.start_s < t < net.end_s)
            link = edge["link_id"]
            kind = "rf" if edge["kind"] == "sgl" else "laser"
            for node, role in zip((edge["endpoint_a"], edge["endpoint_b"]), edge.get("grid_ports", (None, None))):
                self.by_node[node].append(edge)
                pool = net._terminal_pool(node, edge["kind"])
                self.resources[node, "pool", pool].append(link)
                for dev in model.terminals(node, kind):
                    if dev is None or not model.port_matches(node, dev, role):
                        continue
                    self.resources[node, "device", dev.id].append(link)
                    drive = getattr(dev, "gimbal", None)
                    if drive is None:
                        continue
                    if any(map(isfinite, drive.rates)):
                        self.finite_drive.add(link)
                    if (node, dev.id) in model.shared_drives:
                        self.shared_drive.add(link)
                    if (not drive.continuous_azimuth or drive.elevation_deg is not None
                            or link in self.finite_drive):
                        self.variable_budget.add(link)
        for key, links in self.resources.items():
            node, kind, name = key
            if kind == "pool" and name != "sgl":
                capacity = getattr(net.nodes[node], name + "_terminals")
                if len(links) <= capacity:
                    continue
                if (net.spec.relay_access_pairs is not None and name == "isl" and node in model.platforms
                        and len(model.terminals(node, "laser")) <= capacity):
                    # Named devices already enforce this quota. An access head
                    # cannot contend with a reserved Grid head on the same relay.
                    continue
            if len(links) > 1:
                for link in links:
                    self.competitors[link].append(key)

    def component(self, changed):
        result, seen = set(changed), set()
        pending = list(result)
        while pending:
            for key in self.competitors[pending.pop()]:
                if key not in seen:
                    seen.add(key)
                    for link in self.resources[key]:
                        if link not in result:
                            result.add(link)
                            pending.append(link)
        return result


def install_sequence(net, node, attitude, now):
    model = net.pointing
    index = getattr(net, "_pointing_links", None)
    if index is None or index.edges is not net.edges:
        index = net._pointing_links = PointingLinks(net)
    span = model.motion_span(node, attitude, now)
    allocation, budgets, probes = set(), set(), {}
    ports = {}
    if span:
        start, stop = span
        command = model.sequence_samples(attitude)
        for edge in index.by_node[node]:
            link = edge["link_id"]
            # A finite drive can retain a different mechanical angle after the bus returns to nadir.
            end = net.end_s if link in index.finite_drive else stop
            windows = net.windows.get((edge["endpoint_a"], edge["endpoint_b"]), ())
            visibility_end = end
            if model.sample_hold:
                i = bisect_right(model.sample_times, end)
                visibility_end = model.sample_times[i] if i < len(model.sample_times) else net.end_s
            windows = [w for w in windows if w["start_s"] < visibility_end and w["end_s"] > start]
            if not windows:
                continue
            if link in index.shared_drive:
                allocation.add(link)
                continue
            profile = net.spec.link_profiles[edge.get("profile_id", edge["kind"])]
            if net.spec.dynamic_islsim_pointing_loss and profile.capacity_model == "islsim" and link in index.variable_budget:
                budgets.add(link)
            if model.sample_hold:
                times = model.sample_times[(model.sample_times >= start) & (model.sample_times <= end)]
            else:
                extra = [t for w in windows for t in (w["start_s"], w["end_s"]) if start < t < end]
                a, b = bisect_right(net.frame_times, start), bisect_right(net.frame_times, end)
                times = np.unique(np.r_[model.probe_times(edge, start, end), extra, net.frame_times[a:b],
                                        command[(command > start) & (command < end)]])
            if len(times):
                probes[link] = edge, times, model.probe_options(edge, times, ports)
    model.set_sequence(node, attitude)
    for link, (edge, times, before) in probes.items():
        after = model.probe_options(edge, times, ports)
        # A crossing on either trajectory needs the original microsecond root finder:
        # equal sampled masks alone do not prove equal loss/reacquisition times.
        if before != after or (not model.sample_hold and any(row != before[0] for row in before)):
            allocation.add(link)
    return allocation, budgets, len(probes) + len(index.shared_drive.intersection(allocation))


def _allocation_signature(row):
    return (row["state"], row.get("reason"), row.get("setup_start_s"), row.get("ready_s"),
            tuple(row.get("terminal_pair") or ()))


def _signature(row):
    # Attitude changes the transmit residual. These physical outputs also distinguish
    # budget sample boundaries; provenance lists deserialize as JSON arrays on replay.
    budgets = {node: tuple(b.get(k) for k in ("terminal_residual_urad", "pointing_error_rad", "snr_db",
                           "received_power_w", "bandwidth_bps", "uncapped_bandwidth_bps"))
               for node, b in row.get("pointing_budgets", {}).items()}
    return _allocation_signature(row), budgets, row.get("constant_residuals")


def _transitions(rows):
    previous = None
    for row in rows:
        value = _signature(row)
        if value != previous:
            yield row["time_s"], value
            previous = value


def publish(net, allocation, budgets, now):
    net.pointing_repair_counts = dict(allocation_links=0, reused_eligibility=0, skipped_blocked=0)
    if not (allocation or budgets):
        return set()
    affected = net._pointing_links.component(allocation)
    patch = copy(net)
    # Permanently blocked rivals never enter the allocator. Preserve their
    # decision ticks (capture follow-ups can fall on another link's event).
    idle_ticks, reusable = set(), set()
    component_size = len(affected)
    if not net.pointing.shared_drives:
        times = net.pointing.times
        index = bisect_right(times, now)
        off_grid = not net.pointing.sample_hold and index > 0 and times[index-1] != now
        next_probe = times[index] if index < len(times) else net.end_s
        for link in affected - allocation:
            saved = net.eligibility.get(link)
            if not saved or saved[0][0] > now:
                continue
            # At a fractional command inside a crossing bracket, get the exact
            # predicate at that boundary (including a change of rejection reason).
            if off_grid and (crossings := net.pat_crossings.get(link)):
                j = bisect_right(crossings, now)
                if j < len(crossings) and crossings[j] <= next_probe:
                    continue
            reusable.add(link)
            i = bisect_right(saved, now, key=lambda row: row[0]) - 1
            if any(row[1] is None for row in saved[i:]):
                continue
            edge = net.edge_by_id[link]
            profile = net.spec.link_profiles[edge.get("profile_id", edge["kind"])]
            # A capacity change refreshes ranking weights even for a blocked edge.
            if not net._capacity_changes(edge, profile, now):
                affected.remove(link)
                idle_ticks.update(row[0] for row in saved[i+1:])
    patch.edges = [net.edge_by_id[k] for k in sorted(affected)]
    patch.link_frames = {k: net.link_frames[k] for k in affected}
    if affected:
        patch.events = [e for e in net.events if e["link_id"] in affected]
        patch._compile(from_s=now, reuse_crossings=affected - allocation,
                       cached_eligibility=reusable, decision_ticks=idle_ticks)
        net.pat_crossings = {**net.pat_crossings, **patch.pat_crossings}
        net.eligibility = {**net.eligibility, **patch.eligibility}
        net.pointing_repair_counts.update(allocation_links=len(affected),
                                          reused_eligibility=patch.reused_eligibility_count,
                                          skipped_blocked=component_size-len(affected))
    for link in budgets - affected:
        edge = net.edge_by_id[link]
        history = net.link_frames[link]
        i = bisect_right(net.link_times[link], now) - 1
        if i < 0 or now >= net.end_s:
            continue
        past = [dict(row) for row in history if row["time_s"] < now]
        boundaries = set(net.pat_crossings.get(link, ()))
        profile = net.spec.link_profiles[edge.get("profile_id", edge["kind"])]
        boundaries.update(t for t, _ in profile.capacity_schedule)
        future = [dict(history[i], time_s=now)]
        for row in history[i+1:]:
            if row["time_s"] in boundaries or _allocation_signature(row) != _allocation_signature(future[-1]):
                future.append(dict(row))
        for row in future:
            row.pop("pointing_budgets", None)
            row.pop("constant_residuals", None)
        rows = net._pointing_budget_history(edge, past + future, now, {})
        for row, following in pairwise(rows):
            row["end_s"] = following["time_s"]
        rows[-1]["end_s"] = net.end_s
        patch.link_frames[link] = rows
    changed = {k for k, rows in patch.link_frames.items()
               if rows is not net.link_frames[k] and list(_transitions(rows)) != list(_transitions(net.link_frames[k]))}
    if not changed:
        return changed
    updates = {k: patch.link_frames[k] for k in changed}
    net.link_frames = {**net.link_frames, **updates}
    net.link_times = {**net.link_times, **{k: [r["time_s"] for r in rows] for k, rows in updates.items()}}
    replaced = changed & affected
    if replaced:
        net.events = sorted([e for e in net.events if e["link_id"] not in replaced] +
                            [e for e in patch.events if e["link_id"] in replaced],
                            key=lambda e: (e["time_s"], e["link_id"]))
        usage = dict(net.allocation_checks["max_pool_usage"])
        for key, count in patch.allocation_checks["max_pool_usage"].items():
            usage[key] = max(usage.get(key, 0), count)
        net.allocation_checks = {**net.allocation_checks, "max_pool_usage": usage}
    boundaries = sorted({*net._pointing_links.static_boundaries, *net.fault_boundaries,
                         *(t for t in net.frame_times if t <= now),
                         *(t for times in net.link_times.values() for t in times)})
    net.frame_times = boundaries[:-1]
    net.frames = [{"time_s": a, "end_s": b} for a, b in pairwise(boundaries)]
    net.revision += 1
    return changed
