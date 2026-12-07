from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Annotated, Literal
from pydantic import BeforeValidator, Field, PrivateAttr, model_validator
from astermind.common.contracts import Contract, Identifier, Nanoseconds, Bandwidth
from .platform import GPU, GenericTerminal, NetworkSwitch, Platform, Satellite, read_platform


class Cell(Contract):
    id: Identifier
    satellites: tuple[Identifier, ...]


class NetworkEndpoint(Contract):
    """Routing capabilities and global link key for an installed device."""

    id: Identifier
    satellite: Identifier
    kind: Literal["gpu", "switch", "terminal"]
    device_id: Identifier | None = None  # local installed ID when explicitly bound
    capacity_gbps: Bandwidth | None = None
    external_access: Annotated[bool, Field(strict=True)] = False
    max_external_links: Annotated[int, Field(strict=True, ge=0)] = 1

    @model_validator(mode="after")
    def validate_device(self):
        if self.kind == "gpu" and self.capacity_gbps is not None:
            raise ValueError(
                "GPU access bandwidth belongs on links, not a forwarding gate"
            )
        if self.kind != "terminal" and self.external_access:
            raise ValueError("external_access is a terminal capability")
        return self


# Historical Python imports and pickles used this name for a network endpoint.
Device = NetworkEndpoint
_ENDPOINT_KINDS = {"gpu": "gpu", "switch": "switch", "laser": "terminal",
                   "rf": "terminal", "terminal": "terminal"}
_LEGACY_HARDWARE = {"gpu": GPU, "switch": NetworkSwitch, "terminal": GenericTerminal}


class AvailabilityWindow(Contract):
    start_ns: Nanoseconds
    end_ns: Nanoseconds

    @model_validator(mode="after")
    def validate_window(self):
        if self.end_ns <= self.start_ns:
            raise ValueError("availability window must have start < end")
        return self


class OSReferenceLayout(Contract):
    """Explicit Walker reference relationships, not inferred orbital geometry."""

    plane_by_node: dict[Identifier, Annotated[int, Field(strict=True, ge=0)]]
    same_plane_neighbor_pairs: tuple[tuple[Identifier, Identifier], ...] = ()
    adjacent_plane_pairs: tuple[tuple[int, int], ...] = ()

    @model_validator(mode="after")
    def validate_pairs(self):
        for a, b in self.same_plane_neighbor_pairs:
            if a >= b or a not in self.plane_by_node or b not in self.plane_by_node:
                raise ValueError("O-S neighbor pairs need known IDs in canonical order")
            if self.plane_by_node[a] != self.plane_by_node[b]:
                raise ValueError("same-plane pair must be in the same plane")
        for a, b in self.adjacent_plane_pairs:
            if (
                a >= b
                or a not in self.plane_by_node.values()
                or b not in self.plane_by_node.values()
            ):
                raise ValueError(
                    "adjacent planes need known plane IDs in canonical order"
                )
        return self


class LinkPolicyConfig(Contract):
    mode: Literal["simple_keep", "os_reference"] = "simple_keep"
    check_interval_ns: Annotated[int, Field(strict=True, gt=0, le=2**64 - 1)]
    initial_acquisition_ns: Nanoseconds
    reacquisition_ns: Nanoseconds
    os_terminal_count: Annotated[int, Field(strict=True, gt=0)] = 4
    os_layout: OSReferenceLayout | None = None

    @model_validator(mode="after")
    def validate_layout_mode(self):
        if self.os_layout is not None and self.mode != "os_reference":
            raise ValueError("os_layout requires os_reference mode")
        return self


class Link(Contract):
    id: Identifier
    source: Identifier
    target: Identifier
    bandwidth_gbps: Bandwidth
    latency_ns: Nanoseconds = 0
    bidirectional: Annotated[bool, Field(strict=True)] = True
    enabled: Annotated[bool, Field(strict=True)] = True
    # None = always available; () = never available. Windows are [start, end).
    availability_windows: tuple[AvailabilityWindow, ...] | None = None
    distance_km: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    capacity_schedule_ns: tuple[
        tuple[Nanoseconds, Annotated[float, Field(ge=0, allow_inf_nan=False)]], ...
    ] = ()

    @model_validator(mode="after")
    def validate_windows(self):
        if any(
            a[0] >= b[0]
            for a, b in zip(self.capacity_schedule_ns, self.capacity_schedule_ns[1:])
        ):
            raise ValueError("capacity changes must have strictly increasing times")
        windows = self.availability_windows or ()
        if any(a.end_ns > b.start_ns for a, b in itertools.pairwise(windows)):
            raise ValueError("availability windows must be sorted and disjoint")
        return self


class Template(Contract):
    """Convenience generator over existing devices; never infers model groups."""

    id: Identifier
    kind: Literal["fc", "ring", "switch"]
    devices: tuple[Identifier, ...]
    switch: Identifier | None = None
    bandwidth_gbps: Bandwidth
    latency_ns: Nanoseconds = 0


class Scenario(Contract):
    schema_version: Literal[1] = 1
    cells: tuple[Cell, ...] = ()
    satellites: tuple[Annotated[Platform, BeforeValidator(read_platform)], ...]
    devices: tuple[NetworkEndpoint, ...] = ()  # v1 wire name for the routing view
    links: tuple[Link, ...] = ()
    templates: tuple[Template, ...] = ()
    link_policy: LinkPolicyConfig | None = None
    dynamic_external: bool = False
    _installed_gpu_models: dict[str, str] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def bind_network_endpoints(self):
        """Unify v1 flat endpoints and mounted hardware before topology compilation."""
        owners = {sat.id for sat in self.satellites}
        if len(owners) != len(self.satellites):
            raise ValueError("duplicate satellite ID")
        by_owner = defaultdict(dict)
        endpoint_ids = set()
        for endpoint in self.devices:
            if endpoint.satellite not in owners:
                raise ValueError(f"unknown satellite for device {endpoint.id}")
            if endpoint.id in endpoint_ids:
                raise ValueError(f"duplicate device ID: {endpoint.id}")
            endpoint_ids.add(endpoint.id)
            by_owner[endpoint.satellite][endpoint.id] = endpoint

        satellites, endpoints = [], list(self.devices)
        gpu_models = {}
        for sat in self.satellites:
            installed = {dev.id: dev for dev in sat.devices}
            declarations = by_owner[sat.id]
            legacy_ids = {key for key, ep in declarations.items() if ep.device_id is None}
            bound = set()
            for key, endpoint in declarations.items():
                short_id = key.removeprefix(f"{sat.id}/")
                # Two distinct historical keys such as "x" and "sat/x" must survive.
                local_id = short_id if short_id and short_id not in legacy_ids else key
                if endpoint.device_id is not None:
                    local_id = endpoint.device_id
                if local_id in bound:
                    raise ValueError(f"multiple endpoints for mounted device: {sat.id}/{local_id}")
                dev = installed.get(local_id)
                if dev is None:
                    if endpoint.device_id is not None:
                        raise ValueError(f"unknown mounted device: {sat.id}/{local_id}")
                    installed[local_id] = _LEGACY_HARDWARE[endpoint.kind](id=local_id)
                elif _ENDPOINT_KINDS.get(dev.kind) != endpoint.kind:
                    raise ValueError(f"inconsistent mounted device: {key}")
                if isinstance(dev, GPU) and dev.hardware_id:
                    gpu_models[key] = dev.hardware_id
                bound.add(local_id)
            for dev in sat.devices:
                kind = _ENDPOINT_KINDS.get(dev.kind)
                if kind is None or dev.id in bound:
                    continue
                key = f"{sat.id}/{dev.id}"
                if key in endpoint_ids:
                    raise ValueError(f"duplicate device ID: {key}")
                endpoint_ids.add(key)
                if isinstance(dev, GPU) and dev.hardware_id:
                    gpu_models[key] = dev.hardware_id
                endpoints.append(NetworkEndpoint(id=key, satellite=sat.id, kind=kind, device_id=dev.id,
                                                 external_access=kind == "terminal"))
            if len(installed) != len(sat.devices):
                sat = sat.model_copy(update={"devices": tuple(installed.values())})
            satellites.append(sat)
        object.__setattr__(self, "satellites", tuple(satellites))
        object.__setattr__(self, "devices", tuple(endpoints))
        self._installed_gpu_models = gpu_models
        return self

    def installed_gpu_model(self, endpoint_id):
        return self._installed_gpu_models.get(endpoint_id)

    @classmethod
    def load(cls, path: str | Path) -> Scenario:
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def with_device_endpoints(physical):
    """Supply the flat routing view to dictionary-based scenario consumers."""
    sats = physical.get("satellites", ())
    if not any(isinstance(s, Satellite) or isinstance(s, dict) and (s.get("kind") or s.get("devices"))
               for s in sats):
        return physical if "devices" in physical else {**physical, "devices": []}
    declared = physical.get("devices", ())
    view = Scenario(satellites=sats, devices=declared)
    added = view.devices[len(declared):]
    if not added and "devices" in physical:
        return physical
    return {**physical, "devices": [*declared, *(ep.model_dump(mode="json") for ep in added)]}

# Preserve public serialization identities across the file-only move.
Cell.__module__ = 'astermind.builder.models'
Satellite.__module__ = 'astermind.builder.models'
NetworkEndpoint.__module__ = 'astermind.builder.models'
AvailabilityWindow.__module__ = 'astermind.builder.models'
OSReferenceLayout.__module__ = 'astermind.builder.models'
LinkPolicyConfig.__module__ = 'astermind.builder.models'
Link.__module__ = 'astermind.builder.models'
Template.__module__ = 'astermind.builder.models'
Scenario.__module__ = 'astermind.builder.models'
