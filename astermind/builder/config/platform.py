"""Spacecraft assemblies. Body axes and mount offsets use a right-handed body frame."""
from collections import Counter
from math import isclose
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, TypeAdapter, model_validator

from astermind.common.contracts import Contract, Identifier
from .deployment import FastRoofline
from .energy import RATINGS, SatelliteEnergy

Vector = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
Angle = Annotated[FiniteFloat, Field(ge=0, le=180)]
Positive = Annotated[FiniteFloat, Field(gt=0)]
Nonnegative = Annotated[FiniteFloat, Field(ge=0)]


class Mount(Contract):
    position_m: Vector = (0, 0, 0)
    axis: Vector = (1, 0, 0)

    @model_validator(mode="after")
    def valid_axis(self):
        if not 0.999999 <= sum(x*x for x in self.axis) <= 1.000001:
            raise ValueError("mount axis must be a unit vector")
        return self


class Device(Contract):
    id: Identifier
    electrical_power_w: Nonnegative | None = None
    heat_w: Nonnegative | None = None

    def power_levels(self, supply: SatelliteEnergy) -> tuple[float, float]:
        """Return idle and full electrical load in W. Heat is not another load."""
        watts = self.electrical_power_w or 0.
        return watts, watts

    @model_validator(mode="before")
    @classmethod
    def read_legacy_device(cls, value):
        # Prior assembly files may contain several loads. Only retain an unambiguous value.
        if not isinstance(value, dict) or not {"modes", "peak_fp32_tflops", "capacity_gb"}.intersection(value):
            return value
        fields = dict(value)
        modes = fields.pop("modes", ())
        if not isinstance(modes, (list, tuple)) or any(not isinstance(mode, dict) for mode in modes):
            raise ValueError("invalid legacy device loads")
        for key in ("electrical_power_w", "heat_w"):
            if key not in fields and modes:
                first = modes[0].get(key)
                if all(mode.get(key) == first for mode in modes):
                    fields[key] = first
        if cls in (GPU, CPU):
            fields.pop("peak_fp32_tflops", None)
        if cls is Storage:
            fields.pop("capacity_gb", None)
        return fields


class ComputeDevice(Device):
    """Processor installed on a satellite."""

    effective_gops: Annotated[FiniteFloat, Field(ge=1e-6, le=1e9)] = 10
    idle_power_w: Nonnegative | None = None

    def power_levels(self, supply):
        hardware = getattr(self, "hardware_id", None)
        active = self.electrical_power_w
        if active is None:
            active = RATINGS.get(supply.presets.get(self.id, hardware), RATINGS[self.kind])
        idle = self.idle_power_w
        if idle is None:
            idle = (72. if hardware == "nvidia_h200" else 54.) if self.kind == "gpu" else 0.
            idle = min(idle, active)
        if idle > active:
            raise ValueError(f"{self.id}: idle power exceeds active power")
        return idle, active


class CPU(ComputeDevice):
    kind: Literal["cpu"] = "cpu"


class GPU(ComputeDevice):
    kind: Literal["gpu"] = "gpu"
    # The same hardware profile supplies compute throughput and memory to the Cell.
    hardware_id: Identifier | None = None
    fast_roofline: FastRoofline | None = None
    qwen_max_batch_size: Annotated[int, Field(strict=True, ge=1, le=4)] = 1
    qwen_batch_wait_s: Annotated[FiniteFloat, Field(ge=0)] = 0.05


class ImagingSensor(Device):
    mount: Mount = Mount(axis=(0, 0, 1))
    capture_extra_w: Nonnegative = 0
    capture_duration_s: Nonnegative = 0

    @model_validator(mode="after")
    def check_capture_load(self):
        if self.capture_extra_w and not self.capture_duration_s:
            raise ValueError("capture_extra_w requires a positive capture_duration_s")
        return self

    def power_levels(self, supply):
        idle = self.electrical_power_w or 0.
        return idle, idle + self.capture_extra_w


class OpticalCamera(ImagingSensor):
    kind: Literal["camera"] = "camera"
    half_fov_deg: Annotated[FiniteFloat, Field(gt=0, lt=90)] = 4
    pixels: Annotated[int, Field(strict=True, ge=2, le=8192, multiple_of=2)] = 1024
    bands: Annotated[int, Field(strict=True, ge=1, le=256)] = 1
    bits_per_sample: Annotated[int, Field(strict=True, ge=1, le=64)] = 8
    gimbal: "AzElGimbal | None" = None

    @property
    def raw_image_bytes(self) -> int:
        return (self.pixels ** 2 * self.bands * self.bits_per_sample + 7) // 8

    @model_validator(mode="after")
    def orient_camera_gimbal(self):
        if self.gimbal:
            object.__setattr__(self, "gimbal", self.gimbal.on_mount(self.mount))
        return self


class SARImager(ImagingSensor):
    kind: Literal["sar"] = "sar"


class CommTerminal(Device):
    mount: Mount = Mount()
    capture_deg: Angle = 10
    track_deg: Angle = 10
    max_track_deg_s: Positive = 30

    def power_levels(self, supply):
        terminal = supply.terminals.get(self.id)
        if terminal:
            return terminal.idle_w, terminal.active_w
        active = self.electrical_power_w
        if active is None:
            active = getattr(supply, self.kind + "_active_w")
        return min(getattr(supply, self.kind + "_idle_w"), active), active

    @model_validator(mode="after")
    def capture_within_tracking(self):
        if self.capture_deg is not None and self.track_deg is not None and self.capture_deg > self.track_deg:
            raise ValueError("capture cone must fit inside tracking cone")
        return self


class AzElGimbal(Contract):
    """Mount.axis is azimuth zero. Positive azimuth turns about elevation_pole_body."""

    elevation_pole_body: Vector | None = None
    azimuth_deg: tuple[FiniteFloat | None, FiniteFloat | None] | None = None
    elevation_deg: tuple[FiniteFloat | None, FiniteFloat | None] | None = None
    azimuth_rate_deg_s: Positive | None = None
    elevation_rate_deg_s: Positive | None = None
    # None starts a dedicated Grid head prepointed to its first reachable command.
    initial_az_el_deg: tuple[FiniteFloat | None, FiniteFloat | None] | None = None

    @property
    def travel(self):
        def bounds(limits, extent):
            lo, hi = limits or (None, None)
            return -extent if lo is None else lo, extent if hi is None else hi
        return bounds(self.azimuth_deg, 180.), bounds(self.elevation_deg, 90.)

    def on_mount(self, mount):
        pole = self.elevation_pole_body
        axis = mount.axis
        if pole is not None:
            if abs(sum(a*b for a,b in zip(axis,pole))) > 1e-6:
                raise ValueError("azimuth zero must be perpendicular to the gimbal elevation pole")
            return self
        ref = (0.,0.,-1.) if abs(axis[2])<.99 else (0.,1.,0.)
        dot = sum(a*b for a,b in zip(ref,axis))
        pole = tuple(a-dot*b for a,b in zip(ref,axis))
        norm = sum(a*a for a in pole)**.5
        return self.model_copy(update={"elevation_pole_body": tuple(a/norm for a in pole)})

    @property
    def continuous_azimuth(self):
        return self.azimuth_deg in (None, (None, None))

    @property
    def rates(self):
        return (self.azimuth_rate_deg_s or float("inf"), self.elevation_rate_deg_s or float("inf"))

    @model_validator(mode="after")
    def valid_travel(self):
        for (lo, hi), limit in zip(self.travel, (180,90)):
            if not -limit <= lo < hi <= limit:
                raise ValueError("invalid signed gimbal travel limits")
        if self.elevation_pole_body is not None and not isclose(sum(x*x for x in self.elevation_pole_body), 1., abs_tol=1e-6):
            raise ValueError("gimbal elevation pole must be a unit vector")
        if self.initial_az_el_deg is not None and not all(
            value is None or lo <= value <= hi for value, (lo, hi) in zip(self.initial_az_el_deg, self.travel)
        ):
            raise ValueError("initial gimbal angles exceed mechanical travel")
        return self


# Published mechanical field of regard only. Rate and pointing budgets belong to the scenario.
# https://mynaric.com/products/space/condor-mk3/
CONDOR_MK3_FIELD_OF_REGARD = {"azimuth_deg": (-175., 175.), "elevation_deg": (-60., 85.)}


class FinePointing(Contract):
    """Deterministic per-end angular error bounds, all in microradians."""

    coarse_error_urad: Nonnegative = 0
    acquisition_half_angle_urad: Positive | None = None
    correction_range_urad: Nonnegative = 0
    residual_error_urad: Nonnegative = 0
    allowed_error_urad: Positive | None = None


class LaserTerminal(CommTerminal):
    """A Grid assignment reserves this terminal for one neighbor direction."""

    kind: Literal["laser"] = "laser"
    capture_deg: Angle | None = None
    track_deg: Angle | None = None
    max_track_deg_s: Positive | None = None
    grid_port: Literal["forward", "aft", "right", "left"] | None = None
    gimbal: AzElGimbal | None = None
    fine_pointing: FinePointing | None = None

    @model_validator(mode="before")
    @classmethod
    def pointing_defaults(cls, value):
        if not isinstance(value, dict):
            return value
        fields = dict(value)
        cone = {"capture_deg": 10, "track_deg": 10, "max_track_deg_s": 30}
        if (fields.get("gimbal") is None and fields.get("fine_pointing") is None and
                any(fields.get(key) is not None for key in cone)):
            for key, default in cone.items():
                if fields.get(key) is None:
                    fields[key] = default
        else:
            fields["gimbal"] = fields.get("gimbal") or {}
            fields["fine_pointing"] = fields.get("fine_pointing") or {}
        return fields

    @model_validator(mode="after")
    def valid_pointing_stages(self):
        if self.gimbal:
            object.__setattr__(self, "gimbal", self.gimbal.on_mount(self.mount))
        return self


class RFTerminal(CommTerminal):
    kind: Literal["rf"] = "rf"


class GenericTerminal(Device):
    """Network endpoint from a scene with unspecified medium and mounting."""

    kind: Literal["terminal"] = "terminal"


class Storage(Device):
    kind: Literal["storage"] = "storage"
    capacity_bytes: Annotated[int, Field(strict=True, gt=0, le=2**53-1)] = 2**30
    block_size_bytes: Annotated[int, Field(strict=True, gt=0, le=2**53-1)] = 2**20
    eviction_policy: Literal["lru"] = "lru"

    @model_validator(mode="after")
    def fits_block(self):
        if self.block_size_bytes > self.capacity_bytes:
            raise ValueError("storage capacity must fit at least one block")
        return self


class NetworkSwitch(Device):
    kind: Literal["switch"] = "switch"


InstalledDevice = Annotated[
    CPU | GPU | OpticalCamera | SARImager | LaserTerminal | RFTerminal | GenericTerminal | Storage | NetworkSwitch,
    Field(discriminator="kind"),
]


class AttitudeSample(Contract):
    """Active body-to-local-orbit rotation (+X along track, +Z nadir)."""
    time_s: Nonnegative
    quaternion_xyzw: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]

    @model_validator(mode="after")
    def unit_rotation(self):
        if abs(sum(x*x for x in self.quaternion_xyzw)-1.) > 1e-6:
            raise ValueError("attitude quaternion must be normalized")
        return self


class Attitude(Contract):
    mode: Literal["nadir", "free", "sequence"] = "nadir"
    samples: tuple[AttitudeSample, ...] = ()
    # Intrinsic yaw, pitch, roll relative to initial along-track, -normal, nadir.
    yaw_pitch_roll_deg: Vector = (0, 0, 0)
    omega_body_deg_s: Vector = (0, 0, 0)
    principal_inertia_kg_m2: tuple[Positive, Positive, Positive] = (12, 10, 8)

    @model_validator(mode="after")
    def validate_dynamics(self):
        if self.mode == "sequence":
            times = [s.time_s for s in self.samples]
            if (len(times)<2 or times[0]!=0 or any(b<=a for a,b in zip(times,times[1:]))
                    or any(self.omega_body_deg_s) or any(self.yaw_pitch_roll_deg)):
                raise ValueError("attitude sequence needs increasing timestamps starting at zero and no initial offset or rate")
        elif self.samples:
            raise ValueError("time-tagged attitude samples require sequence mode")
        if self.mode == "nadir" and any(self.omega_body_deg_s):
            raise ValueError("prescribed nadir mode cannot specify a free angular rate")
        if 2 * max(self.principal_inertia_kg_m2) > sum(self.principal_inertia_kg_m2):
            raise ValueError("principal moments must satisfy the triangle inequality")
        return self


class Satellite(Contract):
    id: Identifier
    ecef_position_km: Vector | None = None
    kind: Literal["custom"] = "custom"
    attitude: Attitude = Attitude()
    energy: SatelliteEnergy = Field(default_factory=SatelliteEnergy)
    body_radius_m: Annotated[FiniteFloat, Field(ge=0)] = 0
    devices: tuple[InstalledDevice, ...] = ()

    def power_loads(self):
        """Constant loads, per-port active increments and installed power budget in W."""
        base = Counter(platform=self.energy.platform_w)
        host = self.energy.host_w(self.devices)
        if host:
            base["host"] = host
        ports = {"laser": [], "rf": []}
        budget = sum(base.values())
        for device in self.devices:
            idle, active = device.power_levels(self.energy)
            budget += active
            key = device.kind + "_idle" if isinstance(device, ComputeDevice) else device.kind
            base[key] += idle
            if isinstance(device, CommTerminal):
                ports[device.kind].append(active - idle)
        return base, ports, budget

    @model_validator(mode="after")
    def validate_installation(self):
        self.energy.check_charge()
        if len({dev.id for dev in self.devices}) != len(self.devices):
            raise ValueError("device IDs must be unique on their satellite")
        for dev in self.devices:
            if isinstance(dev, (ImagingSensor, CommTerminal)) and (
                sum(v*v for v in dev.mount.position_m) + 1e-10 < self.body_radius_m**2
            ):
                raise ValueError(f"{dev.id}: aperture lies inside the spacecraft body")
        return self


def _laser(identity, axis, grid_port=None, lateral=0.):
    offset = tuple(.6 * x for x in axis)
    return LaserTerminal(id=identity, grid_port=grid_port,
                         mount=Mount(axis=axis, position_m=(offset[0] + lateral, *offset[1:])))


ACCESS_LASER = _laser("ACCESS-1", (0, 0, 1))
BACKBONE_LASERS = (
    _laser("GRID-F", (1, 0, 0), "forward"), _laser("GRID-A", (-1, 0, 0), "aft"),
    _laser("GRID-R", (0, 1, 0), "right"), _laser("GRID-L", (0, -1, 0), "left"),
    _laser("ACCESS-1", (0, 0, 1), lateral=.1), _laser("ACCESS-2", (0, 0, 1), lateral=-.1),
)


class ComputeSatellite(Satellite):
    kind: Literal["compute"] = "compute"
    devices: tuple[InstalledDevice, ...] = (GPU(id="gpu-1"), ACCESS_LASER)


class CommunicationSatellite(Satellite):
    kind: Literal["communication"] = "communication"
    devices: tuple[InstalledDevice, ...] = (*BACKBONE_LASERS, RFTerminal(id="rf-1"))


class RemoteSensingSatellite(Satellite):
    kind: Literal["remote_sensing"] = "remote_sensing"
    devices: tuple[InstalledDevice, ...] = (OpticalCamera(id="camera-1"), Storage(id="storage-1"), ACCESS_LASER)


Platform = Annotated[Satellite | ComputeSatellite | CommunicationSatellite | RemoteSensingSatellite,
                     Field(discriminator="kind")]
platform_adapter = TypeAdapter(Platform)


def read_platform(value):
    if isinstance(value, dict) and "kind" not in value:
        value = {"kind": "custom", **value}
    return platform_adapter.validate_python(value)
