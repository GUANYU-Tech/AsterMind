"""Satellite power supply, device ratings and optional per-terminal overrides."""
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, model_validator

from astermind.common.contracts import Contract

Power = Annotated[FiniteFloat, Field(ge=0, le=1e9)]
Efficiency = Annotated[FiniteFloat, Field(gt=0, le=1)]
Fraction = Annotated[FiniteFloat, Field(ge=0, le=1)]
Normal = Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z", "tracking"]


class TerminalPower(Contract):
    idle_w: Power
    active_w: Power

    @model_validator(mode="after")
    def bounds(self):
        if self.active_w < self.idle_w:
            raise ValueError("Active terminal power must cover idle power")
        return self


class SatelliteEnergy(Contract):
    capacity_wh: Annotated[FiniteFloat, Field(ge=0, le=1e12)] | None = None
    area_m2: Power | None = None
    terminals: dict[str, TerminalPower] = Field(default_factory=dict)
    presets: dict[str, str] = Field(default_factory=dict)
    normal: Normal = "-Z"
    solar_efficiency: Efficiency = .22
    initial_soc: Fraction = .8
    reserve_soc: Fraction = .6
    pv_efficiency: Efficiency = .92
    load_efficiency: Efficiency = .924
    charge_efficiency: Efficiency = .95
    discharge_efficiency: Efficiency = .95
    platform_w: Power = 105
    host_per_gpu_w: Power | None = None  # Legacy explicit override for saved API requests.
    laser_idle_w: Power = 15
    laser_active_w: Power = 70
    rf_idle_w: Power = 4
    rf_active_w: Power = 14

    @model_validator(mode="after")
    def bounds(self):
        if self.laser_active_w < self.laser_idle_w or self.rf_active_w < self.rf_idle_w:
            raise ValueError("Active terminal power must cover idle power")
        return self

    def check_charge(self):
        if self.initial_soc < self.reserve_soc:
            raise ValueError("Initial SOC must be at least the reserve SOC")

    def host_w(self, devices):
        """Only estimate host components that do not have a separate power figure."""
        cards = sum(d.kind == "gpu" for d in devices)
        if self.host_per_gpu_w is not None:
            return self.host_per_gpu_w * cards
        explicit = {d.kind for d in devices if d.electrical_power_w is not None}
        watts = HOST_AUX_PER_GPU_W
        if "storage" in explicit:
            watts -= HOST_STORAGE_PER_GPU_W
        if "switch" in explicit:
            watts -= HOST_SWITCH_PER_GPU_W
        if not any(d.kind == "cpu" for d in devices):
            watts += HOST_CPU_PER_GPU_W
        return watts * cards


# Sizing assumptions in watts. Presets are editor metadata, never simulator inputs.
RATINGS = {"gpu": 350, "cpu": 200, "epyc-9654": 360, "xeon-8480": 350, "a64fx": 200,
           "h200-sxm": 700, "rtx-5090": 575, "mtt-s80": 255, "metax-c500": 350,
           "a100": 400, "nvidia_a800": 400, "nvidia_h200": 700, "metax_c500": 350}


# Eight-card reference node. An installed CPU is already metered by its own events.
HOST_STORAGE_PER_GPU_W = 100 / 8  # NIC/SSD estimate
HOST_SWITCH_PER_GPU_W = 300 / 8
HOST_AUX_PER_GPU_W = 30 / 8 + HOST_STORAGE_PER_GPU_W + HOST_SWITCH_PER_GPU_W
HOST_CPU_PER_GPU_W = 200 / 8
