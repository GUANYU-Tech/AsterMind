"""Timed frame and pushbroom optical observations, independent of LLM placement."""

from typing import Annotated, Literal
from pydantic import Field, FiniteFloat, model_validator
from astermind.common.contracts import Contract, Identifier


class GroundTarget(Contract):
    name: Identifier
    lat_deg: Annotated[FiniteFloat, Field(ge=-90, le=90)]
    lon_deg: Annotated[FiniteFloat, Field(ge=-180, le=180)]


class GroundRegion(Contract):
    """A latitude/longitude rectangle. West > east crosses the antimeridian."""
    name: Identifier
    south_deg: Annotated[FiniteFloat, Field(ge=-90, le=90)]
    north_deg: Annotated[FiniteFloat, Field(ge=-90, le=90)]
    west_deg: Annotated[FiniteFloat, Field(ge=-180, le=180)]
    east_deg: Annotated[FiniteFloat, Field(ge=-180, le=180)]

    @model_validator(mode="after")
    def valid_extent(self):
        if self.south_deg >= self.north_deg or self.west_deg == self.east_deg or (self.west_deg, self.east_deg) == (180, -180):
            raise ValueError("region must have positive latitude and longitude extent")
        return self

    @property
    def longitude_span(self):
        return (self.east_deg - self.west_deg) % 360 or 360


class ObservationTask(Contract):
    id: Identifier
    satellite: Identifier
    camera: Identifier
    ground_station: Identifier
    source_terminal: Identifier | None = None
    receiving_terminal: Identifier | None = None
    start_s: Annotated[FiniteFloat, Field(ge=0)]
    end_s: Annotated[FiniteFloat, Field(gt=0)]


class PhotoCommand(Contract):
    id: Identifier
    ground_station: Identifier
    uplink_station: Identifier | None = None
    target: GroundTarget | None = None
    submitted_s: Annotated[FiniteFloat, Field(ge=0)] = 0
    capture_s: Annotated[FiniteFloat, Field(gt=0)]
    yaw_pitch_roll_deg: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    image_bytes: Annotated[int, Field(strict=True, gt=0, le=2**53-1)]
    processing: Literal["raw", "crop", "compress", "remote"] = "raw"
    processing_bytes_s: Annotated[FiniteFloat, Field(gt=0)] = 2_000_000
    command_bytes: Annotated[int, Field(strict=True, gt=0)] = 256
    slew_rate_deg_s: Annotated[FiniteFloat, Field(gt=0)] = 1
    settle_s: Annotated[FiniteFloat, Field(ge=0)] = 2

    @property
    def start_s(self):
        return self.submitted_s

    @model_validator(mode="after")
    def check_submission(self):
        if self.submitted_s > self.capture_s:
            raise ValueError("the request must be submitted by the capture time")
        return self


class PhotoRequest(PhotoCommand):
    """Unassigned request. Omitting latest_capture_s fixes the exposure time."""
    latest_capture_s: Annotated[FiniteFloat, Field(gt=0)] | None = None
    imaging_candidates: tuple[Identifier, ...] | None = None
    compute_candidates: tuple[Identifier, ...] | None = None

    @model_validator(mode="before")
    @classmethod
    def target_pointing(cls, value):
        if isinstance(value, dict) and value.get("target") is not None and "yaw_pitch_roll_deg" not in value:
            # The scheduler solves the actual command attitude for each candidate camera.
            return dict(value, yaw_pitch_roll_deg=(0, 0, 0))
        return value

    @model_validator(mode="after")
    def check_window(self):
        if self.latest_capture_s is not None and self.latest_capture_s < self.capture_s:
            raise ValueError("latest_capture_s precedes capture_s")
        if self.compute_candidates is not None and self.processing != "remote":
            raise ValueError("compute_candidates requires remote processing")
        return self


class FixedPhoto(PhotoCommand):
    """One instantaneous exposure at a scenario time, with body-to-orbit attitude."""
    mode: Literal["fixed_photo"] = "fixed_photo"
    satellite: Identifier
    camera: Identifier
    compute_satellite: Identifier | None = None
    source_terminal: Identifier | None = None
    receiving_terminal: Identifier | None = None

    @model_validator(mode="after")
    def check_times(self):
        if self.processing == "remote" and self.compute_satellite in (None, self.satellite):
            raise ValueError("remote processing requires another compute satellite")
        if self.processing != "remote" and self.compute_satellite is not None:
            raise ValueError("compute_satellite applies only to remote processing")
        return self


class Observation(ObservationTask):
    target: GroundTarget
    settle_s: Annotated[FiniteFloat, Field(ge=0)] = 2
    exposure_s: Annotated[FiniteFloat, Field(gt=0)] = 1
    gpu: Identifier | None = None
    processing_mpix_s: Annotated[FiniteFloat, Field(gt=0)] = 0.25

    @model_validator(mode="after")
    def valid_window(self):
        if self.end_s - self.start_s < self.settle_s + self.exposure_s:
            raise ValueError("observation window must include settling and exposure")
        return self


class StripObservation(ObservationTask):
    mode: Literal["strip"] = "strip"
    target: GroundRegion
    line_rate_hz: Annotated[FiniteFloat, Field(gt=0)]

    @model_validator(mode="after")
    def valid_scan(self):
        if self.start_s >= self.end_s:
            raise ValueError("strip end must follow its start")
        return self
