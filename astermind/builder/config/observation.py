"""Timed frame and pushbroom optical observations, independent of LLM placement."""

from typing import Annotated, ClassVar, Literal
from pydantic import Field, FiniteFloat, model_validator
from astermind.common.contracts import Contract, Identifier


class GroundTarget(Contract):
    name: Identifier
    lat_deg: Annotated[FiniteFloat, Field(ge=-90, le=90)]
    lon_deg: Annotated[FiniteFloat, Field(ge=-180, le=180)]


LonLat = tuple[Annotated[float, Field(strict=True, ge=-180, le=180)],
               Annotated[float, Field(strict=True, ge=-90, le=90)]]


class Point(Contract):
    type: Literal["Point"]
    coordinates: LonLat


class LineString(Contract):
    type: Literal["LineString"]
    coordinates: Annotated[tuple[LonLat, ...], Field(min_length=2)]


class Polygon(Contract):
    type: Literal["Polygon"]
    coordinates: Annotated[tuple[Annotated[tuple[LonLat, ...], Field(min_length=4)], ...], Field(min_length=1)]

    @model_validator(mode="after")
    def closed(self):
        if any(ring[0] != ring[-1] for ring in self.coordinates):
            raise ValueError("Polygon 的每个环必须首尾闭合")
        return self


PhotoGeometry = Annotated[Point | LineString | Polygon, Field(discriminator="type")]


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


ImageBytes = Annotated[int, Field(strict=True, gt=0, le=2**53-1)]
# Rough 3B-model estimate: 2 x 3B x 320 tokens / (1536 x 1536 Byte).
VLM_DEMO_FLOPS_PER_BYTE = 800_000
DEFAULT_VLM_IMAGE_PX = 448
EARTHDIAL_TOKENS_PER_TILE = 256
ImageBand = Annotated[int, Field(strict=True, ge=1, le=256)]


class PhotoProcessingProfile(Contract):
    model_id: Identifier
    duration_s: Annotated[FiniteFloat, Field(gt=0)]
    result_type: Identifier
    result_bytes: ImageBytes


class SingleImageVLMWorkload(Contract):
    """One RGB image and one sequence. Prompt length includes the chat template."""

    context_limit: ClassVar[int]
    prompt_tokens: Annotated[int, Field(strict=True, ge=1)] = 32
    output_tokens: Annotated[int, Field(strict=True, ge=1)] = 32
    rgb_bands: tuple[ImageBand, ImageBand, ImageBand] | None = None
    min_vision_tokens: ClassVar[int]

    def fits_context(self, vision_tokens):
        return vision_tokens + self.prompt_tokens + self.output_tokens <= self.context_limit

    @model_validator(mode="after")
    def check_context(self):
        if not self.fits_context(self.min_vision_tokens):
            raise ValueError("VLM image, prompt and output exceed the model context length")
        return self


class QwenVLWorkload(SingleImageVLMWorkload):
    context_limit = 128_000
    min_vision_tokens = 4


class EarthDialWorkload(SingleImageVLMWorkload):
    context_limit = 131_072
    min_vision_tokens = EARTHDIAL_TOKENS_PER_TILE


class PhotoProcessingDemo(Contract):
    method: Literal["compress", "vlm", "detect"]
    operations_per_byte: Annotated[FiniteFloat, Field(ge=1e-6, le=1e9)] | None = None
    duration_s: Annotated[FiniteFloat, Field(gt=0)] | None = None
    reduction_ratio: Annotated[FiniteFloat, Field(ge=1)] | None = None
    result_bytes: ImageBytes | None = None
    qwen_vl: QwenVLWorkload | None = None
    earthdial: EarthDialWorkload | None = None

    @property
    def vlm_workload(self):
        return self.qwen_vl or self.earthdial

    @model_validator(mode="after")
    def check_result_definition(self):
        if self.qwen_vl is not None and self.earthdial is not None:
            raise ValueError("choose one VLM workload")
        if self.vlm_workload is not None:
            if (self.method != "vlm" or self.result_bytes is None or self.operations_per_byte is not None
                    or self.duration_s is not None or self.reduction_ratio is not None):
                raise ValueError("model-based VLM estimation requires output bytes and token counts")
        elif self.method == "compress":
            if self.duration_s is not None:
                if (self.result_bytes is None) == (self.reduction_ratio is None) or self.operations_per_byte is not None:
                    raise ValueError("fixed-time compression requires either a result size or a reduction ratio")
            elif self.reduction_ratio is None or self.operations_per_byte is None or self.result_bytes is not None:
                raise ValueError("compression requires fixed size and time or a legacy size ratio and workload")
        elif (self.result_bytes is None or self.reduction_ratio is not None or self.duration_s is not None
              or (self.method == "detect" and self.operations_per_byte is None)):
            raise ValueError("analysis requires a result size and a supported workload")
        elif self.method == "vlm" and self.operations_per_byte is None:
            object.__setattr__(self, "operations_per_byte", VLM_DEMO_FLOPS_PER_BYTE)
        return self

    @property
    def result_type(self):
        return {"compress": "image", "vlm": "text", "detect": "detections"}[self.method]


class PhotoCommand(Contract):
    id: Identifier
    ground_station: Identifier
    uplink_station: Identifier | None = None
    target: GroundTarget | None = None
    submitted_s: Annotated[FiniteFloat, Field(ge=0)] = 0
    capture_s: Annotated[FiniteFloat, Field(gt=0)]
    yaw_pitch_roll_deg: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    delivery_deadline_s: Annotated[FiniteFloat, Field(gt=0)] | None = None
    processing: Literal["raw", "crop", "compress", "local", "remote"] = "raw"
    processing_profile: PhotoProcessingProfile | None = None
    processing_demo: PhotoProcessingDemo | None = None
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
        if self.delivery_deadline_s is not None and self.delivery_deadline_s < self.capture_s:
            raise ValueError("delivery deadline precedes the earliest exposure")
        if self.processing_profile and self.processing_demo:
            raise ValueError("choose one processing model")
        if self.processing_profile and self.processing != "remote":
            raise ValueError("processing profiles require remote processing")
        if self.processing_demo and self.processing not in ("local", "remote"):
            raise ValueError("processing demos require local or remote execution")
        if self.processing == "local" and not self.processing_demo:
            raise ValueError("local execution requires a processing demo")
        return self


class PhotoRequest(PhotoCommand):
    """Unassigned request. Omitting latest_capture_s fixes the exposure time."""
    capture_s: Annotated[FiniteFloat, Field(ge=0)]
    geometry: PhotoGeometry | None = None
    width_m: Annotated[FiniteFloat, Field(gt=0)] | None = None
    latest_capture_s: Annotated[FiniteFloat, Field(gt=0)] | None = None
    imaging_candidates: tuple[Identifier, ...] | None = None
    compute_candidates: tuple[Identifier, ...] | None = None

    @model_validator(mode="before")
    @classmethod
    def target_pointing(cls, value):
        if (isinstance(value, dict) and "yaw_pitch_roll_deg" not in value
                and (value.get("target") is not None or value.get("geometry") is not None)):
            # The scheduler solves the actual command attitude for each candidate camera.
            return dict(value, yaw_pitch_roll_deg=(0, 0, 0))
        return value

    @model_validator(mode="after")
    def check_window(self):
        if self.capture_s == 0 and not self.latest_capture_s:
            raise ValueError("拍摄时刻应晚于任务上注，起始为 0 时需指定拍摄窗口终点")
        if self.geometry is not None and (self.target is not None or any(self.yaw_pitch_roll_deg)):
            raise ValueError("geometry 由调度器求解姿态，不能同时指定 target 或手动指向")
        if self.width_m is not None and not isinstance(self.geometry, LineString):
            raise ValueError("width_m 只适用于 LineString")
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
