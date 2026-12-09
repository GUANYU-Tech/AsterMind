"""Byte-based image products, sharing the runtime's device queues and network."""


from collections import deque
from math import ceil

from astermind.builder.config.observation import DEFAULT_VLM_IMAGE_PX, EARTHDIAL_TOKENS_PER_TILE
from astermind.engine.compute.fast_mode import earthdial, qwen_vl
from astermind.engine.compute.fast_mode.hardware import Hardware
from astermind.engine.compute.fast_mode.vision_language import PHASES, VLM_HARDWARE_IDS

from .photo_format import image_content


class ProcessingUnavailable(ValueError):
    pass


def _vlm_hardware(device):
    return Hardware.from_hardware_id(device.hardware_id).with_roofline(device.hardware_id, device.fast_roofline)


class QwenPhotoQueue:
    """One device queue. Images enter only after becoming available locally."""

    def __init__(self, runtime, key, device, horizon):
        self.runtime = runtime
        self.loop = runtime.sim.loop
        self.key = key
        self.limit = device.qwen_max_batch_size
        self.wait_s = device.qwen_batch_wait_s
        self.horizon = horizon
        self.hardware = _vlm_hardware(device)
        self.pending = deque()
        self.wake_at = None
        self.index = 0

    def add(self, workload, launch, *, image_px=DEFAULT_VLM_IMAGE_PX):
        self.pending.append((self.loop.now_s, workload, image_px, launch))
        self.schedule()

    def schedule(self):
        now = self.loop.now_s
        oldest = self.pending[0][0]
        ready = now if len(self.pending) >= self.limit else min(oldest + self.wait_s, self.horizon)
        at = max(now, ready, self.runtime.gpu_free.get(self.key, 0.))
        if self.wake_at is not None and self.wake_at <= at:
            return
        self.wake_at = at
        self.loop.schedule(at, 3, "qwen/photo_batch", lambda: self.dispatch(at))

    def dispatch(self, at):
        if at != self.wake_at:
            return
        self.wake_at = None
        now = self.loop.now_s
        if self.runtime.gpu_free.get(self.key, 0.) > now:
            self.schedule()
            return
        items = [self.pending.popleft() for _ in range(min(len(self.pending), self.limit))]
        seconds = qwen_vl.estimate_qwen_vl_batch(tuple(item[1] for item in items),
                                                image_sizes=tuple(item[2] for item in items), hardware=self.hardware)
        phases = dict(zip(PHASES, seconds, strict=True))
        self.index += 1
        batch = dict(gpu_batch_id=f"{self.key[0]}/{self.key[1]}/{self.index}", gpu_batch_size=len(items))
        end = now + sum(phases.values())
        if end <= self.horizon:
            self.runtime.gpu_free[self.key] = end
        for _, _, _, launch in items:
            launch(now, phases, batch)
        if self.pending:
            self.schedule()


def vlm_workload(task):
    return task.processing_demo.vlm_workload if task.processing_demo else None


def photo_processors(task, platform):
    if task.processing == "raw" or platform is None:
        return ()
    if vlm_workload(task) is not None:
        return tuple(d for d in platform.devices if d.kind == "gpu" and d.hardware_id in VLM_HARDWARE_IDS)
    return tuple(d for d in platform.devices if d.kind in ("cpu", "gpu"))


def earliest_photo_slot(task, metadata, devices, available_slot):
    def candidate(device):
        duration, output = processing_output(task, metadata, device)
        start, end = available_slot(device, duration)
        return device, output, start, end

    # Stable ties keep the installation order for identical devices.
    return min(map(candidate, devices), key=lambda slot: (slot[3], slot[2]))


def processing_phases(start, durations):
    offset = 0.
    for name, seconds in durations.items():
        begin = start + offset
        offset += seconds
        yield dict(stage=name, start_s=begin, end_s=start + offset)


def _vlm_input(demo, metadata):
    workload = demo.vlm_workload
    bands = metadata.get("bands", 3)
    rgb = workload.rgb_bands or {1: (1, 1, 1), 3: (1, 2, 3)}.get(bands)
    if rgb is None or max(rgb) > bands:
        raise ProcessingUnavailable("vlm_invalid_rgb_bands")
    camera_px = metadata.get("width_pixels")
    if camera_px is None:
        raise ProcessingUnavailable("vlm_requires_image_size")
    if demo.qwen_vl is not None:
        image_px = qwen_vl.model_image_px(camera_px)
        tiles, tokens = 1, qwen_vl.vision_tokens(image_px)
    else:
        image_px = earthdial.TILE_PX
        tiles = earthdial.tiles_for_camera(camera_px)
        tokens = tiles * EARTHDIAL_TOKENS_PER_TILE
    if not workload.fits_context(tokens):
        raise ProcessingUnavailable("vlm_context_exceeded")
    return dict(model_image_px=image_px, image_tiles=tiles, vision_tokens=tokens, rgb_bands=rgb)


def _vlm_content(demo, image, hardware, phases):
    return dict(
        result_type=demo.result_type, bytes=demo.result_bytes,
        model_id=qwen_vl.MODEL_ID if demo.qwen_vl is not None else earthdial.MODEL_ID,
        phase_durations_s=phases,
        model_input=image,
        fast_roofline=dict(tensor_percent=hardware.tensor_efficiency * 100,
                           hbm_percent=hardware.hbm_efficiency * 100),
    )


def _vlm_output(demo, device, metadata):
    if device.kind != "gpu" or device.hardware_id not in VLM_HARDWARE_IDS:
        raise ProcessingUnavailable("vlm_requires_supported_gpu")
    workload = demo.vlm_workload
    image = _vlm_input(demo, metadata)
    hardware = _vlm_hardware(device)
    if demo.qwen_vl is not None:
        seconds = qwen_vl.estimate_qwen_vl(workload.prompt_tokens, workload.output_tokens,
                                          image_px=image["model_image_px"], hardware=hardware)
    else:
        seconds = earthdial.estimate_earthdial(workload.prompt_tokens, workload.output_tokens,
                                               image_tiles=image["image_tiles"], hardware=hardware)
    return sum(seconds), _vlm_content(demo, image, hardware, dict(zip(PHASES, seconds, strict=True)))


def estimate_processing(task, input_bytes, device, *, metadata=None):
    demo = task.processing_demo
    if demo:
        if demo.vlm_workload is not None:
            duration, output = _vlm_output(demo, device, metadata or {})
            return duration, output["bytes"], output["result_type"]
        size = ceil(input_bytes / demo.reduction_ratio) if demo.reduction_ratio else demo.result_bytes
        duration = demo.duration_s
        if duration is None:
            duration = input_bytes * demo.operations_per_byte / (device.effective_gops * 1e9)
        return duration, size, demo.result_type
    profile = task.processing_profile
    if profile:
        return profile.duration_s, profile.result_bytes, profile.result_type
    divisor = 2 if task.processing == "remote" else 5
    return input_bytes / task.processing_bytes_s, (input_bytes + divisor - 1) // divisor, "image"


def processing_output(task, metadata, device):
    if vlm_workload(task) is not None:
        return _vlm_output(task.processing_demo, device, metadata)
    duration, size, kind = estimate_processing(task, metadata["data_bytes"], device)
    if kind == "image":
        # The current processing models predict payload size, not an actual file codec.
        content = image_content("simulated-image", size)
    else:
        content = {"bytes": size}
    return duration, dict(result_type=kind, **content)


def deliver_photo(runtime, task, row, raw, source, ground, record, store):
    sim = runtime.sim
    transport = sim.network.communication_policy
    horizon = sim.config.horizon_ns / 1e9
    remote = task.processing == "remote"
    owner = task.compute_satellite if remote else task.satellite
    row["original"] = raw
    row["product"] = raw

    def unlock_original():
        store.unlock(raw["id"])
        record("image_unlocked", satellite=task.satellite, product_id=raw["id"], storage=store.state())

    def failed(reason):
        row["status"] = "failed"
        record("failed", reason=str(getattr(reason, "reason", reason)))
        unlock_original()

    def downlink(product, terminal):
        row["product"] = product
        details = dict(product_id=product["id"], bytes=product["bytes"], satellite=owner)
        record("awaiting_downlink", **details)
        def received():
            if task.delivery_deadline_s is not None and sim.loop.now_s > task.delivery_deadline_s:
                record("received_late", **details)
                failed("delivery_deadline_missed")
                return
            row["status"] = "received"
            record("received", **details)
            unlock_original()
        runtime.release(task, "downlink", lambda: transport.submit_transfer(
            "observation/" + task.id, terminal, ground, product["bytes"], received, failed))

    if task.processing == "raw":
        downlink(raw, source)
        return
    platform = sim.physical.pointing.platforms.get(owner)
    if not platform or (remote and platform.kind != "compute"):
        failed("no_compute_satellite")
        return
    devices = photo_processors(task, platform)
    assigned = runtime.planned_photo_device(task.id)
    if assigned is not None:
        devices = tuple(d for d in devices if d.id == assigned)
    if not devices:
        failed("vlm_requires_supported_gpu" if vlm_workload(task) else "no_image_processor")
        return
    terminal = runtime.terminal(owner, None) if remote else source
    if not terminal:
        failed("no_compute_terminal")
        return

    def available_slot(device, duration):
        key = (owner, device.id)
        start = max(sim.loop.now_s, runtime.gpu_free.get(key, 0.))
        queue = runtime.qwen_queues.get(key)
        if queue is not None and queue.pending:
            start = max(start, queue.wake_at or start)
            if len(queue.pending) >= queue.limit:
                start += duration
        return start, start + duration

    def process():
        if remote:
            record("input_received", satellite=owner, product_id=raw["id"], bytes=raw["bytes"])
        try:
            device = (devices[0] if len(devices) == 1 else
                      earliest_photo_slot(task, raw["metadata"], devices, available_slot)[0])
        except ProcessingUnavailable as exc:
            failed(exc)
            return
        if task.processing_demo and task.processing_demo.qwen_vl and device.qwen_max_batch_size > 1:
            try:
                image = _vlm_input(task.processing_demo, raw["metadata"])
            except ProcessingUnavailable as exc:
                failed(exc)
                return
            key = (owner, device.id)
            if key not in runtime.qwen_queues:
                runtime.qwen_queues[key] = QwenPhotoQueue(runtime, key, device, horizon)
            queue = runtime.qwen_queues[key]
            record("processor_wait", satellite=owner, device=device.id)
            queue.add(task.processing_demo.qwen_vl,
                      lambda start, phases, batch: start_qwen_batch(device, start, phases, batch, image, queue.hardware),
                      image_px=image["model_image_px"])
        else:
            runtime.release(task, "processing", lambda: start_processing(device))

    def start_qwen_batch(device, start, phases, batch, image, hardware):
        content = _vlm_content(task.processing_demo, image, hardware, phases)
        run_processing(device, start, sum(phases.values()), {**content, **batch}, batch)

    def start_processing(device):
        now = sim.loop.now_s
        key = (owner, device.id)
        start = max(now, runtime.gpu_free.get(key, 0.))
        try:
            duration, content = processing_output(task, raw["metadata"], device)
        except ProcessingUnavailable as exc:
            failed(exc)
            return
        end = start + duration
        if end > horizon:
            failed("processing_exceeds_horizon")
            return
        runtime.gpu_free[key] = end
        run_processing(device, start, duration, content, {})

    def run_processing(device, start, duration, content, batch):
        end = start + duration
        if end > horizon:
            failed("processing_exceeds_horizon")
            return
        details = dict(satellite=owner, device=device.id, operation=task.processing, **batch)
        if task.processing_demo:
            details["operation"] = "demo_" + task.processing_demo.method
        if task.processing_profile:
            details["model_id"] = task.processing_profile.model_id
        elif "model_id" in content:
            details["model_id"] = content["model_id"]
        if start > sim.loop.now_s:
            record("processor_wait", **details)
        def finish():
            product = dict(id=task.id + "/" + task.processing, original_image_id=raw["id"], satellite=owner,
                           processing=task.processing, **content)
            if task.processing_demo:
                product.update(processing_method=task.processing_demo.method, estimated_duration_s=duration)
                if task.processing_demo.operations_per_byte is not None:
                    product["effective_gops"] = device.effective_gops
            if task.processing_profile:
                product["model_id"] = task.processing_profile.model_id
            if "fast_roofline" in content:
                product["hardware_id"] = device.hardware_id
            record("processed", product_id=product["id"], bytes=product["bytes"], **details)
            downlink(product, terminal)
        sim.loop.schedule(start, 2, task.id+"/processing", lambda: record("processing", bytes=raw["bytes"], **details), owner_id=task.id)
        for phase in processing_phases(start, content.get("phase_durations_s", {})):
            name = phase["stage"]
            sim.loop.schedule(phase["start_s"], 2, task.id + "/" + name,
                              lambda name=name: record(name, duration_s=content["phase_durations_s"][name], **details),
                              owner_id=task.id)
        sim.loop.schedule(end, 2, task.id+"/processed", finish, owner_id=task.id)

    if remote:
        record("awaiting_offload", satellite=task.satellite, destination=owner, bytes=raw["bytes"], product_id=raw["id"])
        runtime.release(task, "offload", lambda: transport.submit_transfer(
            "offload/" + task.id, source, terminal, raw["bytes"], process, failed))
    else:
        process()
