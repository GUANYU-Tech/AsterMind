"""Byte-based image products, sharing the runtime's device queues and network."""


from collections import deque
from math import ceil

from astermind.engine.compute.fast_mode import earthdial, qwen_vl
from astermind.engine.compute.fast_mode.vision_language import HARDWARE_ID, PHASES

from .photo_format import image_content


class ProcessingUnavailable(ValueError):
    pass


class QwenPhotoQueue:
    """One device queue. Images enter only after becoming available locally."""

    def __init__(self, runtime, key, device, horizon):
        self.runtime = runtime
        self.loop = runtime.sim.loop
        self.key = key
        self.limit = device.qwen_max_batch_size
        self.wait_s = device.qwen_batch_wait_s
        self.horizon = horizon
        self.pending = deque()
        self.wake_at = None
        self.index = 0

    def add(self, workload, launch):
        self.pending.append((self.loop.now_s, workload, launch))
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
        phases = dict(zip(PHASES, qwen_vl.estimate_qwen_vl_batch(tuple(item[1] for item in items)), strict=True))
        self.index += 1
        batch = dict(gpu_batch_id=f"{self.key[0]}/{self.key[1]}/{self.index}", gpu_batch_size=len(items))
        end = now + sum(phases.values())
        if end <= self.horizon:
            self.runtime.gpu_free[self.key] = end
        for _, _, launch in items:
            launch(now, phases, batch)
        if self.pending:
            self.schedule()


def vlm_workload(task):
    return task.processing_demo.vlm_workload if task.processing_demo else None


def photo_processor(task, platform):
    if task.processing == "raw" or platform is None:
        return None
    if vlm_workload(task) is not None:
        return next((d for d in platform.devices if d.kind == "gpu" and d.hardware_id == HARDWARE_ID), None)
    return next((d for d in platform.devices if d.kind in ("cpu", "gpu")), None)


def processing_phases(start, durations):
    offset = 0.
    for name, seconds in durations.items():
        begin = start + offset
        offset += seconds
        yield dict(stage=name, start_s=begin, end_s=start + offset)


def _vlm_output(demo, device):
    if device.kind != "gpu" or device.hardware_id != HARDWARE_ID:
        raise ProcessingUnavailable("vlm_requires_h200")
    workload = demo.vlm_workload
    if demo.qwen_vl is not None:
        model_id = qwen_vl.MODEL_ID
        seconds = qwen_vl.estimate_qwen_vl(workload.prompt_tokens, workload.output_tokens)
    else:
        model_id = earthdial.MODEL_ID
        seconds = earthdial.estimate_earthdial(workload.prompt_tokens, workload.output_tokens)
    return sum(seconds), dict(result_type=demo.result_type, bytes=demo.result_bytes, model_id=model_id,
                              phase_durations_s=dict(zip(PHASES, seconds, strict=True)))


def estimate_processing(task, input_bytes, device):
    demo = task.processing_demo
    if demo:
        if demo.vlm_workload is not None:
            duration, output = _vlm_output(demo, device)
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
        if metadata.get("bands") != 3:
            raise ProcessingUnavailable("vlm_requires_rgb")
        return _vlm_output(task.processing_demo, device)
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
    device = photo_processor(task, platform)
    if not device:
        failed("vlm_requires_h200" if vlm_workload(task) else "no_image_processor")
        return
    terminal = runtime.terminal(owner, None) if remote else source
    if not terminal:
        failed("no_compute_terminal")
        return

    def process():
        if remote:
            record("input_received", satellite=owner, product_id=raw["id"], bytes=raw["bytes"])
        if task.processing_demo and task.processing_demo.qwen_vl and device.qwen_max_batch_size > 1:
            if raw["metadata"].get("bands") != 3:
                failed("vlm_requires_rgb")
                return
            key = (owner, device.id)
            if key not in runtime.qwen_queues:
                runtime.qwen_queues[key] = QwenPhotoQueue(runtime, key, device, horizon)
            workload = task.processing_demo.qwen_vl
            record("processor_wait", satellite=owner, device=device.id)
            runtime.qwen_queues[key].add(workload, start_qwen_batch)
        else:
            runtime.release(task, "processing", start_processing)

    def start_qwen_batch(start, phases, batch):
        content = dict(result_type="text", bytes=task.processing_demo.result_bytes, model_id=qwen_vl.MODEL_ID,
                       phase_durations_s=phases, **batch)
        run_processing(start, sum(phases.values()), content, batch)

    def start_processing():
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
        run_processing(start, duration, content, {})

    def run_processing(start, duration, content, batch):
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
