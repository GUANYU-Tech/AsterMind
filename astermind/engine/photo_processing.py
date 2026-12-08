"""Byte-based image products, sharing the runtime's device queues and network."""


from math import ceil
from .photo_format import image_content


def estimate_processing(task, input_bytes, device):
    demo = task.processing_demo
    if demo:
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
    device = next((d for d in platform.devices if d.kind in ("cpu", "gpu")), None)
    if not device:
        failed("no_image_processor")
        return
    terminal = runtime.terminal(owner, None) if remote else source
    if not terminal:
        failed("no_compute_terminal")
        return

    def process():
        if remote:
            record("input_received", satellite=owner, product_id=raw["id"], bytes=raw["bytes"])
        runtime.release(task, "processing", start_processing)

    def start_processing():
        now = sim.loop.now_s
        key = (owner, device.id)
        start = max(now, runtime.gpu_free.get(key, 0.))
        duration, content = processing_output(task, raw["metadata"], device)
        end = start + duration
        if end > horizon:
            failed("processing_exceeds_horizon")
            return
        runtime.gpu_free[key] = end
        details = dict(satellite=owner, device=device.id, operation=task.processing)
        if task.processing_demo:
            details["operation"] = "demo_" + task.processing_demo.method
        if task.processing_profile:
            details["model_id"] = task.processing_profile.model_id
        if start > now:
            record("processor_wait", **details)
        def finish():
            product = dict(id=task.id + "/" + task.processing, original_image_id=raw["id"], satellite=owner,
                           processing=task.processing, **content)
            if task.processing_demo:
                product.update(processing_method=task.processing_demo.method, estimated_duration_s=duration)
                if task.processing_demo.duration_s is None:
                    product["effective_gops"] = device.effective_gops
            if task.processing_profile:
                product["model_id"] = task.processing_profile.model_id
            record("processed", product_id=product["id"], bytes=product["bytes"], **details)
            downlink(product, terminal)
        sim.loop.schedule(start, 2, task.id+"/processing", lambda: record("processing", bytes=raw["bytes"], **details), owner_id=task.id)
        sim.loop.schedule(end, 2, task.id+"/processed", finish, owner_id=task.id)

    if remote:
        record("awaiting_offload", satellite=task.satellite, destination=owner, bytes=raw["bytes"], product_id=raw["id"])
        runtime.release(task, "offload", lambda: transport.submit_transfer(
            "offload/" + task.id, source, terminal, raw["bytes"], process, failed))
    else:
        process()
