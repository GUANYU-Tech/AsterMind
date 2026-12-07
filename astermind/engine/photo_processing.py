"""Byte-based image products, sharing the runtime's device queues and network."""
def deliver_photo(runtime, task, row, raw, source, ground, record):
    sim = runtime.sim
    transport = sim.network.communication_policy
    horizon = sim.config.horizon_ns / 1e9
    remote = task.processing == "remote"
    owner = task.compute_satellite if remote else task.satellite
    row["original"] = raw
    row["product"] = raw

    def failed(reason):
        row["status"] = "failed"
        record("failed", reason=str(getattr(reason, "reason", reason)))

    def downlink(product, terminal):
        row["product"] = product
        details = dict(product_id=product["id"], bytes=product["bytes"], satellite=owner)
        record("awaiting_downlink", **details)
        def received():
            row["status"] = "received"
            record("received", **details)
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
        end = start + raw["bytes"] / task.processing_bytes_s
        if end > horizon:
            failed("processing_exceeds_horizon")
            return
        runtime.gpu_free[key] = end
        details = dict(satellite=owner, device=device.id, operation=task.processing)
        if start > now:
            record("processor_wait", **details)
        def finish():
            divisor = 2 if remote else 5
            product = dict(id=task.id + "/" + task.processing, original_image_id=raw["id"], satellite=owner,
                           processing=task.processing, bytes=(raw["bytes"] + divisor - 1) // divisor)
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
