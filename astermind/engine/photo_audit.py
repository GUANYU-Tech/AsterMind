"""Check the recorded execution independently of the scheduler's reservations."""
from collections import defaultdict
from math import ceil

from astermind.engine.compute.fast_mode.vision_language import PHASES

from .photo_format import encode_image_header


def audit_photos(plans, observations):
    errors = []
    exposures, processors, gpu_batches = {}, defaultdict(list), {}
    for identity, plan in plans.items():
        row = observations[identity]
        events = row["events"]
        times = {e["stage"]: e["time_s"] for e in events}
        def issue(reason):
            errors.append(dict(task=identity, reason=reason))
        if plan["status"] == "rejected":
            if row["status"] != "rejected" or list(times) != ["submitted", "rejected"] or row["product"]:
                issue("rejected_task_executed")
            continue
        task = plan["command"]
        order = ["submitted", "uplink", "uplink_received", "slewing", "settling", "captured"]
        if "image_ready" in times or "image_unlocked" in times:
            order.append("image_ready")
        if task["processing"] == "remote":
            order.extend(["offload", "input_received"])
        demo = task.get("processing_demo")
        phased_vlm = bool(demo and (demo.get("qwen_vl") or demo.get("earthdial")))
        if task["processing"] != "raw":
            order.append("processing")
            if phased_vlm:
                order.extend(PHASES)
            order.append("processed")
        order.extend(["downlink", "received"])
        # Every completed step needs all its predecessors, even for a failed request.
        for first, second in zip(order, order[1:]):
            if second in times and (first not in times or times[first] > times[second] + 1e-9):
                issue(first + "_must_precede_" + second)
        if "captured" in times:
            key = (task["satellite"], times["captured"])
            if key in exposures or abs(times["captured"] - task["capture_s"]) > 1e-9:
                issue("exposure_conflict_or_wrong_time")
            exposures[key] = identity
        if "processed" in times and "processing" in times:
            e = next(e for e in events if e["stage"] == "processing")
            device = (e["satellite"], e["device"])
            booked = plan.get("stages", {}).get("processing")
            if booked and device != (booked["satellite"], booked["device"]):
                issue("processing_device_differs_from_plan")
            interval = (times["processing"], times["processed"])
            batch = e.get("gpu_batch_id")
            if batch is None or (device, batch) not in gpu_batches:
                processors[device].append((*interval, identity))
                if batch is not None:
                    gpu_batches[device, batch] = interval
            elif gpu_batches[device, batch] != interval:
                issue("gpu_batch_timing_mismatch")
        if row["status"] == "received":
            if task.get("delivery_deadline_s") is not None and times.get("received", float("inf")) > task["delivery_deadline_s"]:
                issue("late_delivery_marked_successful")
            profile = task.get("processing_profile")
            original = row["original"]
            meta = original["metadata"]
            pixels = (meta["width_pixels"] * meta["height_pixels"] * meta["bands"] * meta["bits_per_sample"] + 7) // 8
            if meta["data_bytes"] != pixels or original["bytes"] != task["image_bytes"]:
                issue("wrong_original_size")
            product = row["product"]
            if phased_vlm and product:
                durations = product.get("phase_durations_s", {})
                boundaries = (*PHASES[1:], "processed")
                if not all(phase in times and end in times and phase in durations
                           and abs(times[end] - times[phase] - durations[phase]) <= 1e-8
                           for phase, end in zip(PHASES, boundaries, strict=True)):
                    issue("vlm_phase_timing_mismatch")
            for item in (original, product):
                if item and "metadata" in item:
                    header = len(encode_image_header(item["metadata"]))
                    if item["metadata_bytes"] != header or item["bytes"] != item["metadata"]["data_bytes"] + header:
                        issue("wrong_image_header_size")
                        break
            if task["processing"] == "raw":
                expected = pixels
            elif demo:
                expected = (ceil(pixels / demo["reduction_ratio"])
                            if demo.get("reduction_ratio") else demo["result_bytes"])
            elif profile:
                expected = profile["result_bytes"]
            else:
                divisor = {"raw": 1, "crop": 5, "compress": 5, "remote": 2}[task["processing"]]
                expected = (pixels + divisor - 1) // divisor
            if product:
                expected += product.get("metadata_bytes", 0)
            delivered = sum(s["bytes"] for s in row["downlink_segments"])
            if "received" not in times or not row["product"] or row["product"]["bytes"] != expected or delivered + 1e-5 < expected:
                issue("incomplete_delivery")
        elif row["status"] != "failed" or "received" in times or not any(e.get("reason") for e in events if e["stage"] == "failed"):
            issue("missing_failure_reason")
    for slots in processors.values():
        end = -1.
        for start, finish, identity in sorted(slots):
            if start < end - 1e-9:
                errors.append(dict(task=identity, reason="processor_overlap"))
            end = max(end, finish)
    return errors
