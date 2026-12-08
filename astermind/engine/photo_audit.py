"""Check the recorded execution independently of the scheduler's reservations."""
from collections import defaultdict
from math import ceil


def audit_photos(plans, observations):
    errors = []
    exposures, processors = {}, defaultdict(list)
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
        if task["processing"] != "raw":
            order.extend(["processing", "processed"])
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
            processors[e["satellite"], e["device"]].append((times["processing"], times["processed"], identity))
        if row["status"] == "received":
            profile = task.get("processing_profile")
            demo = task.get("processing_demo")
            if demo:
                expected = (ceil(task["image_bytes"] / demo["reduction_ratio"])
                            if demo.get("reduction_ratio") else demo["result_bytes"])
            elif profile:
                expected = profile["result_bytes"]
            else:
                divisor = {"raw": 1, "crop": 5, "compress": 5, "remote": 2}[task["processing"]]
                expected = (task["image_bytes"] + divisor - 1) // divisor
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
