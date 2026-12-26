"""Read-only grouping previews. No model calls, downloads or batch writes."""

import json
import math
from datetime import timedelta
from statistics import median
from typing import Any

from .. import repositories
from . import workflow_service as workflow


def _chunk_count(triggers: list[dict[str, Any]], max_images: int) -> int:
    count = images = 0
    for trigger in triggers:
        size = len(trigger.get("frames") or [])
        if not size:
            continue
        if not images or images + size > max_images:
            count += 1
            images = 0
        images += size
    return count


def _timing(db: Any, stage: str) -> dict[str, Any]:
    samples = repositories.list_grouping_timing_samples(db, workflow._grouping_stage_label(db, stage))
    unit_key = "entry_count" if stage == "adjacent" else "chunk_count"
    per_unit = []
    for sample in samples:
        try:
            seconds, units = float(sample["seconds"]), int(sample.get(unit_key) or 0)
        except (ValueError, TypeError, KeyError):
            continue
        if seconds > 0 and units > 0:
            per_unit.append(seconds / units)
    return {
        "sample_runs": len(per_unit),
        # Includes normal verification, request spacing and retries in past runs.
        "seconds_per_unit": median(per_unit) if per_unit else None,
    }


def estimate_inputs(db: Any, batches: list[list[dict[str, Any]]], *, start_stage: str = "adjacent", force_direct: bool = False) -> dict[str, Any]:
    from . import grouping_matching_settings, grouping_sliding, grouping_comparisons
    matching = grouping_matching_settings.load(db)
    if matching.architecture == "sliding":
        framed = [[row for row in rows if row.get("frames") and grouping_comparisons.stamp(row)] for rows in batches]
        checks = sum(len(workflow._plan_grouping_adjacent_checks(rows)) for rows in framed) if start_stage == "adjacent" else 0
        adjacent_requests = sum(len(list(grouping_comparisons.pack([
            {"kind": "adjacent", "ids": [c["entry_id"], *[int(row["trigger_id"]) for row in c["candidates"]]]}
            for c in workflow._plan_grouping_adjacent_checks(rows)], {int(r["trigger_id"]): r for r in rows}, matching)))
            for rows in framed) if start_stage == "adjacent" else 0
        windows = sum(len(list(grouping_sliding.sliding_windows(rows, matching))) for rows in framed) if grouping_matching_settings.SLIDE_ENABLED and start_stage != "expand" else 0
        # Before Adjacent answers exist, assume all triggers may remain unresolved.
        from datetime import timedelta
        expand_requests = 0
        if grouping_matching_settings.EXPAND_ENABLED:
            for rows in framed:
                if rows:
                    jobs = grouping_sliding.expand_jobs(rows, {}, [], matching,
                        max(grouping_comparisons.stamp(row) for row in rows) + timedelta(microseconds=1))
                    expand_requests += len(list(grouping_comparisons.pack(jobs, {int(r["trigger_id"]): r for r in rows}, matching)))
        requests = adjacent_requests + windows + expand_requests
        return {"architecture": grouping_sliding.VERSION, "batch_count": len(framed),
            "trigger_count": sum(map(len, framed)), "image_count": sum(len(r["frames"]) for rows in framed for r in rows),
            "adjacent_checks": checks, "adjacent_requests_estimate": adjacent_requests,
            "direct_chunks_estimate": windows, "direct_enabled": grouping_matching_settings.SLIDE_ENABLED and start_stage != "expand", "sliding_batches_estimate": windows,
            "expand_requests_estimate": expand_requests,
            "expand_enabled": grouping_matching_settings.EXPAND_ENABLED,
            "estimated_seconds_min": requests * 30, "estimated_seconds_max": requests * 120,
            "timing_basis": "rough_fallback", "adjacent_sample_runs": 0, "direct_sample_runs": 0,
            "note": f"Enabled stages: {', '.join(grouping_matching_settings.active_stages())}. Estimate before matches/cache hits. Shared-event checks, context splitting and queue waiting are additional; this is not a maximum."}
    framed_batches = [[item for item in batch if item.get("frames")] for batch in batches]
    checks = sum(len(workflow._plan_grouping_adjacent_checks(batch)) for batch in framed_batches) if start_stage == "adjacent" else 0
    direct_enabled = start_stage != "expand" and (force_direct or workflow.settings.grouping_direct_enabled)
    chunks = sum(_chunk_count(batch, workflow._grouping_gemini_max_images_per_request()) for batch in framed_batches) if direct_enabled else 0
    adjacent = _timing(db, "adjacent")
    direct = _timing(db, "direct")
    required = [(checks, adjacent), (chunks, direct)]
    has_history = all(not units or timing["seconds_per_unit"] is not None for units, timing in required)
    seconds = sum(units * (timing["seconds_per_unit"] or 60) for units, timing in required)
    return {
        "batch_count": sum(bool(batch) for batch in framed_batches),
        "trigger_count": sum(len(batch) for batch in framed_batches),
        "image_count": sum(len(item["frames"]) for batch in framed_batches for item in batch),
        "adjacent_checks": checks,
        "direct_chunks_estimate": chunks,
        "direct_enabled": direct_enabled,
        "expand_enabled": grouping_matching_settings.EXPAND_ENABLED,
        "estimated_seconds_min": math.ceil(seconds * 0.7),
        "estimated_seconds_max": math.ceil(seconds * (1.6 if has_history else 2)),
        "timing_basis": "recent_runs" if has_history else "rough_fallback",
        "adjacent_sample_runs": adjacent["sample_runs"],
        "direct_sample_runs": direct["sample_runs"],
        "note": "Direct chunks assume no earlier matches. Matching can reduce them; carried entries, verification, retries and provider delays can increase the wait. Text/repair and theft-confidence analysis are not included. This is not a maximum or a reservation.",
    }


def preview_grouping(db: Any, *, mode: str, batch_id: int | None = None,
                     location_id: int | None = None, start_time: str | None = None,
                     end_time: str | None = None, start_stage: str = "adjacent") -> dict[str, Any]:
    from . import grouping_rerun, grouping_matching_settings
    architecture = grouping_matching_settings.load(db).architecture
    if architecture == "sliding" and start_stage == "direct":
        start_stage = "sliding"

    grouping_rerun.validate_stage(start_stage)
    if start_stage == "expand" and not grouping_matching_settings.EXPAND_ENABLED:
        raise ValueError("Expand is temporarily disabled. Rerun from Adjacent.")
    if architecture == "sliding" and start_stage not in grouping_matching_settings.active_stages():
        raise ValueError("Requested grouping stage is temporarily disabled. Rerun from Adjacent.")
    if mode == "retry":
        if batch_id is None:
            raise ValueError("Batch ID is required.")
        batch = repositories.get_grouping_batch(db, batch_id)
        triggers = repositories.list_grouping_estimate_triggers(db, batch_id)
        for item in triggers:
            payload = item.get("frame_payload") or {}
            if isinstance(payload, str):
                payload = json.loads(payload)
            if not isinstance(payload, dict):
                payload = {}
            item["frames"] = workflow._first_trigger_frame_payload(payload.get("frames") or [])
        by_id = {int(item["trigger_id"]): item for item in triggers}
        if batch.get("window_start") is not None and batch.get("window_end") is not None:
            # Mirror execution's live snapshot refresh, but never upsert items.
            load = (repositories.list_trigger_frame_assets_for_window if triggers
                    else repositories.list_ready_trigger_frame_assets_in_window)
            live_rows = load(db, location_id=int(batch["location_id"]),
                             window_start=batch["window_start"], window_end=batch["window_end"])
            for row in live_rows:
                if (row.get("trigger_source") == workflow._MOTION_SENSOR_TRIGGER_SOURCE
                        and row.get("motion_person_present") is not None and not bool(row["motion_person_present"])):
                    continue
                frames = workflow._first_trigger_frame_payload(workflow._frame_urls_from_trigger_frame_asset(row))
                if frames:
                    by_id[int(row["trigger_id"])] = {**row, "frames": frames}
        available = grouping_rerun.options(db, batch, architecture=architecture)
        selected = next(option for option in available if option["stage"] == start_stage)
        if not selected["enabled"]:
            raise ValueError(selected["reason"])
        plan = grouping_rerun.prepare(db, batch, start_stage, architecture=architecture)
        seed = plan["rerun_seed"]
        if seed:
            remaining = set(seed["remaining_trigger_ids"]) - set(seed.get("issues") or [])
            by_id = {key: value for key, value in by_id.items() if key in remaining}
        result = estimate_inputs(db, [sorted(by_id.values(), key=lambda item: workflow._coerce_datetime_value(item.get("trigger_time")) or workflow.datetime.min)],
                                 start_stage=start_stage, force_direct=True)
        result.update(start_stage=start_stage, rerun_options=available, stages=selected["stages"], can_run=True)
        result["note"] += " Expand runs after the selected stage; Expand time is not included in this estimate. Earlier-stage groups are retained."
        result["note"] += " Retry inputs include currently available frames in this batch's window; retrieval still in progress can change them."
        return result

    start = workflow._coerce_datetime_value(start_time)
    end = workflow._coerce_datetime_value(end_time)
    if mode == "range" and (start is None or end is None or end <= start):
        raise ValueError("A valid start and end time are required.")
    batches = []
    for location in repositories.list_locations(db):
        current_id = int(location["id"])
        if location_id is not None and current_id != location_id:
            continue
        rows = repositories.list_manual_grouping_ready_trigger_frame_assets(
            db, location_id=current_id, limit=1000 if mode == "range" else 200,
        )
        # The real preparation filter may call AI and cache person-presence.
        # A preview must not spend money or mutate triggers: apply cached
        # exclusions only, leaving unchecked motion triggers provisional.
        rows = [row for row in rows if row.get("trigger_source") != workflow._MOTION_SENSOR_TRIGGER_SOURCE
                or row.get("motion_person_present") is None or bool(row["motion_person_present"])]
        if not rows:
            continue
        times = [workflow._coerce_datetime_value(row.get("trigger_time")) for row in rows]
        valid_times = [value for value in times if value is not None]
        if not valid_times:
            continue
        window_start = start if mode == "range" else max(valid_times) - timedelta(hours=1)
        window_end = end if mode == "range" else max(valid_times) + timedelta(seconds=1)
        selected = []
        for row, timestamp in zip(rows, times):
            if timestamp is None or not (window_start <= timestamp < window_end):
                continue
            selected.append({**row, "frames": workflow._first_trigger_frame_payload(workflow._frame_urls_from_trigger_frame_asset(row))})
        batches.append(selected)
    result = estimate_inputs(db, batches)
    result["note"] += " Unchecked motion triggers are provisional and may be excluded after person detection."
    return result
