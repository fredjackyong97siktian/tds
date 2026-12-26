"""Stage checkpoints for explicit grouping reruns; no AI calls or schema changes."""

import copy
import json

from .. import repositories
from . import grouping_matching_settings

STAGES = ("adjacent", "direct", "expand")


def object_payload(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def validate_stage(stage):
    if stage not in (*STAGES, "sliding"):
        raise ValueError("Choose Adjacent, Sliding, or Expand as the rerun starting stage (Direct is legacy only).")
    return stage


def validate_checkpoint(checkpoint, trigger_ids):
    if not isinstance(checkpoint, dict) or checkpoint.get("version") != 1:
        raise ValueError("Earlier-stage results are unavailable. Rerun from Adjacent first.")
    if sorted(checkpoint.get("input_trigger_ids") or []) != sorted(trigger_ids):
        raise ValueError("The batch trigger set has changed. Rerun from Adjacent first.")
    if not isinstance(checkpoint.get("groups"), list) or not isinstance(checkpoint.get("remaining_trigger_ids"), list):
        raise ValueError("Earlier-stage checkpoint is incomplete. Rerun from Adjacent first.")
    ids = set(trigger_ids)
    for group in checkpoint["groups"]:
        if not group.get("entry") or not group.get("exit") or not set(group["entry"] + group["exit"]) <= ids:
            raise ValueError("Earlier-stage group membership is invalid. Rerun from Adjacent first.")
    if not set(checkpoint["remaining_trigger_ids"]) <= ids:
        raise ValueError("Earlier-stage remaining triggers are invalid. Rerun from Adjacent first.")
    return copy.deepcopy(checkpoint)


def prepare(db, batch, start_stage, *, architecture=None):
    validate_stage(start_stage)
    if start_stage == "expand" and not grouping_matching_settings.EXPAND_ENABLED:
        raise ValueError("Expand is temporarily disabled. Rerun from Adjacent.")
    if architecture == "legacy" and start_stage == "sliding":
        raise ValueError("Sliding is not enabled in the legacy architecture. Choose Direct or switch architecture.")
    payload = object_payload(batch.get("result_payload"))
    if architecture == "sliding" or (architecture is None and payload.get("architecture") == "jev-sliding-v1") or start_stage == "sliding":
        stages = grouping_matching_settings.active_stages()
        start_stage = "sliding" if start_stage == "direct" else start_stage
        if start_stage not in stages:
            raise ValueError("Requested grouping stage is temporarily disabled. Rerun from Adjacent.")
        trigger_ids = sorted({int(row["trigger_id"]) for row in repositories.list_grouping_items(db, int(batch["id"]))})
        checkpoints = copy.deepcopy(payload.get("stage_checkpoints") or {})
        previous = stages[stages.index(start_stage) - 1] if start_stage != stages[0] else None
        seed = validate_checkpoint(checkpoints.get(previous), trigger_ids) if previous else None
        if seed and seed.get("architecture") != "jev-sliding-v1":
            raise ValueError("Earlier results use legacy grouping. Rerun from Adjacent to use Sliding.")
        return {"architecture": "jev-sliding-v1", "resume_allowed": False, "rerun_start_stage": start_stage,
                "rerun_seed": seed, "stage_checkpoints": {key: value for key, value in checkpoints.items()
                    if key in stages and stages.index(key) < stages.index(start_stage)}}
    checkpoints = copy.deepcopy(payload.get("stage_checkpoints") or {})
    trigger_ids = sorted({int(row["trigger_id"]) for row in repositories.list_grouping_items(db, int(batch["id"]))})
    if start_stage == "direct" and "adjacent" not in checkpoints:
        prior = repositories.get_latest_successful_grouping_stage_script_run(db, batch_id=int(batch["id"]), stage_suffix="_adjacent")
        log = object_payload((prior or {}).get("stdout_log"))
        if isinstance(log.get("matched_groups"), list) and isinstance(log.get("remaining_trigger_ids"), list):
            checkpoints["adjacent"] = {"version": 1, "input_trigger_ids": log.get("input_trigger_ids"),
                "groups": log["matched_groups"], "remaining_trigger_ids": log["remaining_trigger_ids"],
                "adjacent_script_run_id": prior["id"], "notes": [f"Reused Adjacent Script Run #{prior['id']}."]}
    if start_stage == "expand" and "direct" not in checkpoints and batch.get("status") == "success":
        # Legacy summaries retain each group's source, allowing Expand alone to
        # discard only Expand output without dropping Adjacent/Direct groups.
        groups = payload.get("groups")
        if isinstance(groups, list) and all(group.get("source") for group in groups):
            kept = [group for group in groups if group["source"] != "jev_grouping_expand"]
            used = {value for group in kept for value in group["entry"] + group["exit"]}
            checkpoints["direct"] = {"version": 1, "input_trigger_ids": trigger_ids, "groups": kept,
                "remaining_trigger_ids": [value for value in trigger_ids if value not in used],
                "issues": payload.get("issues") or [],
                "open_entries": payload.get("open_entries") or [], "notes": [],
                "direct_script_run_id": batch.get("script_run_id")}
    previous_stage = {"direct": "adjacent", "expand": "direct"}.get(start_stage)
    seed = validate_checkpoint(checkpoints.get(previous_stage), trigger_ids) if previous_stage else None
    preserved = {key: value for key, value in checkpoints.items() if STAGES.index(key) < STAGES.index(start_stage)}
    return {"resume_allowed": False, "rerun_start_stage": start_stage,
            "rerun_seed": seed, "stage_checkpoints": preserved}


def options(db, batch, *, architecture=None):
    result = []
    stages = grouping_matching_settings.active_stages() if architecture == "sliding" else tuple(
        stage for stage in STAGES if stage != "expand" or grouping_matching_settings.EXPAND_ENABLED)
    for stage in stages:
        try:
            prepare(db, batch, stage, architecture=architecture)
            reason = None
        except ValueError as exc:
            reason = str(exc)
        result.append({"stage": stage, "enabled": reason is None, "reason": reason,
                       "stages": list(stages[stages.index(stage):])})
    return result
