"""Persist display-only unknown counts when grouping or person evidence changes."""
import json
import logging

logger = logging.getLogger(__name__)


def trigger_ids(values):
    if not isinstance(values, list):
        return set()
    found = set()
    for value in values:
        if isinstance(value, dict):
            value = value.get("trigger_id", value.get("entry_trigger_id", value.get("id")))
        if isinstance(value, bool):
            continue
        try:
            number = int(value)
            if number > 0:
                found.add(number)
        except (TypeError, ValueError):
            pass
    return found


def result_trigger_ids(payload):
    if not isinstance(payload, dict):
        return set()
    result = set()
    for key in ("open_entries", "unknown", "issues", "excluded_non_customer_trigger_ids"):
        result.update(trigger_ids(payload.get(key)))
    groups = payload.get("groups")
    for group in groups if isinstance(groups, list) else []:
        if isinstance(group, dict):
            result.update(trigger_ids(group.get("entry")))
            result.update(trigger_ids(group.get("exit")))
    return result


def refresh_for_triggers(db, references):
    try:
        return _refresh_for_triggers(db, references)
    except Exception:
        db.rollback()
        logger.exception("Could not refresh saved grouping display counts for triggers=%s", sorted(references))
        return 0


def _refresh_for_triggers(db, references):
    from .. import repositories

    if not references:
        return 0
    rows = repositories.list_grouping_summary_refresh_candidates(db, sorted(references))
    all_ids = {value for row in rows for value in result_trigger_ids(row.get("result_payload"))}
    excluded = repositories.list_confirmed_non_customer_trigger_ids(db, sorted(all_ids))
    grouped = repositories.list_completed_grouping_trigger_ids(db, sorted(all_ids))
    changed = 0
    for row in rows:
        payload = row.get("result_payload")
        if not isinstance(payload, dict):
            continue
        relevant = result_trigger_ids(payload)
        diagnostics = payload.get("diagnostics") or {}
        expand = (diagnostics.get("expand") or {}) if isinstance(diagnostics, dict) else {}
        saved = trigger_ids(payload.get("excluded_non_customer_trigger_ids"))
        if isinstance(expand, dict):
            saved.update(trigger_ids(expand.get("excluded_non_customer_trigger_ids")))
        non_customers = saved | (excluded & relevant)
        unknown = trigger_ids(payload.get("unknown"))
        remaining = unknown - non_customers - grouped
        display = {"version": 1, "unknown_count": len(remaining),
                   "unknown_trigger_ids": sorted(remaining),
                   "resolved_trigger_ids": sorted(unknown & grouped),
                   "excluded_non_customer_trigger_ids": sorted(non_customers)}
        if display != payload.get("result_display"):
            repositories.save_grouping_result_display(db, int(row["id"]), display)
            changed += 1
    return changed


def refresh_completed_batch(db, batch):
    payload = batch.get("result_payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return 0
    return refresh_for_triggers(db, result_trigger_ids(payload))
