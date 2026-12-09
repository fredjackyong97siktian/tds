"""Python-owned Adjacent -> Sliding -> bidirectional Expand grouping."""
from datetime import timedelta
from itertools import combinations
import json
import hashlib
import logging
import time

from .. import repositories
from . import grouping_matching_settings as config
from . import grouping_comparisons as comparison

VERSION = "jev-sliding-v1"
STAGES = ("adjacent", "sliding", "expand")
logger = logging.getLogger("tds.grouping_stages")
STAGE_LABELS = {"adjacent": "Adjacent", "sliding": "Slide", "expand": "Expand"}


def sliding_windows(rows, settings):
    rows = sorted(rows, key=lambda row: (comparison.stamp(row), int(row["trigger_id"])))
    index = 0
    while index < len(rows):
        window = []
        for row in rows[index:]:
            if not comparison.fits([*window, row], settings, sliding=True):
                break
            window.append(row)
        if not window:
            raise ValueError("A trigger exceeds the Sliding image budget; reduce frames or increase the image cap.")
        yield window
        if index + len(window) >= len(rows):
            break
        # A small/time-limited batch must always advance, even with large overlap.
        index += max(1, len(window) - min(settings.overlap, len(window) - 1))


def valid_pair(a, b, settings, window_end):
    first, last = comparison.stamp(a), comparison.stamp(b)
    return first is not None and last is not None and first < last < window_end and (last - first).total_seconds() <= settings.visit_minutes * 60


def expand_jobs(rows, coverage, groups, settings, window_end):
    rows = sorted(rows, key=lambda row: (comparison.stamp(row), int(row["trigger_id"])))
    existing = {(group["entry"][0], exit_id) for group in groups for exit_id in group["exit"]}
    seen, jobs = set(), []
    for index, row in enumerate(rows):
        if coverage.get(int(row["trigger_id"])) == "fully_grouped":
            continue
        neighbours = rows[max(0, index - settings.expand_before):index] + rows[index + 1:index + 1 + settings.expand_after]
        for other in neighbours:
            a, b = sorted((row, other), key=lambda item: comparison.stamp(item))
            pair = (int(a["trigger_id"]), int(b["trigger_id"]))
            if pair in seen or pair in existing or not valid_pair(a, b, settings, window_end):
                continue
            seen.add(pair)
            jobs.append(comparison.pair_job(a, b))
    return jobs


def group_context(groups):
    return [{"entry": group["entry"], "exit": group["exit"], "partial_match": bool(group.get("partial_match"))} for group in groups]


def accept_pairs(engine, proposals, groups, run_id, stage, notes):
    """Never union connected components; shared events need their own visual check."""
    threshold = engine.settings.pair_min_probability
    for job, answer in proposals:
        if job["kind"] != "pair" or answer.get("choice") not in {"match", "partial_match"}:
            continue
        score = answer["probabilities"][answer["choice"]]
        if score < threshold:
            notes.append(f"{stage}: pair {job['ids']} left unresolved below verification probability {threshold}.")
            continue
        a, b = job["ids"]
        if any(a in group["entry"] and b in group["exit"] for group in groups):
            continue
        overlaps = [group for group in groups if {a, b} & set(group["entry"] + group["exit"])]
        relation = None
        if overlaps:
            ids = sorted({a, b} | {i for group in overlaps for i in group["entry"] + group["exit"]},
                         key=lambda i: (comparison.stamp(engine.rows[i]), i))
            check = {"kind": "relation", "ids": ids, "pair": [a, b], "context": group_context(overlaps)}
            try:
                results = engine.evaluate([check], run_id, stage)
                relation = results[0][1] if results else {}
            except ValueError:
                relation = {}
            choice = relation.get("choice")
            if choice not in {"distinct_visit", "same_visit"} or relation.get("probabilities", {}).get(choice, 0) < threshold:
                notes.append(f"{stage}: shared pair {[a, b]} held unresolved; separate customer events were not established.")
                continue
            if choice == "same_visit":
                if len(overlaps) == 1 and overlaps[0]["entry"] == [a]:
                    overlaps[0]["exit"] = sorted(set(overlaps[0]["exit"] + [b]))
                    overlaps[0].setdefault("additional_exit_checks", []).append({"stage": stage, "answer": answer, "relation": relation})
                continue
        groups.append({"group_id": max([int(g["group_id"]) for g in groups] or [0]) + 1,
            "entry": [a], "exit": [b], "source": f"jev_grouping_{stage}", "score": score,
            "entry_has_identity": engine.rows[a].get("phone_entry_id") is not None or engine.rows[a].get("credit_card_entry_id") is not None,
            "total_customer": 0, "customer_count_status": "unknown", "partial_match": answer["choice"] == "partial_match" or bool(overlaps),
            "verified": True, "verification": {"confidence": score, "error": None, "jev_decision": answer},
            "jev_decision": answer, "shared_event_verification": relation,
            "shared_trigger_ids": sorted({a, b} & {i for g in overlaps for i in g["entry"] + g["exit"]}),
            "reason": f"Jev selected {answer['choice']} for ordered entry {a} and exit {b}; probability {score:.2f}."})


def coverage_for(engine, groups, run_id, stage):
    used = {i for group in groups for i in group["entry"] + group["exit"]}
    coverage = {i: "coverage_unknown" if i in used else "unresolved" for i in engine.rows}
    jobs = []
    for i in sorted(used):
        related = [g for g in groups if i in g["entry"] + g["exit"]]
        ids = [i, *sorted({v for g in related for v in g["entry"] + g["exit"]} - {i})]
        if comparison.fits([engine.rows[v] for v in ids], engine.settings, sliding=stage == "sliding"):
            jobs.append({"kind": "coverage", "ids": ids, "context": group_context(related)})
    for group in groups:
        ids = group["entry"] + group["exit"]
        if comparison.fits([engine.rows[i] for i in ids], engine.settings, sliding=stage == "sliding"):
            jobs.append({"kind": "customer_count", "ids": ids, "context": group_context([group]), "group_id": group["group_id"]})
    for job, answer in engine.evaluate(jobs, run_id, stage):
        choice = answer.get("choice")
        if job["kind"] == "customer_count":
            group = next(group for group in groups if group["group_id"] == job["group_id"])
            known = choice in {str(i) for i in range(1, 9)} | {"nine_plus"} and answer.get("probabilities", {}).get(choice, 0) >= engine.settings.pair_min_probability
            group["total_customer"] = (9 if choice == "nine_plus" else int(choice)) if known else 0
            group["customer_count_status"] = "lower_bound" if known and choice == "nine_plus" else "verified" if known else "unknown"
            continue
        if choice in {"fully_grouped", "partially_grouped"} and answer.get("probabilities", {}).get(choice, 0) >= engine.settings.pair_min_probability:
            coverage[job["ids"][0]] = choice
    return coverage


def run(db, *, batch_id):
    from . import workflow_service as workflow, grouping_rerun

    run_started = time.monotonic()
    settings = config.load(db)
    batch = repositories.get_grouping_batch(db, batch_id)
    payload = grouping_rerun.object_payload(batch.get("result_payload"))
    workflow._refresh_grouping_item_frame_payloads(db, batch=batch)
    items = {int(item["trigger_id"]): item for item in repositories.list_grouping_items(db, batch_id)}
    frame_version = hashlib.sha256(json.dumps({i: item.get("frame_payload") for i, item in sorted(items.items())},
                                              sort_keys=True, default=str).encode()).hexdigest()
    excluded = repositories.list_confirmed_non_customer_trigger_ids(db, list(items))
    rows, issues, pending = [], [], []
    for trigger_id, item in items.items():
        if trigger_id in excluded:
            continue
        trigger = repositories.get_trigger(db, trigger_id)
        if int(trigger.get("location_id", batch["location_id"])) != int(batch["location_id"]):
            raise ValueError("Grouping trigger belongs to another location.")
        if trigger.get("motion_person_present") in (False, 0):
            excluded.add(trigger_id)
            continue
        frames = workflow._first_trigger_frame_payload((item.get("frame_payload") or {}).get("frames") or [],
                                                       limit=workflow._grouping_frames_per_trigger(db))
        row = {**trigger, "trigger_id": trigger_id, "frames": frames}
        if not comparison.clean_frames(row):
            terminal, count = workflow._confirm_trigger_frame_retrieval_terminal(db, trigger_id)
            (issues if terminal and not count else pending).append(trigger_id)
            continue
        if comparison.stamp(row) is None:
            issues.append(trigger_id)
            continue
        rows.append(row)
    rows.sort(key=lambda row: (comparison.stamp(row), int(row["trigger_id"])))
    if not rows:
        raise ValueError("No trigger frame images are available for Jev grouping.")
    if not repositories._column_exists(db, repositories._table("filter_grouping_item"), "membership_key"):
        raise ValueError("Shared-trigger grouping requires the membership_key migration before running.")
    end = workflow._coerce_datetime_value(batch["window_end"])
    if end is None:
        raise ValueError("Grouping period end is required.")
    rows = [row for row in rows if comparison.stamp(row) < end]
    engine = comparison.Comparisons(db, batch_id=batch_id, location_id=batch["location_id"], rows=rows, settings=settings)
    groups, notes, checkpoints, stage_stats = [], [], {}, {}
    coverage = {i: "unresolved" for i in engine.rows}
    start_stage = payload.get("rerun_start_stage") or "adjacent"
    if start_stage == "direct":
        start_stage = "sliding"  # Compatibility with old clients; never call MiMo in this architecture.
    if start_stage not in STAGES:
        raise ValueError("Invalid Jev grouping starting stage.")
    if start_stage != "adjacent":
        seed = grouping_rerun.validate_checkpoint(payload.get("rerun_seed"), sorted(items))
        if seed.get("architecture") != VERSION:
            raise ValueError("Legacy checkpoints cannot seed Sliding. Rerun from Adjacent first.")
        if seed.get("input_frame_version") != frame_version:
            raise ValueError("Trigger frames changed. Rerun from Adjacent first.")
        if seed.get("matching_settings") != settings.model_dump():
            raise ValueError("Grouping settings changed. Rerun from Adjacent first.")
        if any(i not in engine.rows for group in seed["groups"] for i in group["entry"] + group["exit"]):
            raise ValueError("Retained groups no longer have usable frames. Rerun from Adjacent first.")
        groups = seed["groups"]
        coverage.update({int(i): value for i, value in seed.get("coverage", {}).items()})
        checkpoints = payload.get("stage_checkpoints") or {}
    model_label = "openrouter-" + settings.model.removeprefix("typesafe/")
    summary_run = workflow._create_gemini_script_run(db, session_id=None, trigger_id=None,
        script_name="grouping", model_name=f"{model_label}_grouping_summary",
        runner_payload={"batch_id": batch_id, "location_id": batch["location_id"], "architecture": VERSION})
    repositories.update_grouping_batch(db, batch_id, {"script_run_id": summary_run})
    for stage in STAGES[STAGES.index(start_stage):]:
        logger.info("Grouping batch_id=%s stage=%s started model=%s", batch_id, STAGE_LABELS[stage], settings.model)
        run_id = workflow._create_gemini_script_run(db, session_id=None, trigger_id=None,
            script_name="grouping", model_name=f"{model_label}_grouping_{stage}",
            runner_payload={"batch_id": batch_id, "location_id": batch["location_id"], "stage": stage,
                            "parent_script_run_id": summary_run, "model": settings.model, "architecture": VERSION})
        previous_count, started = len(groups), time.monotonic()
        before_metrics = dict(engine.metrics)
        try:
            if stage == "adjacent":
                checks = workflow._plan_grouping_adjacent_checks(rows)
                jobs = [{"kind": "adjacent", "ids": [check["entry_id"], *[int(c["trigger_id"]) for c in check["candidates"]]],
                         "candidates": [int(c["trigger_id"]) for c in check["candidates"]], "context": {}} for check in checks]
                answers = engine.evaluate(jobs, run_id, stage)
                consumed = set()
                for job, answer in answers:
                    choice = answer.get("choice")
                    exits = job["candidates"] if choice == "both" else [job["candidates"][int(choice.split("_")[-1]) - 1]] if str(choice).startswith("candidate_") else []
                    a = job["ids"][0]
                    if exits and not ({a, *exits} & consumed) and all(valid_pair(engine.rows[a], engine.rows[b], settings, end) for b in exits):
                        consumed.update([a, *exits])
                        groups.append({"group_id": len(groups) + 1, "entry": [a], "exit": exits,
                            "score": answer["confidence"], "source": "jev_grouping_adjacent", "entry_has_identity": True,
                            "total_customer": 0, "customer_count_status": "unknown", "verified": True, "jev_decision": answer,
                            "verification": {"confidence": answer["confidence"], "error": None},
                            "reason": f"Jev Adjacent selected {choice}."})
                    elif exits:
                        notes.append(f"Adjacent entry {a}: conflicting consumed trigger or visit duration; left unresolved.")
            elif stage == "sliding":
                eligible = [row for row in rows if coverage.get(int(row["trigger_id"])) != "fully_grouped"]
                for window in sliding_windows(eligible, settings):
                    existing = {(g["entry"][0], b) for g in groups for b in g["exit"]}
                    jobs = [comparison.pair_job(a, b) for a, b in combinations(window, 2)
                            if valid_pair(a, b, settings, end) and (int(a["trigger_id"]), int(b["trigger_id"])) not in existing]
                    accept_pairs(engine, engine.evaluate(jobs, run_id, stage), groups, run_id, stage, notes)
            else:
                jobs = expand_jobs(rows, coverage, groups, settings, end)
                accept_pairs(engine, engine.evaluate(jobs, run_id, stage), groups, run_id, stage, notes)
            coverage = coverage_for(engine, groups, run_id, stage)
            stage_stats[stage] = {key: engine.metrics[key] - before_metrics[key] for key in engine.metrics}
            stage_stats[stage].update(groups_resolved=len(groups) - previous_count,
                                      duration_seconds=round(time.monotonic() - started, 3))
            logger.info("Grouping batch_id=%s stage=%s finished groups=%s requests=%s questions=%s cache_hits=%s failed=%s duration=%.2fs",
                        batch_id, STAGE_LABELS[stage], stage_stats[stage]["groups_resolved"], stage_stats[stage]["api_requests"],
                        stage_stats[stage]["questions"], stage_stats[stage]["cache_hits"],
                        stage_stats[stage]["failed_comparisons"], stage_stats[stage]["duration_seconds"])
            checkpoint = {"version": 1, "architecture": VERSION, "input_frame_version": frame_version,
                "matching_settings": settings.model_dump(), "input_trigger_ids": sorted(items),
                "groups": groups, "remaining_trigger_ids": [i for i in engine.rows if coverage[i] != "fully_grouped"],
                "coverage": coverage, "issues": issues, "notes": notes}
            checkpoints[stage] = json.loads(json.dumps(checkpoint, default=str))
            repositories.update_grouping_batch(db, batch_id, {"result_payload": {
                **payload, "architecture": VERSION, "stage_checkpoints": checkpoints}})
            failed = stage_stats[stage]["failed_comparisons"] > 0
            repositories.finish_script_run(db, run_id, status="failed" if failed else "success",
                stderr_log="Some comparisons failed; affected triggers remain unresolved." if failed else "",
                stdout_log=repositories.merge_script_run_stdout_fields(db, run_id, {
                    "stage_metrics": stage_stats[stage], "matched_groups": groups[previous_count:], "coverage": coverage}))
        except Exception as exc:
            logger.exception("Grouping batch_id=%s stage=%s failed", batch_id, STAGE_LABELS[stage])
            repositories.finish_script_run(db, run_id, status="failed", stderr_log=str(exc),
                stdout_log=repositories.merge_script_run_stdout_fields(db, run_id, {"error": str(exc)}))
            repositories.finish_script_run(db, summary_run, status="failed", stderr_log=str(exc), stdout_log="")
            raise
    used = {i for g in groups for i in g["entry"] + g["exit"]}
    open_ids = {int(row["trigger_id"]) for row in rows if int(row["trigger_id"]) not in used
                and (row.get("phone_entry_id") is not None or row.get("credit_card_entry_id") is not None)}
    unknown = set(engine.rows) - used - open_ids
    unknown.update(pending)
    summary = {"architecture": VERSION, "batch_id": batch_id, "location_id": batch["location_id"],
        "period_code": batch.get("period_code"), "window_start": str(batch["window_start"]), "window_end": str(end),
        "groups": groups, "open_entries": sorted(open_ids), "unknown": sorted(unknown), "issues": issues,
        "excluded_non_customer_trigger_ids": sorted(excluded), "coverage": coverage, "notes": notes,
        "stage_checkpoints": checkpoints, "rerun_start_stage": start_stage,
        "diagnostics": {"architecture": VERSION, "model": settings.model, "settings": settings.model_dump(),
            "stages": stage_stats, "totals": engine.metrics, "trigger_count": len(rows),
            "total_processing_duration_seconds": round(time.monotonic() - run_started, 3),
            "coverage_counts": {kind: list(coverage.values()).count(kind) for kind in ("unresolved", "partially_grouped", "fully_grouped", "coverage_unknown")}}}
    return summary, {"provider": "tds_api_openrouter", "model": settings.model, **engine.metrics}, summary_run
