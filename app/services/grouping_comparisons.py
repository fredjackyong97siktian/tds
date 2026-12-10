"""Shared-state Jev transport, bounded packing and durable typed comparison cache."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import time

from .. import repositories
from . import jev_matching, jev_pipeline

PROMPT_VERSION = "retail-visits-v2"
logger = logging.getLogger("tds.grouping_requests")
PAIR_CRITERIA = {
    "match": "The same customer or party clearly ENTERS in the earlier sequence and EXITS in the later sequence; the entire relevant event is that visit.",
    "partial_match": "A specific same customer or party clearly ENTERS earlier and EXITS later, but one or both triggers ALSO contain other customers or an additional entry/exit event.",
    "no_match": "Different people, or the same person without a valid earlier-entry/later-exit visit (for example two entries or two exits).",
    "uncertain": "Identity or movement direction cannot establish a valid visit. Do not guess.",
}
PAIR_RULES = (
    "Judge ONLY the two named ordered trigger sequences. Each may contain multiple customers, including "
    "simultaneous entry and exit. Compare EACH person, not just the primary actor. A shared background person "
    "counts only if they actually enter in the earlier sequence and exit in the later. Compare clothing, build, "
    "hair, footwear and carried items (items may change after shopping). Inspect all frames in sequence. "
    "Visual similarity or timestamps alone are NOT sufficient; require an earlier entry and later exit. "
    "Entry-signal presence confirms that SOMEONE entered, but does not identify every person and does not "
    "exclude another person exiting in that trigger. No signal does not imply exit. Use motion through the "
    "door, not a hardcoded left/right camera orientation. Never invent unseen details. "
    "Return uncertain when the relevant customer's direction or identity is unclear. "
)


def stamp(row):
    from .workflow_service import _coerce_datetime_value
    return _coerce_datetime_value(row.get("trigger_time"))


def clean_frames(row):
    return sorted([f for f in row.get("frames", []) if f.get("image_url") and f.get("status", "ok") == "ok"],
                  key=lambda f: int(f.get("index") or f.get("frame_index") or 0))


def fits(rows, settings, *, sliding=False):
    urls = {f["image_url"] for row in rows for f in clean_frames(row)}
    times = [stamp(row) for row in rows]
    return (len(urls) <= settings.max_images and len(rows) <= settings.max_triggers
            and all(times) and (not sliding or (max(times) - min(times)).total_seconds() <= settings.batch_minutes * 60))


def pair_job(a, b):
    a, b = sorted((a, b), key=lambda row: (stamp(row), int(row["trigger_id"])))
    return {"kind": "pair", "ids": [int(a["trigger_id"]), int(b["trigger_id"])], "context": {}}


def pack(jobs, by_id, settings, *, sliding=False):
    batch, ids = [], set()
    for job in jobs:
        following = ids | set(job["ids"])
        if batch and not fits([by_id[i] for i in sorted(following)], settings, sliding=sliding):
            yield batch
            batch, ids = [], set()
        if not fits([by_id[i] for i in job["ids"]], settings, sliding=sliding):
            raise ValueError("One comparison exceeds the image/trigger/time budget; adjust frames or settings.")
        batch.append(job)
        ids.update(job["ids"])
    if batch:
        yield batch


def question(job):
    ids = job["ids"]
    if job["kind"] == "adjacent":
        # Reuse the original question verbatim; only point it at its own shared sequences.
        candidates = job["candidates"]
        options = {f"candidate_{i + 1}": f"Candidate {i + 1}, trigger {value}, contains this same customer exiting; the other candidate does not."
                   for i, value in enumerate(candidates)}
        if len(candidates) == 2:
            options["both"] = "BOTH candidate sequences contain this same customer exiting: duplicate/overlapping exit triggers or repeated views of this exit."
        options["none"] = "Neither candidate clearly shows this entry customer exiting, or evidence is insufficient to identify a match."
        # The builder is shared with adjacent_request to avoid diverging wording.
        return {"type": "choice", "instructions": [
            {"entry": f"triggers.t{ids[0]}", "candidates": [f"triggers.t{i}" for i in candidates]},
            jev_pipeline.ADJACENT_INSTRUCTIONS], "criteria": options}
    if job["kind"] == "coverage":
        return {"type": "choice", "instructions": (
            f"Inspect triggers.t{ids[0]} and the established groups in this question: {json.dumps(job['context'])}. "
            "Do those groups account for EVERY visible door-crossing customer event in this trigger? "
            "Groups are established visits, not proof that no additional customer exists. Consider simultaneous entry/exit."),
            "criteria": {"fully_grouped": "All visible customer door events are clearly covered by the established visits.",
                         "partially_grouped": "Additional door-crossing customers or events remain outside these groups.",
                         "coverage_unknown": "Cannot establish that all customer events are covered."}}
    if job["kind"] == "customer_count":
        return {"type": "choice", "instructions": (
            f"Established visit: {json.dumps(job['context'])}. Inspect its entry and exit sequences. "
            "How many distinct customers belong to THIS matched visit? Count only visibly established members "
            "of the entering/exiting party; exclude background people and other visits at a shared trigger. "
            "Do not infer party size from entry credentials, receipts or the number of images. Choose unknown "
            "if the matched party cannot be separated or counted clearly."),
            "criteria": {"unknown": "Cannot reliably count the members of this particular matched visit.",
                         **{str(i): f"Exactly {i} visibly identified customers belong to this visit." for i in range(1, 9)},
                         "nine_plus": "At least nine visibly identified members belong to this visit."}}
    if job["kind"] == "relation":
        return {"type": "choice", "instructions": PAIR_RULES + (
            f"Proposed earlier-entry/later-exit pair: {job['pair']}. Established visits: {json.dumps(job['context'])}. "
            "The proposal shares a trigger with these visits. Determine whether the SAME exact physical visit is already "
            "represented, or a DISTINCT customer/visit is visually established. Do not merge connected triggers into one visit. "
            "Choose distinct_visit ONLY when different customer events at every shared trigger are visually identifiable. "
            "Choose same_visit only when the existing single entry and proposed single entry are the same trigger and the exits "
            "are repeated views of that same exit, not re-entry or a new visit."),
            "criteria": {"distinct_visit": "A separately identifiable customer visit, with different customer events at every shared trigger.",
                         "same_visit": "The same single-entry visit; the proposed exit is another view/trigger of the same customer's exit.",
                         "conflict": "Incompatible visit claims or the same event incorrectly assigned to different visits.",
                         "uncertain": "Cannot distinguish the shared customer events or prove this proposal."}}
    return {"type": "choice", "instructions": PAIR_RULES + f"Compare triggers.t{ids[0]} with triggers.t{ids[1]}. Are they a valid entry-then-exit visit?",
            "criteria": PAIR_CRITERIA}


class Comparisons:
    def __init__(self, db, *, batch_id, location_id, rows, settings):
        self.db, self.batch_id, self.location_id, self.settings = db, batch_id, location_id, settings
        self.rows = {int(row["trigger_id"]): row for row in rows}
        self.images, self.hashes, self.memory = OrderedDict(), {}, {}
        self.metrics = {"api_requests": 0, "image_submissions": 0, "questions": 0, "cache_hits": 0,
                        "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "duration_seconds": 0.0,
                        "matching_questions": 0,
                        "unreported_cost_requests": 0,
                        "successful_comparisons": 0, "failed_comparisons": 0, "uncertain_comparisons": 0}
        self.calls = []

    def image(self, url):
        if url in self.images:
            self.images.move_to_end(url)
            return self.images[url]
        value = jev_matching.download_image(url)
        self.hashes[url] = hashlib.sha256(value.encode()).hexdigest()
        self.images[url] = value
        while len(self.images) > self.settings.max_images * 2:
            self.images.popitem(last=False)
        return value

    def key(self, job):
        missing = list(dict.fromkeys(f["image_url"] for i in job["ids"] for f in clean_frames(self.rows[i]) if f["image_url"] not in self.hashes))
        if missing:
            with ThreadPoolExecutor(max_workers=min(6, len(missing))) as pool:
                for url, value in zip(missing, pool.map(jev_matching.download_image, missing)):
                    self.hashes[url] = hashlib.sha256(value.encode()).hexdigest()
                    self.images[url] = value
                    while len(self.images) > self.settings.max_images * 2:
                        self.images.popitem(last=False)
        evidence = []
        for i in job["ids"]:
            row = self.rows[i]
            frames = []
            for frame in clean_frames(row):
                url = frame["image_url"]
                if url not in self.hashes:
                    self.image(url)
                frames.append({"hash": self.hashes[url], "index": frame.get("index") or frame.get("frame_index"),
                               "sample_time": str(frame.get("sample_time"))})
            evidence.append({"id": i, "time": str(stamp(row)), "frames": frames,
                             "has_signal": row.get("phone_entry_id") is not None or row.get("credit_card_entry_id") is not None})
        # Alias models are scoped to this batch, not reused indefinitely across historical batches.
        scope = None if self.settings.model[-8:].isdigit() else self.batch_id
        material = {"evidence": evidence, "model": self.settings.model, "scope": scope,
                    "prompt": PROMPT_VERSION, "question": question(job), "visit_minutes": self.settings.visit_minutes}
        return "grouping_cmp_" + hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode()).hexdigest()

    def evaluate(self, jobs, run_id, stage):
        if any(job["kind"] in {"coverage", "customer_count"} for job in jobs):
            raise ValueError("Coverage and customer-count API questions are disabled.")
        results, seen = [], set()
        # Prepare/download only one bounded batch at a time, not the whole period.
        for planned in pack(jobs, self.rows, self.settings, sliding=stage == "sliding"):
            missing = []
            for job in planned:
                key = self.key(job)
                if key in seen:
                    continue
                seen.add(key)
                cached = self.memory.get(key)
                if cached is None and self.settings.cache_enabled:
                    value = repositories.get_app_setting(self.db, key)
                    if value:
                        try:
                            saved = json.loads(value)
                            if 0 <= time.time() - saved.get("saved_at", 0) < self.settings.cache_hours * 3600:
                                candidate = saved.get("answer")
                                checked = jev_pipeline.read_choice({"answers": {"saved": {**candidate, "type": "choice"}}}, "saved", set(question(job)["criteria"]))
                                if checked["choice"] not in {"uncertain", "coverage_unknown"}:
                                    cached = {**candidate, **checked}
                        except (ValueError, TypeError, AttributeError):
                            cached = None
                if cached is not None:
                    results.append((job, {**cached, "cached": True}))
                    self.metrics["cache_hits"] += 1
                else:
                    missing.append({**job, "cache_key": key})
            if missing:
                fresh = self._request(missing, run_id, stage)
                for job, answer in fresh:
                    self.memory[job["cache_key"]] = answer
                results.extend(fresh)
        for _job, answer in results:
            if _job.get("cache_key"):
                self.memory[_job["cache_key"]] = answer
            key = "failed_comparisons" if answer.get("error") else "uncertain_comparisons" if answer.get("choice") in {"uncertain", "coverage_unknown"} else "successful_comparisons"
            self.metrics[key] += 1
        return results

    def _request(self, jobs, run_id, stage):
        ids = sorted({i for job in jobs for i in job["ids"]}, key=lambda i: (stamp(self.rows[i]), i))
        source_urls = list(dict.fromkeys(f["image_url"] for i in ids for f in clean_frames(self.rows[i])))
        urls, references, unique = [], {}, {}
        for url in source_urls:
            value = self.image(url)
            digest = hashlib.sha256(value.encode()).hexdigest()
            if digest not in unique:
                urls.append(url)
                unique[digest] = f"image_{len(urls)}"
            references[url] = unique[digest]
        sequences = {}
        # Each image is inserted once in state.images; sequences reference image numbers.
        for i in ids:
            row = self.rows[i]
            sequences[f"t{i}"] = {"trigger_id": i, "trigger_time": str(stamp(row)),
                "has_entry_signal": row.get("phone_entry_id") is not None or row.get("credit_card_entry_id") is not None,
                "frames": [{"frame_index": f.get("index") or f.get("frame_index"), "sample_time": str(f.get("sample_time") or ""),
                            "image_reference": f"images.{references[f['image_url']]}"} for f in clean_frames(row)]}
        body = {"model": self.settings.model, "state": {"triggers": sequences,
            "images": {f"image_{index + 1}": {"type": "image_url", "image_url": {"url": self.image(url)}} for index, url in enumerate(urls)}},
            "questions": {f"q{index}": question(job) for index, job in enumerate(jobs)}}
        details = {"batch_id": self.batch_id, "script_run_id": run_id, "stage": stage, "trigger_ids": ids,
            "stage_label": "Slide" if stage == "sliding" else stage.title(),
            "first_trigger_time": str(stamp(self.rows[ids[0]])), "last_trigger_time": str(stamp(self.rows[ids[-1]])),
            "batch_duration_seconds": (stamp(self.rows[ids[-1]]) - stamp(self.rows[ids[0]])).total_seconds(),
            "trigger_count": len(ids), "image_count": len(urls), "question_count": len(jobs), "model": self.settings.model,
            "trigger_sequences": sequences, "image_hashes": {url: self.hashes[url] for url in urls}}
        started = time.monotonic()
        response = None
        sent = False
        try:
            if len(json.dumps(body).encode()) > jev_matching.MAX_BODY_BYTES:
                raise ValueError("Context body too large")
            self.metrics["api_requests"] += 1
            self.metrics["image_submissions"] += len(urls)
            self.metrics["questions"] += len(jobs)
            self.metrics["matching_questions"] += sum(job["kind"] in {"adjacent", "pair"} for job in jobs)
            sent = True
            logger.info("Grouping batch_id=%s stage=%s script_run_id=%s sending triggers=%s images=%s questions=%s",
                        self.batch_id, details["stage_label"], run_id, ids, len(urls), len(jobs))
            response, meta = jev_pipeline.logged_call(self.db, run_id, body, urls, description=f"Jev batched {details['stage_label']} matching", max_attempts=1)
            usage = meta.get("raw_usage") or response.get("usage") or {}
            self.metrics["input_tokens"] += int(usage.get("input_tokens") or 0)
            self.metrics["output_tokens"] += int(usage.get("output_tokens") or 0)
            self.metrics["cost_usd"] += float(usage.get("cost") or 0)
            if usage.get("cost") is None:
                self.metrics["unreported_cost_requests"] += 1
            details.update(status="success", usage=usage, resolved_model=response.get("model"))
            result = []
            for index, job in enumerate(jobs):
                try:
                    answer = jev_pipeline.read_choice(response, f"q{index}", set(question(job)["criteria"]))
                    answer.update(model=response.get("model") or self.settings.model, source_stage=stage)
                    self.memory[job["cache_key"]] = answer
                    # Never persist malformed, refused or uncertain outcomes as reusable negatives.
                    if answer["choice"] not in {"uncertain", "coverage_unknown"}:
                        if self.settings.cache_enabled:
                            repositories.set_app_setting(self.db, job["cache_key"], json.dumps({"saved_at": time.time(), "answer": answer}))
                    result.append((job, answer))
                except ValueError as exc:
                    result.append((job, {"choice": "uncertain", "error": str(exc)}))
            details["results"] = [{"kind": job["kind"], "trigger_ids": job["ids"], **answer} for job, answer in result]
            return result
        except Exception as exc:
            if sent and response is None:
                self.metrics["unreported_cost_requests"] += 1
            details.update(status="failed", error=str(exc))
            message = str(exc).lower()
            refusal = any(term in message for term in ("high risk", "refus", "safety", "moderation", "content policy", "forbidden", "not allowed"))
            context_error = not refusal and any(term in message for term in (
                "context length", "context window", "context limit", "maximum context", "413", "too large", "token limit", "payload limit"))
            if context_error and len(jobs) > 1:
                details["duration_seconds"] = round(time.monotonic() - started, 3)
                midpoint = len(jobs) // 2
                return self._request(jobs[:midpoint], run_id, stage) + self._request(jobs[midpoint:], run_id, stage)
            return [(job, {"choice": "uncertain", "error": str(exc)}) for job in jobs]
        finally:
            details.setdefault("duration_seconds", round(time.monotonic() - started, 3))
            self.metrics["duration_seconds"] += details["duration_seconds"]
            self.calls.append(details)
            repositories.merge_script_run_stdout_fields(self.db, run_id, {"comparison_requests": [call for call in self.calls if call["script_run_id"] == run_id], "comparison_totals": dict(self.metrics)})
