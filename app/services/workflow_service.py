from __future__ import annotations
import base64
import http.client
import json
import logging
import math
import mimetypes
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as _FutureTimeoutError
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from io import BytesIO
from os.path import basename, splitext
from pathlib import Path
from collections.abc import Callable
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import (
    HTTPDigestAuthHandler,
    HTTPPasswordMgrWithDefaultRealm,
    Request,
    build_opener,
    urlopen,
)
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import cv2
from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.orm import Session
from PIL import Image

from ..config import settings
from ..crypto import decrypt_secret
from .. import repositories
from ..db import TransactionalSessionLocal, VectorSessionLocal, transactional_engine
from ..spaces import (
    generate_presigned_download_url,
    generate_public_object_url,
    is_spaces_configured,
    is_spaces_public_read_enabled,
    upload_private_file,
)
from .. import vector_repositories
from . import jev_pipeline, retrieval_lease
from ..storage import (
    alert_tmp_video_path,
    build_spaces_object_key,
    guess_media_type,
    gallery_state_path as build_private_gallery_state_path,
    processed_video_spaces_key,
    source_video_spaces_key,
    session_logs_root,
    session_root,
    tmp_media_root,
    tmp_trigger_root,
    trigger_gallery_state_path,
    trigger_processed_root,
    trigger_tmp_video_path,
    session_tmp_video_path,
)


UTC = timezone.utc
SCRIPT_RUN_COMMAND_REDACTED = "[redacted]"
# Written to stderr_log by reconcile_running_remote_analysis_script_runs()
# when it force-fails a script_run stuck 'running' too long (see
# runpod_stale_running_script_run_seconds). A late webhook/status poll can
# still arrive after that and carry a genuinely valid result - the
# per-script-type finalize functions check for this exact prefix to allow
# that late result to overwrite the force-fail rather than discarding it, but
# only once: once a real finalize (from either path) overwrites stderr_log
# with the real remote_result, a duplicate webhook delivery no longer sees
# this prefix and correctly treats the row as already processed.
STALE_RUNNING_FORCE_FAIL_STDERR_PREFIX = "Force-failed: stuck at status='running'"
logger = logging.getLogger("tds.workflow_service")
KIOSK_OWNERSHIP_MIN_MARGIN_SECONDS = 10.0
NO_KIOSK_VIDEO_REASON = "No kiosk video was queued because no paid transactions were found inside the session window."
DEFAULT_FILTER_FACTORS: dict[str, dict[str, Any]] = {
    "long_stay_low_purchase": {"enabled": True},
    "prolonged_scan_low_purchase": {"enabled": True},
    "transaction_issue_low_purchase": {"enabled": True},
    "multiple_transaction_issues": {"enabled": True},
    "multiple_minus_button_alert": {"enabled": True},
    "carry_item_signal": {"enabled": True},
    "country_code_check": {"enabled": True},
    "unusual_group_size": {"enabled": True},
    "customer_risk_history": {"enabled": False},
}
GEMINI_COSTS_PER_1M_TOKENS_USD: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50, "cached_input": 0.03},
    "gemini-3.5-flash": {"input": 1.50, "output": 9.00, "cached_input": 0.15},
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50, "cached_input": 0.025},
    "gemini-3-flash-preview": {"input": 0.50, "output": 3.00, "cached_input": 0.05},
    "gemini-3.7-flash": {"input": 0.75, "output": 3.75, "cached_input": 0.075},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40, "cached_input": 0.025},
}
DEFAULT_RUNPOD_SERVERLESS_COST_PER_SECOND_USD = 0.69 / 3600


@dataclass
class ScriptExecutionResult:
    script_run_id: int
    script_name: str
    model_name: str | None
    status: str
    command: list[str]
    stdout: str
    stderr: str
    runner_job_id: str | None = None
    message: str | None = None


class GeminiKioskSummaryError(RuntimeError):
    def __init__(self, message: str, *, diagnostics: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.diagnostics = dict(diagnostics or {})


def get_script_run_details(db: Session, script_run_id: int) -> dict[str, Any]:
    record = repositories.get_script_run(db, script_run_id)
    if not record:
        raise ValueError(f"Script run {script_run_id} was not found.")
    return _build_script_run_details(record)


def stop_script_run_now(db: Session, script_run_id: int) -> dict[str, Any]:
    """The dashboard's Stop button - manually forces a stuck 'running'
    script_run to a terminal state instead of waiting on the 240s hard
    deadline / 900s worker force-kill / next redeploy's startup sweep to
    eventually catch it. This is a DB-only override: it does not kill
    whatever process or RunPod job is actually behind the row, if anything
    still is - it only stops the system from waiting on/trusting it further.
    """
    record = repositories.get_script_run(db, script_run_id)
    if not record:
        raise ValueError(f"Script run {script_run_id} was not found.")
    stopped_count = repositories.force_stop_script_run(db, script_run_id)
    if stopped_count == 0:
        raise ValueError(f"Script run {script_run_id} is '{record.get('status')}', not 'running' - nothing to stop.")
    result: dict[str, Any] = {"ok": True, "script_run_id": script_run_id, "batch_id": None}
    # grouping's adjacent/direct/repair stages all stamp runner_payload.batch_id
    # (see _run_grouping_adjacent_pass, start_grouping_analysis_job) - if this
    # was one of those and its batch is still sitting at running/dispatching
    # because of it, mark the batch 'issue' too so it's not left showing
    # "running" with nothing behind it anymore. Deliberately does NOT also
    # reset it to 'pending' - stopping is not the same as asking for a retry.
    if str(record.get("script_name") or "") == "grouping":
        runner_payload = record.get("runner_payload")
        batch_id = runner_payload.get("batch_id") if isinstance(runner_payload, Mapping) else None
        if batch_id is not None:
            try:
                batch = repositories.get_grouping_batch(db, int(batch_id))
            except Exception:
                batch = None
            if batch and str(batch.get("status") or "").strip().lower() in {"pending", "dispatching", "running"}:
                issue_reason = "Manually stopped by user via the Script Run Stop button."
                repositories.update_grouping_batch(
                    db,
                    int(batch_id),
                    {
                        "status": "issue",
                        "issue_reason": issue_reason,
                        "finished_at": datetime.now(UTC),
                    },
                )
                # Without this, any trigger_frame_asset this batch's dispatch had
                # already flipped to 'processing' (mark_grouping_batch_frame_assets_
                # processing, at dispatch start) is stranded there forever - Stop
                # goes straight to a terminal 'issue' status, so the automatic
                # orphan-recovery path (force_recover_killed_grouping_batch, which
                # does call this) never sees this batch as dispatching/running and
                # never runs. A 'processing' row is neither 'retrieved' (so
                # requeue_incomplete_trigger_frame_assets_in_window can't touch it
                # either) nor a terminal status has_pending_trigger_frame_retrieval_
                # in_window accepts - it silently blocks every future window whose
                # carry-forward buffer overlaps its trigger_time, indefinitely.
                # Confirmed live: 4 triggers stuck this way after stopping batch 192
                # blocked the next period's window from ever completing.
                repositories.mark_grouping_batch_frame_assets_retrieved(db, int(batch_id), error=issue_reason)
                result["batch_id"] = int(batch_id)
    return result


def get_script_run_details_by_runner_job_id(db: Session, runner_job_id: str) -> dict[str, Any]:
    record = repositories.get_script_run_by_runner_job_id(db, runner_job_id)
    if not record:
        raise ValueError(f"Script run with runner job id {runner_job_id} was not found.")
    return _build_script_run_details(record)


def list_script_run_details(
    db: Session,
    limit: int = 100,
    *,
    offset: int = 0,
    script_name: str | None = None,
    script_type: str | None = None,
    model_name: str | None = None,
) -> list[dict[str, Any]]:
    return [
        _build_script_run_details(record)
        for record in repositories.list_script_runs(
            db,
            limit=limit,
            offset=offset,
            script_name=script_name,
            script_type=script_type,
            model_name=model_name,
        )
    ]


def get_latest_script_run_details_for_session(
    db: Session,
    session_id: int,
    *,
    script_name: str | None = None,
) -> dict[str, Any]:
    record = repositories.get_latest_script_run_for_session(db, session_id, script_name=script_name)
    if not record:
        scope = f" and script {script_name}" if script_name else ""
        raise ValueError(f"Script run for session {session_id}{scope} was not found.")
    return _build_script_run_details(record)


def get_latest_script_run_details_for_video_asset(
    db: Session,
    video_asset_id: int,
) -> dict[str, Any]:
    record = repositories.get_latest_script_run_for_video_asset(db, video_asset_id)
    if not record:
        raise ValueError(f"Script run for video asset {video_asset_id} was not found.")
    return _build_script_run_details(record)


def get_session_pipeline_log_details(db: Session, session_id: int) -> dict[str, Any]:
    session = repositories.get_session(db, session_id)
    session_videos = repositories.list_session_video_assets(db, session_id=session_id)

    entry_videos = [row for row in session_videos if str(row.get("section") or "").strip().lower() == "entry"]
    kiosk_videos = [row for row in session_videos if str(row.get("section") or "").strip().lower() == "kiosk"]
    exit_videos = [row for row in session_videos if str(row.get("section") or "").strip().lower() == "exit"]

    entry_run = None
    entry_trigger_id = session.get("entry_trigger_id")
    if entry_trigger_id is not None:
        try:
            entry_record = repositories.get_latest_script_run_for_trigger(db, int(entry_trigger_id), script_name="entry")
        except ValueError:
            entry_record = {}
        if entry_record:
            entry_run = _build_script_run_details(entry_record)

    kiosk_run = None
    try:
        kiosk_record = repositories.get_latest_script_run_for_session(db, session_id, script_name="kiosk")
    except ValueError:
        kiosk_record = {}
    if kiosk_record:
        kiosk_run = _build_script_run_details(kiosk_record)

    exit_run = None
    exit_trigger_id = session.get("exit_trigger_id")
    if exit_trigger_id is not None:
        try:
            exit_record = repositories.get_latest_script_run_for_trigger(db, int(exit_trigger_id), script_name="retrieve_video")
        except ValueError:
            exit_record = {}
        if exit_record:
            exit_run = _build_script_run_details(exit_record)

    return {
        "session_id": session_id,
        "entry": {
            "label": "Entry",
            "script_run": entry_run,
            "video_assets": entry_videos,
        },
        "kiosk": {
            "label": "Kiosk",
            "script_run": kiosk_run,
            "video_assets": kiosk_videos,
        },
        "exit": {
            "label": "Exit",
            "script_run": exit_run,
            "video_assets": exit_videos,
        },
    }


def _build_script_run_details(record: Mapping[str, Any]) -> dict[str, Any]:
    runner_payload = record.get("runner_payload")
    if not isinstance(runner_payload, dict):
        runner_payload = {}

    command = record.get("command")
    if isinstance(command, list):
        command_list = [str(item) for item in command]
    elif isinstance(command, str):
        command_list = [command]
    else:
        command_list = []

    return {
        "script_run_id": int(record["id"]),
        "session_id": record.get("session_id"),
        "trigger_id": record.get("trigger_id"),
        "runner_job_id": record.get("runner_job_id"),
        "script_name": str(record.get("script_name") or ""),
        "model_name": record.get("model_name"),
        "status": str(record.get("status") or ""),
        "command": command_list,
        "stdout": str(record.get("stdout_log") or ""),
        "stderr": str(record.get("stderr_log") or ""),
        "runner_payload": runner_payload,
        "cost_amount": record.get("cost_amount"),
        "cost_currency": record.get("cost_currency") or "USD",
        "cost_source": record.get("cost_source"),
        "log_object_key": runner_payload.get("log_object_key"),
        "log_url": runner_payload.get("log_url"),
        "started_at": record.get("started_at"),
        "finished_at": record.get("finished_at"),
    }


@dataclass
class VideoRetrievalResult:
    video_asset_id: int | None
    session_id: int | None
    trigger_id: int | None
    location_id: int
    section: str
    requested_start_time: str
    requested_end_time: str
    output_path: str
    rtsp_url: str
    command: list[str]
    status: str
    stdout: str
    stderr: str


@dataclass
class VideoRetrievalQueued:
    video_asset_id: int
    session_id: int | None
    trigger_id: int | None
    location_id: int
    section: str
    requested_start_time: datetime
    requested_end_time: datetime
    delayed_seconds: int
    adjusted_start_time: datetime
    adjusted_end_time: datetime
    output_path: str
    rtsp_url: str
    dahua_host: str
    dahua_username: str
    rtsp_port: int
    status: str
    video_url: str
    retrieval_mode: str | None = None


@dataclass
class TriggerFrameAssetRetrievalQueued:
    frame_asset_id: int
    trigger_id: int
    location_id: int
    section: str
    requested_start_time: datetime
    requested_end_time: datetime
    adjusted_start_time: datetime
    adjusted_end_time: datetime
    output_dir: str
    rtsp_url: str


@dataclass
class EntranceAnalysisQueued:
    video_asset_id: int
    trigger_id: int
    session_id: int | None
    location_id: int
    video_path: str
    model_name: str | None = None


@dataclass
class KioskVideoAssetInput:
    video_asset_id: int
    video_path: str


@dataclass
class KioskAnalysisQueued:
    session_id: int
    location_id: int
    videos: list[KioskVideoAssetInput]
    model_name: str | None = None


@dataclass
class GroupingAnalysisQueued:
    batch_id: int
    location_id: int
    period_code: str
    window_start: datetime
    window_end: datetime
    manifest_url: str
    manifest_object_key: str
    model_name: str | None = None


@dataclass
class RemoteRunnerResult:
    status: str
    stdout: str
    stderr: str
    processed_video_object_key: str | None
    processed_video_url: str | None
    # Kiosk jobs now process every video for one session in a single call, so
    # there's a processed-video result per video_asset_id instead of one -
    # the singular fields above stay unused for kiosk and are only read by
    # the other job kinds (entry/grouping), which are still one-video-per-job.
    processed_videos: list[dict[str, Any]] | None = None
    log_object_key: str | None = None
    log_url: str | None = None
    tracking_summary: dict[str, Any] | None = None
    reid_views_summary: dict[str, Any] | None = None
    kiosk_summary: dict[str, Any] | None = None
    transaction_match_summary: dict[str, Any] | None = None
    grouping_summary: dict[str, Any] | None = None
    meta: dict[str, Any] | None = None
    runpod_execution_time_ms: float | None = None


@dataclass
class RunpodEnqueueResult:
    job_id: str


def build_session_workdir(location_id: int, session_id: int) -> Path:
    workdir = session_root(location_id, session_id)
    workdir.mkdir(parents=True, exist_ok=True)
    return workdir


def build_session_output_root(location_id: int, session_id: int) -> Path:
    output_root = build_session_workdir(location_id, session_id) / "output"
    output_root.mkdir(parents=True, exist_ok=True)
    return output_root


def build_logs_root(location_id: int, session_id: int) -> Path:
    logs_root = session_logs_root(location_id, session_id)
    logs_root.mkdir(parents=True, exist_ok=True)
    return logs_root


def default_video_output_dir(location_id: int, session_id: int, video_path: str) -> Path:
    stem = splitext(basename(video_path))[0]
    out_dir = build_logs_root(location_id, session_id) / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def default_trigger_output_dir(location_id: int, trigger_id: int) -> Path:
    return trigger_processed_root(location_id, trigger_id, "entrance")


def _runpod_dispatch_busy(db: Session) -> bool:
    return repositories.has_active_remote_analysis_script_run(db)


def _runner_enabled() -> bool:
    return _runpod_runner_enabled()


def _http_runner_enabled() -> bool:
    return False


def _runpod_runner_enabled() -> bool:
    has_endpoint = any(
        str(value or "").strip()
        for value in (
            settings.runpod_endpoint_id,
            settings.runpod_entry_endpoint_id,
            settings.runpod_kiosk_endpoint_id,
            settings.runpod_grouping_endpoint_id,
        )
    )
    return bool(has_endpoint and str(settings.runpod_api_key or "").strip())


def _spaces_download_url_for_object_key(object_key: str) -> str:
    if is_spaces_public_read_enabled():
        return generate_public_object_url(object_key)
    return generate_presigned_download_url(object_key, expires_seconds=settings.runner_timeout_seconds)


def resolve_source_video_url(file_path: str | None) -> str | None:
    # video_asset.video_url gets overwritten to point at RunPod's processed
    # (annotated) output once analysis finishes, but file_path keeps pointing
    # at the raw, pre-processing source clip uploaded to Spaces beforehand
    # (see _ensure_source_video_ready_for_runner / _apply_processed_video_upload_result) -
    # this resolves that raw pointer into a viewable URL for the dashboard.
    normalized = str(file_path or "").strip()
    if not normalized.startswith("spaces://"):
        if not normalized:
            return None
        from . import session_archive
        try:
            return session_archive.archived_url(normalized)
        except ValueError:
            return None
    object_key = normalized.removeprefix("spaces://").lstrip("/")
    if not object_key:
        return None
    try:
        return _spaces_download_url_for_object_key(object_key)
    except Exception:
        logger.exception("Could not resolve source video URL for object_key=%s", object_key)
        return None


def _runner_input_object_key(
    *,
    kind: str,
    location_id: int,
    session_id: int | None,
    trigger_id: int | None,
    section: str | None,
    filename: str,
) -> str:
    segments = [f"location_{location_id}"]
    if trigger_id is not None:
        segments.append(f"trigger_{trigger_id}")
    elif session_id is not None:
        segments.append(f"session_{session_id}")
    if section:
        segments.append(section)
    segments.append(kind)
    segments.append(filename)
    return build_spaces_object_key(*segments)


def _upload_runner_input_file(
    local_path: Path,
    *,
    kind: str,
    location_id: int,
    session_id: int | None,
    trigger_id: int | None,
    section: str | None = None,
) -> tuple[str, str]:
    if not is_spaces_configured():
        raise RuntimeError(
            "Remote runner execution requires DigitalOcean Spaces. Configure Spaces in `tds/.env`."
        )
    object_key = _runner_input_object_key(
        kind=kind,
        location_id=location_id,
        session_id=session_id,
        trigger_id=trigger_id,
        section=section,
        filename=local_path.name,
    )
    upload_private_file(local_path, object_key, content_type=guess_media_type(str(local_path)))
    return object_key, _spaces_download_url_for_object_key(object_key)


def _upload_customer_gallery_image_to_spaces(
    image_url: str | None,
    *,
    location_id: int,
    session_id: int,
    session_customer_id: int,
    person_id: int,
    output_dir: Path,
) -> str | None:
    if not image_url:
        return None

    parsed = urlparse(image_url)
    if parsed.scheme in {"http", "https"}:
        return image_url
    if not is_spaces_configured():
        return None

    candidate_path = Path(image_url)
    if not candidate_path.exists():
        from . import session_archive
        candidate_path = session_archive.restore_if_archived(candidate_path)
    if not candidate_path.exists():
        candidate_path = output_dir / Path(image_url).name
    if not candidate_path.exists() or not candidate_path.is_file():
        logger.warning(
            "Customer gallery image could not be uploaded because file was not found image_url=%s fallback=%s",
            image_url,
            candidate_path,
        )
        return None

    object_key = build_spaces_object_key(
        f"location_{location_id}",
        f"session_{session_id}",
        "customer_gallery",
        f"sc_{session_customer_id}",
        f"person_{person_id}",
        candidate_path.name,
    )
    upload_result = upload_private_file(
        candidate_path,
        object_key,
        content_type=guess_media_type(str(candidate_path)),
    )
    return upload_result.get("public_url") or generate_public_object_url(object_key)


def _build_processed_video_upload_target(
    *,
    video_asset_row: dict[str, Any],
    location_id: int,
    session_id: int | None,
    trigger_id: int | None,
    script_name: str,
    processed_video_path: Path | None = None,
    source_video_path: str | None = None,
) -> dict[str, str]:
    if processed_video_path is not None:
        source_stem = processed_video_path.stem
        suffix = processed_video_path.suffix
    else:
        source_stem = Path(source_video_path or "video").stem
        suffix = ".mp4"
    if source_stem.endswith("_output"):
        source_stem = source_stem[: -len("_output")]

    shortened_stem = source_stem
    section_name = str(video_asset_row.get("section") or script_name or "video").strip().lower()
    section_prefix = f"{section_name}_playback_"
    if shortened_stem.startswith(section_prefix):
        shortened_stem = shortened_stem[len(section_prefix) :]

    timestamp_match = re.fullmatch(
        r"(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})",
        shortened_stem,
    )
    if timestamp_match:
        (
            start_year,
            start_month,
            start_day,
            start_hour,
            start_minute,
            start_second,
            end_year,
            end_month,
            end_day,
            end_hour,
            end_minute,
            end_second,
        ) = timestamp_match.groups()
        shortened_stem = (
            f"{start_day}_{start_month}_{start_year[-2:]}"
            f"_{start_hour}{start_minute}{start_second}"
            f"_{end_day}_{end_month}_{end_year[-2:]}"
            f"_{end_hour}{end_minute}{end_second}"
        )

    run_suffix = datetime.now(UTC).strftime("r%Y%m%d%H%M%S")
    upload_filename = f"{section_name[:1] or 'v'}_{shortened_stem}_{run_suffix}{suffix}"

    object_key = processed_video_spaces_key(
        location_id=location_id,
        section=str(video_asset_row.get("section") or script_name),
        filename=upload_filename,
        session_id=session_id,
        trigger_id=trigger_id,
    )
    return {
        "object_key": object_key,
        "video_url": (
            generate_public_object_url(object_key)
            if is_spaces_public_read_enabled()
            else f"/api/v1/videos/assets/{int(video_asset_row['id'])}/content"
        ),
        "file_path": f"spaces://{object_key}",
    }


def _apply_processed_video_upload_result(
    db: Session,
    *,
    video_asset_row: dict[str, Any],
    object_key: str,
    video_url: str | None,
) -> None:
    repositories.update_video_asset(
        db,
        int(video_asset_row["id"]),
        {
            "video_url": str(video_url or f"/api/v1/videos/assets/{int(video_asset_row['id'])}/content"),
            # Keep file_path pointing at the raw/source video. Processed playback lives in video_url only.
            "file_path": video_asset_row.get("file_path"),
            "captured_start_time": video_asset_row.get("captured_start_time"),
            "captured_end_time": video_asset_row.get("captured_end_time"),
            "retrieved_at": video_asset_row.get("retrieved_at"),
            "analyzed_at": datetime.now(UTC),
            "retention_until": video_asset_row.get("retention_until"),
            "status": "processed",
            "metadata": None,
        },
    )


def _build_source_video_upload_target(
    *,
    video_asset_row: dict[str, Any],
    location_id: int,
    session_id: int | None,
    trigger_id: int | None,
    source_video_path: str,
) -> dict[str, str]:
    source_filename = Path(source_video_path).name or f"video_asset_{int(video_asset_row['id'])}.mp4"
    object_key = source_video_spaces_key(
        location_id=location_id,
        section=str(video_asset_row.get("section") or "video"),
        filename=source_filename,
        session_id=session_id,
        trigger_id=trigger_id,
    )
    return {
        "object_key": object_key,
        "video_url": (
            generate_public_object_url(object_key)
            if is_spaces_public_read_enabled()
            else _spaces_download_url_for_object_key(object_key)
        ),
        "file_path": f"spaces://{object_key}",
    }


def _remove_uploaded_temp_video(local_path: Path) -> None:
    # Never remove retained session evidence or follow a symlink out of tmp_video.
    try:
        root = (settings.video_storage_dir / "tmp_video").resolve()
        candidate = local_path.resolve()
        if root not in candidate.parents or local_path.is_symlink():
            return
        local_path.unlink(missing_ok=True)
        logger.info("Removed uploaded temporary video path=%s", local_path)
    except OSError:
        # A cleanup failure must not invalidate the successfully saved remote asset.
        logger.warning("Could not remove uploaded temporary video path=%s", local_path, exc_info=True)


def _ensure_source_video_ready_for_runner(
    db: Session,
    *,
    video_asset_row: dict[str, Any],
    location_id: int,
    session_id: int | None,
    trigger_id: int | None,
) -> tuple[dict[str, Any], str]:
    source_video_url = str(video_asset_row.get("video_url") or "").strip()
    source_file_path = str(video_asset_row.get("file_path") or "").strip()
    if source_file_path.startswith("spaces://"):
        source_object_key = source_file_path.removeprefix("spaces://").lstrip("/")
        if is_spaces_public_read_enabled():
            source_url = generate_public_object_url(source_object_key)
        else:
            source_url = _spaces_download_url_for_object_key(source_object_key)
        return video_asset_row, source_url

    local_path = Path(source_file_path)
    if not local_path.exists():
        from . import session_archive
        try:
            session_archive._owned_path(local_path)
        except ValueError:
            pass
        else:
            local_path = session_archive.restore(local_path)
    if not local_path.exists():
        if source_video_url:
            return video_asset_row, source_video_url
        raise RuntimeError(
            f"Runpod analysis requires a retrievable source video, but local file does not exist: {source_file_path}"
        )

    upload_target = _build_source_video_upload_target(
        video_asset_row=video_asset_row,
        location_id=location_id,
        session_id=session_id,
        trigger_id=trigger_id,
        source_video_path=str(local_path),
    )
    upload_result = upload_private_file(
        local_path,
        upload_target["object_key"],
        content_type=guess_media_type(str(local_path)),
    )
    repositories.update_video_asset(
        db,
        int(video_asset_row["id"]),
        {
            "video_url": str(upload_result.get("public_url") or upload_target["video_url"]),
            "file_path": f"spaces://{upload_target['object_key']}",
            "captured_start_time": video_asset_row.get("captured_start_time"),
            "captured_end_time": video_asset_row.get("captured_end_time"),
            "retrieved_at": video_asset_row.get("retrieved_at"),
            "analyzed_at": video_asset_row.get("analyzed_at"),
            "retention_until": video_asset_row.get("retention_until"),
            "status": str(video_asset_row.get("status") or "ready"),
            "metadata": None,
        },
    )
    refreshed_row = repositories.get_video_asset(db, int(video_asset_row["id"]))
    _remove_uploaded_temp_video(local_path)
    return refreshed_row, str(refreshed_row.get("video_url") or upload_target["video_url"])


def _ensure_analysis_uses_source_video(video_path: str, *, video_asset_id: int) -> None:
    normalized = video_path.replace("\\", "/")
    if normalized.startswith("spaces://"):
        object_key = normalized.removeprefix("spaces://").lstrip("/")
        if "/source/" not in object_key:
            raise ValueError(
                f"Video asset {video_asset_id} does not point to a raw source video. "
                "Refusing to analyze processed output. Re-retrieve the raw video first."
            )
        return
    if "/processed/" in normalized or Path(normalized).stem.endswith("_output"):
        raise ValueError(
            f"Video asset {video_asset_id} points to a processed video. "
            "Refusing to analyze processed output. Re-retrieve the raw video first."
        )


def _repair_video_asset_source_file_path_for_analysis(
    db: Session,
    *,
    video_asset_row: dict[str, Any],
    location_id: int,
    session_id: int | None,
    trigger_id: int | None,
) -> dict[str, Any]:
    file_path = str(video_asset_row.get("file_path") or "").strip()
    normalized = file_path.replace("\\", "/")
    if normalized.startswith("spaces://") and "/source/" in normalized:
        return video_asset_row
    if normalized and not normalized.startswith("spaces://") and "/processed/" not in normalized and not Path(normalized).stem.endswith("_output"):
        return video_asset_row

    captured_start = video_asset_row.get("captured_start_time")
    captured_end = video_asset_row.get("captured_end_time")
    section = str(video_asset_row.get("section") or "video").strip().lower()
    if not isinstance(captured_start, datetime) or not isinstance(captured_end, datetime):
        return video_asset_row

    source_filename = (
        f"{section}_playback_"
        f"{_format_dahua_playback_time(captured_start)}_"
        f"{_format_dahua_playback_time(captured_end)}.mp4"
    )
    source_object_key = source_video_spaces_key(
        location_id=location_id,
        section=section,
        filename=source_filename,
        session_id=session_id,
        trigger_id=trigger_id,
    )
    repaired_file_path = f"spaces://{source_object_key}"
    repositories.update_video_asset(
        db,
        int(video_asset_row["id"]),
        {
            "video_url": video_asset_row.get("video_url"),
            "file_path": repaired_file_path,
            "captured_start_time": captured_start,
            "captured_end_time": captured_end,
            "retrieved_at": video_asset_row.get("retrieved_at"),
            "analyzed_at": video_asset_row.get("analyzed_at"),
            "retention_until": video_asset_row.get("retention_until"),
            "status": video_asset_row.get("status"),
            "metadata": video_asset_row.get("metadata"),
        },
    )
    logger.warning(
        "Repaired video_asset source file_path before analysis video_asset_id=%s old_file_path=%s repaired_file_path=%s",
        video_asset_row.get("id"),
        file_path,
        repaired_file_path,
    )
    return repositories.get_video_asset(db, int(video_asset_row["id"]))


def _write_remote_entry_summaries(
    *,
    video_path: str,
    output_dir: Path,
    tracking_summary: dict[str, Any],
    reid_views_summary: dict[str, Any] | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _tracking_summary_path(video_path, output_dir).write_text(json.dumps(tracking_summary, indent=2))
    _reid_views_summary_path(video_path, output_dir).write_text(
        json.dumps(reid_views_summary or {"customers": []}, indent=2)
    )


def _remote_runner_result_from_runpod_body(body: dict[str, Any]) -> tuple[str, RemoteRunnerResult]:
    status = str(body.get("status") or "").upper()
    output = body.get("output")
    if status == "COMPLETED":
        if not isinstance(output, dict):
            raise RuntimeError(f"Runpod completed without structured output: {body}")
        return (
            status,
            RemoteRunnerResult(
                status=str(output.get("status") or "success"),
                stdout=str(output.get("stdout") or ""),
                stderr=str(output.get("stderr") or ""),
                processed_video_object_key=output.get("processed_video_object_key"),
                processed_video_url=output.get("processed_video_url"),
                processed_videos=output.get("processed_videos") if isinstance(output.get("processed_videos"), list) else None,
                log_object_key=output.get("log_object_key"),
                log_url=output.get("log_url"),
                tracking_summary=output.get("tracking_summary"),
                reid_views_summary=output.get("reid_views_summary"),
                kiosk_summary=output.get("kiosk_summary"),
                transaction_match_summary=output.get("transaction_match_summary"),
                grouping_summary=output.get("grouping_summary"),
                meta=output.get("meta") if isinstance(output.get("meta"), dict) else None,
                runpod_execution_time_ms=_positive_float(body.get("executionTime")),
            ),
        )

    error_detail = body.get("error") or body.get("message") or body
    if isinstance(output, dict):
        return (
            status,
            RemoteRunnerResult(
                status="failed",
                stdout=str(output.get("stdout") or ""),
                stderr=str(output.get("stderr") or error_detail),
                processed_video_object_key=output.get("processed_video_object_key"),
                processed_video_url=output.get("processed_video_url"),
                processed_videos=output.get("processed_videos") if isinstance(output.get("processed_videos"), list) else None,
                log_object_key=output.get("log_object_key"),
                log_url=output.get("log_url"),
                tracking_summary=output.get("tracking_summary"),
                reid_views_summary=output.get("reid_views_summary"),
                kiosk_summary=output.get("kiosk_summary"),
                transaction_match_summary=output.get("transaction_match_summary"),
                grouping_summary=output.get("grouping_summary"),
                meta=output.get("meta") if isinstance(output.get("meta"), dict) else None,
                runpod_execution_time_ms=_positive_float(body.get("executionTime")),
            ),
        )
    return (
        status,
        RemoteRunnerResult(
            status="failed",
            stdout="",
            stderr=str(error_detail),
            processed_video_object_key=None,
            processed_video_url=None,
            runpod_execution_time_ms=_positive_float(body.get("executionTime")),
        ),
    )


def _safe_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _positive_float(value: Any) -> float | None:
    parsed = _safe_float(value)
    if parsed is None or parsed <= 0:
        return None
    return parsed


def _gemini_model_key(model_name: Any) -> str:
    normalized = str(model_name or "").strip().lower()
    if not normalized:
        return ""
    normalized = normalized.removeprefix("models/")
    normalized = normalized.split("/")[-1]
    return normalized


def _gemini_model_cost_rates(model_name: Any) -> dict[str, float]:
    model_key = _gemini_model_key(model_name)
    if model_key in GEMINI_COSTS_PER_1M_TOKENS_USD:
        return GEMINI_COSTS_PER_1M_TOKENS_USD[model_key]
    for known_model, rates in GEMINI_COSTS_PER_1M_TOKENS_USD.items():
        if known_model in model_key:
            return rates
    return {}


def _remote_runner_cost(remote_result: RemoteRunnerResult) -> tuple[float | None, str | None]:
    meta = remote_result.meta if isinstance(remote_result.meta, Mapping) else {}
    for key in ("cost_amount", "cost_usd", "runpod_cost_usd", "estimated_cost_usd"):
        amount = _positive_float(meta.get(key))
        if amount is not None:
            return amount, "runpod_returned"

    # RunPod's own executionTime (from the job status response envelope, not
    # the runner's self-reported meta) is the authoritative, actually-billed
    # duration - prefer it over anything the runner itself estimates, since
    # the runner's own wall-clock measurement of its script can't see RunPod's
    # cold-start/container overhead that RunPod still bills for.
    duration_seconds = (
        remote_result.runpod_execution_time_ms / 1000
        if _positive_float(remote_result.runpod_execution_time_ms) is not None
        else None
    )
    if duration_seconds is None:
        for key in ("duration_seconds", "job_seconds", "runtime_seconds", "execution_seconds"):
            duration_seconds = _positive_float(meta.get(key))
            if duration_seconds is not None:
                break
    if duration_seconds is None:
        for key in ("executionTime", "execution_time_ms", "runtime_ms"):
            duration_milliseconds = _positive_float(meta.get(key))
            if duration_milliseconds is not None:
                duration_seconds = duration_milliseconds / 1000
                break
    cost_per_second = (
        _positive_float(settings.runpod_cost_per_second_usd)
        or DEFAULT_RUNPOD_SERVERLESS_COST_PER_SECOND_USD
    )
    if duration_seconds is None or cost_per_second is None:
        return None, None
    return duration_seconds * cost_per_second, "runpod_estimate"


def _record_remote_runner_cost(db: Session, script_run_id: int, remote_result: RemoteRunnerResult) -> None:
    amount, source = _remote_runner_cost(remote_result)
    repositories.add_script_run_cost(
        db,
        script_run_id,
        cost_amount=amount,
        cost_currency="USD",
        cost_source=source,
    )


def _gemini_usage_cost(gemini_meta: Mapping[str, Any]) -> tuple[float | None, dict[str, Any]]:
    raw_usage = gemini_meta.get("raw_usage") if isinstance(gemini_meta.get("raw_usage"), Mapping) else {}
    usage = gemini_meta.get("usage") if isinstance(gemini_meta.get("usage"), Mapping) else {}
    model_name = gemini_meta.get("model") or gemini_meta.get("model_name")
    model_rates = _gemini_model_cost_rates(model_name)
    input_tokens = (
        _positive_float(raw_usage.get("promptTokenCount"))
        or _positive_float(usage.get("input_tokens"))
        or 0.0
    )
    output_tokens = (
        _positive_float(raw_usage.get("candidatesTokenCount"))
        or _positive_float(usage.get("output_tokens"))
        or 0.0
    )
    cached_input_tokens = (
        _positive_float(raw_usage.get("cachedContentTokenCount"))
        or _positive_float(usage.get("cached_input_tokens"))
        or 0.0
    )
    input_rate = _positive_float(settings.gemini_input_cost_per_1m_tokens_usd) or model_rates.get("input", 0.0)
    output_rate = _positive_float(settings.gemini_output_cost_per_1m_tokens_usd) or model_rates.get("output", 0.0)
    cached_rate = _positive_float(settings.gemini_cached_input_cost_per_1m_tokens_usd)
    if cached_rate is None:
        cached_rate = model_rates.get("cached_input")
    billable_input_tokens = max(0.0, input_tokens - cached_input_tokens)
    amount = (billable_input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
    if cached_rate is not None:
        amount += cached_input_tokens * cached_rate / 1_000_000
    detail = {
        "model": model_name,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "cached_input_tokens": int(cached_input_tokens),
        "input_cost_per_1m_tokens_usd": input_rate,
        "output_cost_per_1m_tokens_usd": output_rate,
        "cached_input_cost_per_1m_tokens_usd": cached_rate,
        "estimated_cost_usd": amount,
    }
    if amount <= 0:
        return None, detail
    return amount, detail


def _record_gemini_cost(db: Session, script_run_id: int, gemini_meta: Mapping[str, Any]) -> dict[str, Any]:
    amount, detail = _gemini_usage_cost(gemini_meta)
    repositories.add_script_run_cost(
        db,
        script_run_id,
        cost_amount=amount,
        cost_currency="USD",
        cost_source="gemini_estimate",
    )
    return detail


def _compact_gemini_meta_for_log(gemini_meta: Mapping[str, Any]) -> dict[str, Any]:
    prompt = str(gemini_meta.get("prompt") or "")
    compact: dict[str, Any] = {
        "provider": gemini_meta.get("provider"),
        "model": gemini_meta.get("model") or gemini_meta.get("model_name"),
        "image_count": gemini_meta.get("image_count"),
        "image_resize_scale": gemini_meta.get("image_resize_scale"),
        "prompt_chars": len(prompt),
        "prompt_preview": prompt[:800],
        "raw_usage": gemini_meta.get("raw_usage") or {},
        "raw_response": gemini_meta.get("raw_response"),
    }
    image_urls = gemini_meta.get("image_urls")
    if isinstance(image_urls, list):
        compact["image_urls"] = image_urls
    # grouping_adjacent-only: which trigger_ids were the entry/candidates for
    # each group_number in this call, so a raw_response's "group_number" can
    # be traced back to real trigger ids without re-parsing the prompt text.
    group_blocks = gemini_meta.get("group_blocks")
    if isinstance(group_blocks, list):
        compact["group_blocks"] = group_blocks
    chunks = gemini_meta.get("chunks")
    if isinstance(chunks, list):
        compact["chunks"] = [
            _compact_gemini_meta_for_log(chunk)
            for chunk in chunks
            if isinstance(chunk, Mapping)
        ]
    # retry_attempts is deliberately NOT copied through here anymore - it's
    # the exact same per-attempt list _call_vision_with_retry already
    # persists live, attempt by attempt, into this script_run's own "calls"
    # (see append_script_run_call/replace_script_run_call). Copying it again
    # into this compacted summary (under main_call/verification_calls/chunks)
    # just duplicated every attempt's full request+response a second time
    # under a different shape - confirmed live on grouping_repair script_runs
    # showing both $.calls and $.main_call.retry_attempts with identical
    # content, doubling what the dashboard's attempt list renders.
    return compact


def _create_gemini_script_run(
    db: Session,
    *,
    session_id: int | None,
    trigger_id: int | None,
    script_name: str,
    model_name: str,
    runner_payload: Mapping[str, Any],
) -> int:
    return repositories.create_script_run_started(
        db,
        session_id=session_id,
        trigger_id=trigger_id,
        script_name=script_name,
        model_name=model_name,
        runner_payload=runner_payload,
        status="running",
        command=SCRIPT_RUN_COMMAND_REDACTED,
        stdout_log="",
        stderr_log="",
    )


_PROVIDER_TAG_TO_COST_SOURCE: dict[str, str] = {
    "tds_api_deepseek": "deepseek_estimate",
    "tds_api_glm": "glm_estimate",
    "tds_api_openai": "openai_estimate",
    "tds_api_openrouter": "openrouter_actual",
    "tds_api_gemini": "gemini_estimate",
}


def _record_gemini_log_cost(db: Session, script_run_id: int, gemini_log: Mapping[str, Any]) -> dict[str, Any]:
    # Despite the name (kept for the existing gemini_log/diagnostics shape),
    # this isn't Gemini-specific - kiosk can now run on any provider via
    # _call_kiosk_vision, so cost has to be computed and labeled per the
    # actual provider each group's call used, not assumed to be Gemini.
    cost_details: list[dict[str, Any]] = []
    total_amount = 0.0
    cost_sources: set[str] = set()
    groups = gemini_log.get("groups") if isinstance(gemini_log.get("groups"), list) else []
    for group in groups:
        if not isinstance(group, Mapping):
            continue
        meta = group.get("meta") if isinstance(group.get("meta"), Mapping) else None
        if not meta:
            continue
        amount, detail = _usage_cost_for_call_meta(meta)
        detail["group_id"] = group.get("group_id")
        cost_details.append(detail)
        if amount is not None:
            total_amount += amount
        cost_sources.add(_PROVIDER_TAG_TO_COST_SOURCE.get(str(meta.get("provider") or ""), "gemini_estimate"))
    cost_source = "+".join(sorted(cost_sources)) if cost_sources else "gemini_estimate"
    if total_amount > 0:
        repositories.add_script_run_cost(
            db,
            script_run_id,
            cost_amount=total_amount,
            cost_currency="USD",
            cost_source=cost_source,
        )
    return {
        "source": cost_source,
        "currency": "USD",
        "amount": total_amount,
        "groups": cost_details,
    }


class ProviderRefusalError(RuntimeError):
    """A provider explicitly rejected the request; resending is not a parse retry."""

    meta: dict[str, Any] | None = None


def _extract_json_object(text_value: str) -> dict[str, Any]:
    text_value = str(text_value or "").strip()
    if text_value.startswith("```"):
        text_value = re.sub(r"^```(?:json)?\s*", "", text_value, flags=re.IGNORECASE)
        text_value = re.sub(r"\s*```$", "", text_value)
    try:
        parsed = json.loads(text_value)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text_value.find("{")
    end = text_value.rfind("}")
    if start >= 0 and end > start:
        parsed = json.loads(text_value[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    preview = text_value[:300] if text_value else "(empty response)"
    if re.search(r"\b(?:the )?request was rejected because it was considered high risk\b", text_value, re.IGNORECASE):
        raise ProviderRefusalError(f"Provider rejected the request as high risk; automatic retries stopped. Response: {preview!r}")
    raise ValueError(f"Model response did not contain a JSON object. Got: {preview!r}")


def _download_image_for_gemini(image_url: str, *, resize_scale: float | None = None) -> dict[str, Any]:
    with urlopen(image_url, timeout=settings.kiosk_gemini_timeout_seconds) as response:
        payload = response.read()
        content_type = response.headers.get_content_type()
    if not content_type or content_type == "application/octet-stream":
        guessed, _ = mimetypes.guess_type(image_url)
        content_type = guessed or "image/jpeg"
    scale = _coerce_number(resize_scale, 1.0) if resize_scale is not None else 1.0
    if 0 < scale < 1:
        try:
            with Image.open(BytesIO(payload)) as image:
                width, height = image.size
                resized_size = (max(1, int(width * scale)), max(1, int(height * scale)))
                resized = image.convert("RGB").resize(resized_size, Image.Resampling.LANCZOS)
                output = BytesIO()
                resized.save(output, format="JPEG", quality=85, optimize=True)
                payload = output.getvalue()
                content_type = "image/jpeg"
        except Exception:
            logger.exception("Could not resize Gemini image before sending url=%s", image_url)
    return {
        "inline_data": {
            "mime_type": content_type,
            "data": base64.b64encode(payload).decode("ascii"),
        }
    }


def _call_kiosk_gemini_summary(
    *,
    prompt: str,
    image_urls: list[str],
    model_name: str | None = None,
    image_resize_scale: float | None = None,
    allow_text_only: bool = False,
    temperature: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    api_key = str(settings.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Gemini API key is not configured in tds_api. Set THEFT_API_GEMINI_API_KEY.")
    if not image_urls and not allow_text_only:
        raise RuntimeError("No kiosk evidence image URLs were returned by the runner.")

    parts: list[dict[str, Any]] = [{"text": prompt}]
    for image_url in image_urls:
        parts.append(_download_image_for_gemini(image_url, resize_scale=image_resize_scale))

    selected_model = str(model_name or settings.kiosk_gemini_model).strip()
    generation_config: dict[str, Any] = {"response_mime_type": "application/json"}
    if temperature is not None:
        generation_config["temperature"] = temperature
    request_body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": generation_config,
    }
    url = (
        f"{str(settings.kiosk_gemini_base_url).rstrip('/')}/models/"
        f"{selected_model}:generateContent?key={quote(api_key)}"
    )
    request = Request(
        url,
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=settings.kiosk_gemini_timeout_seconds) as response:
            raw_body = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini request failed with HTTP {exc.code}: {detail[:1000]}") from exc

    parsed = json.loads(raw_body)
    candidates = parsed.get("candidates") or []
    parts = (((candidates[0] or {}).get("content") or {}).get("parts") or []) if candidates else []
    text_parts = [str(part.get("text") or "") for part in parts if isinstance(part, dict)]
    result = _extract_json_object("\n".join(text_parts))
    return result, {
        "provider": "tds_api_gemini",
        "model": selected_model,
        "image_count": len(image_urls),
        "image_resize_scale": image_resize_scale,
        "prompt": prompt,
        "image_urls": image_urls,
        "raw_response": parsed,
        "raw_usage": parsed.get("usageMetadata") or {},
    }


def _download_image_data_url_for_deepseek(image_url: str, *, resize_scale: float | None = None) -> str:
    # DeepSeek fetches plain image URLs itself server-side, and that fetch step has
    # been observed to intermittently fail for an entire chunk at once ("no visual
    # data available in the prompt" despite a well-formed request) - embedding the
    # bytes directly removes that dependency entirely. Mirrors
    # _download_image_for_gemini's fetch/resize logic, just returning an OpenAI-style
    # data: URL instead of a Gemini inline_data part.
    with urlopen(image_url, timeout=settings.deepseek_timeout_seconds) as response:
        payload = response.read()
        content_type = response.headers.get_content_type()
    if not content_type or content_type == "application/octet-stream":
        guessed, _ = mimetypes.guess_type(image_url)
        content_type = guessed or "image/jpeg"
    scale = _coerce_number(resize_scale, 1.0) if resize_scale is not None else 1.0
    if 0 < scale < 1:
        try:
            with Image.open(BytesIO(payload)) as image:
                width, height = image.size
                resized_size = (max(1, int(width * scale)), max(1, int(height * scale)))
                resized = image.convert("RGB").resize(resized_size, Image.Resampling.LANCZOS)
                output = BytesIO()
                resized.save(output, format="JPEG", quality=85, optimize=True)
                payload = output.getvalue()
                content_type = "image/jpeg"
        except Exception:
            logger.exception("Could not resize DeepSeek image before sending url=%s", image_url)
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:{content_type};base64,{encoded}"


def _call_deepseek_vision_summary(
    *,
    prompt: str,
    image_urls: list[str],
    model_name: str | None = None,
    allow_text_only: bool = False,
    image_resize_scale: float | None = None,
    temperature: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    api_key = str(settings.deepseek_api_key or os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("DeepSeek API key is not configured in tds_api. Set THEFT_API_DEEPSEEK_API_KEY.")
    if not image_urls and not allow_text_only:
        raise RuntimeError("No image URLs were provided for the DeepSeek vision call.")

    selected_model = str(model_name or settings.deepseek_vision_model).strip()
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if image_urls:
        # Fetching these one at a time added enough wall-clock time (up to ~40
        # sequential downloads per chunk) to trip a reverse-proxy gateway timeout
        # on the synchronous run-now/retry endpoints. Fetch concurrently instead -
        # executor.map preserves input order, which the prompt's image-number
        # mapping depends on.
        with ThreadPoolExecutor(max_workers=min(8, len(image_urls))) as executor:
            data_urls = list(
                executor.map(
                    lambda image_url: _download_image_data_url_for_deepseek(
                        image_url, resize_scale=image_resize_scale
                    ),
                    image_urls,
                )
            )
        for data_url in data_urls:
            content.append({"type": "image_url", "image_url": {"url": data_url}})

    request_body = {
        "model": selected_model,
        "messages": [{"role": "user", "content": content}],
        "response_format": {"type": "json_object"},
    }
    if temperature is not None:
        request_body["temperature"] = temperature
    url = f"{str(settings.deepseek_base_url).rstrip('/')}/chat/completions"
    request = Request(
        url,
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=settings.deepseek_timeout_seconds) as response:
            raw_body = response.read().decode("utf-8", errors="replace")
            response_status = response.status
            response_headers = dict(response.headers.items())
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        logger.warning(
            "DeepSeek request failed status=%s headers=%s body=%s",
            exc.code,
            dict(exc.headers.items()) if exc.headers else {},
            detail[:500],
        )
        raise RuntimeError(f"DeepSeek request failed with HTTP {exc.code}: {detail[:1000]}") from exc

    # Captured so a "no visual data" response (a normal 200 completion, not an
    # HTTP error) can be cross-checked against rate-limit headers after the fact
    # if DeepSeek sends any - this failure mode doesn't raise an exception, so
    # without this we'd have no evidence beyond the model's own claim.
    logger.info(
        "DeepSeek response status=%s remaining=%s reset=%s",
        response_status,
        response_headers.get("x-ratelimit-remaining") or response_headers.get("x-ratelimit-remaining-requests"),
        response_headers.get("x-ratelimit-reset") or response_headers.get("x-ratelimit-reset-requests"),
    )

    parsed = json.loads(raw_body)
    choices = parsed.get("choices") or []
    message_content = str(((choices[0] or {}).get("message") or {}).get("content") or "") if choices else ""
    result = _extract_json_object(message_content)
    raw_usage = parsed.get("usage") or {}
    return result, {
        "provider": "tds_api_deepseek",
        "model": selected_model,
        "image_count": len(image_urls),
        "prompt": prompt,
        "image_urls": image_urls,
        "raw_response": parsed,
        "raw_usage": raw_usage,
        "response_status": response_status,
        "response_headers": response_headers,
        "usage": {
            "input_tokens": raw_usage.get("prompt_tokens"),
            "output_tokens": raw_usage.get("completion_tokens"),
            "cached_input_tokens": (raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        },
    }


def _is_deepseek_peak_hour(now: datetime | None = None) -> bool:
    # Peak: 01:00-04:00 and 06:00-10:00 UTC, Monday-Friday only.
    current = (now or datetime.now(UTC)).astimezone(UTC)
    if current.weekday() >= 5:
        return False
    hour = current.hour
    return (1 <= hour < 4) or (6 <= hour < 10)


def _deepseek_usage_cost(deepseek_meta: Mapping[str, Any]) -> tuple[float | None, dict[str, Any]]:
    usage = deepseek_meta.get("usage") if isinstance(deepseek_meta.get("usage"), Mapping) else {}
    model_name = deepseek_meta.get("model")
    input_tokens = _positive_float(usage.get("input_tokens")) or 0.0
    output_tokens = _positive_float(usage.get("output_tokens")) or 0.0
    cached_input_tokens = _positive_float(usage.get("cached_input_tokens")) or 0.0
    peak = _is_deepseek_peak_hour()
    input_rate = (
        settings.deepseek_input_cost_per_1m_tokens_usd_peak
        if peak
        else settings.deepseek_input_cost_per_1m_tokens_usd_offpeak
    )
    output_rate = (
        settings.deepseek_output_cost_per_1m_tokens_usd_peak
        if peak
        else settings.deepseek_output_cost_per_1m_tokens_usd_offpeak
    )
    cached_rate = (
        settings.deepseek_cached_input_cost_per_1m_tokens_usd_peak
        if peak
        else settings.deepseek_cached_input_cost_per_1m_tokens_usd_offpeak
    )
    billable_input_tokens = max(0.0, input_tokens - cached_input_tokens)
    amount = (billable_input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
    amount += cached_input_tokens * cached_rate / 1_000_000
    detail = {
        "model": model_name,
        "peak_hour": peak,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "cached_input_tokens": int(cached_input_tokens),
        "input_cost_per_1m_tokens_usd": input_rate,
        "output_cost_per_1m_tokens_usd": output_rate,
        "cached_input_cost_per_1m_tokens_usd": cached_rate,
        "estimated_cost_usd": amount,
    }
    if amount <= 0:
        return None, detail
    return amount, detail


def _record_deepseek_cost(db: Session, script_run_id: int, deepseek_meta: Mapping[str, Any]) -> dict[str, Any]:
    amount, detail = _deepseek_usage_cost(deepseek_meta)
    repositories.add_script_run_cost(
        db,
        script_run_id,
        cost_amount=amount,
        cost_currency="USD",
        cost_source="deepseek_estimate",
    )
    return detail


def _call_glm_vision_summary(
    *,
    prompt: str,
    image_urls: list[str],
    model_name: str | None = None,
    allow_text_only: bool = False,
    image_resize_scale: float | None = None,
    temperature: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    api_key = str(settings.glm_api_key or os.environ.get("GLM_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GLM (z.ai) API key is not configured in tds_api. Set THEFT_API_GLM_API_KEY.")
    if not image_urls and not allow_text_only:
        raise RuntimeError("No image URLs were provided for the GLM vision call.")

    selected_model = str(model_name or settings.glm_vision_model).strip()
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if image_urls:
        # Same OpenAI-style chat-completions shape as DeepSeek - reuses the
        # same generic download/crop/resize/base64-embed helper rather than
        # trusting z.ai to fetch plain URLs itself.
        with ThreadPoolExecutor(max_workers=min(8, len(image_urls))) as executor:
            data_urls = list(
                executor.map(
                    lambda image_url: _download_image_data_url_for_deepseek(
                        image_url, resize_scale=image_resize_scale
                    ),
                    image_urls,
                )
            )
        for data_url in data_urls:
            content.append({"type": "image_url", "image_url": {"url": data_url}})

    request_body = {
        "model": selected_model,
        "messages": [{"role": "user", "content": content}],
        "response_format": {"type": "json_object"},
    }
    if temperature is not None:
        request_body["temperature"] = temperature
    url = f"{str(settings.glm_base_url).rstrip('/')}/chat/completions"
    request = Request(
        url,
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=settings.glm_timeout_seconds) as response:
            raw_body = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GLM request failed with HTTP {exc.code}: {detail[:1000]}") from exc

    parsed = json.loads(raw_body)
    choices = parsed.get("choices") or []
    message_content = str(((choices[0] or {}).get("message") or {}).get("content") or "") if choices else ""
    result = _extract_json_object(message_content)
    raw_usage = parsed.get("usage") or {}
    return result, {
        "provider": "tds_api_glm",
        "model": selected_model,
        "image_count": len(image_urls),
        "prompt": prompt,
        "image_urls": image_urls,
        "raw_response": parsed,
        "raw_usage": raw_usage,
        "usage": {
            "input_tokens": raw_usage.get("prompt_tokens"),
            "output_tokens": raw_usage.get("completion_tokens"),
            "cached_input_tokens": (raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        },
    }


def _glm_usage_cost(glm_meta: Mapping[str, Any]) -> tuple[float | None, dict[str, Any]]:
    usage = glm_meta.get("usage") if isinstance(glm_meta.get("usage"), Mapping) else {}
    model_name = glm_meta.get("model")
    input_tokens = _positive_float(usage.get("input_tokens")) or 0.0
    output_tokens = _positive_float(usage.get("output_tokens")) or 0.0
    cached_input_tokens = _positive_float(usage.get("cached_input_tokens")) or 0.0
    input_rate = settings.glm_input_cost_per_1m_tokens_usd
    output_rate = settings.glm_output_cost_per_1m_tokens_usd
    cached_rate = settings.glm_cached_input_cost_per_1m_tokens_usd
    billable_input_tokens = max(0.0, input_tokens - cached_input_tokens)
    amount = (billable_input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
    amount += cached_input_tokens * cached_rate / 1_000_000
    detail = {
        "model": model_name,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "cached_input_tokens": int(cached_input_tokens),
        "input_cost_per_1m_tokens_usd": input_rate,
        "output_cost_per_1m_tokens_usd": output_rate,
        "cached_input_cost_per_1m_tokens_usd": cached_rate,
        "estimated_cost_usd": amount,
    }
    if amount <= 0:
        return None, detail
    return amount, detail


def _record_glm_cost(db: Session, script_run_id: int, glm_meta: Mapping[str, Any]) -> dict[str, Any]:
    amount, detail = _glm_usage_cost(glm_meta)
    repositories.add_script_run_cost(
        db,
        script_run_id,
        cost_amount=amount,
        cost_currency="USD",
        cost_source="glm_estimate",
    )
    return detail


_OPENAI_GROUPING_MODELS = ("gpt-4.1-nano", "gpt-4o-mini", "gpt-5-nano")

# OpenAI's reasoning-family models (o1/o3/o4/gpt-5*) reject any custom
# temperature - "does not support 0.0 with this model, only the default (1)
# value is supported" - confirmed live against gpt-5-nano. Checked by prefix
# rather than listing gpt-5-nano alone, since every model in this family
# shares the same restriction.
_OPENAI_REASONING_MODEL_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def _openai_model_supports_custom_temperature(model_name: str) -> bool:
    normalized = model_name.strip().lower()
    return not normalized.startswith(_OPENAI_REASONING_MODEL_PREFIXES)


def _call_openai_vision_summary(
    *,
    prompt: str,
    image_urls: list[str],
    model_name: str | None = None,
    allow_text_only: bool = False,
    image_resize_scale: float | None = None,
    temperature: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    api_key = str(settings.openai_api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("OpenAI API key is not configured in tds_api. Set THEFT_API_OPENAI_API_KEY.")
    if not image_urls and not allow_text_only:
        raise RuntimeError("No image URLs were provided for the OpenAI vision call.")

    selected_model = str(model_name or "gpt-4o-mini").strip()
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if image_urls:
        # Same OpenAI-compatible chat-completions shape as DeepSeek/GLM - reuses
        # the same generic download/crop/resize/base64-embed helper rather than
        # trusting OpenAI to fetch plain URLs itself.
        with ThreadPoolExecutor(max_workers=min(8, len(image_urls))) as executor:
            data_urls = list(
                executor.map(
                    lambda image_url: _download_image_data_url_for_deepseek(
                        image_url, resize_scale=image_resize_scale
                    ),
                    image_urls,
                )
            )
        for data_url in data_urls:
            content.append({"type": "image_url", "image_url": {"url": data_url}})

    request_body = {
        "model": selected_model,
        "messages": [{"role": "user", "content": content}],
        "response_format": {"type": "json_object"},
    }
    if temperature is not None and _openai_model_supports_custom_temperature(selected_model):
        request_body["temperature"] = temperature
    url = f"{str(settings.openai_base_url).rstrip('/')}/chat/completions"
    request = Request(
        url,
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=settings.openai_timeout_seconds) as response:
            raw_body = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI request failed with HTTP {exc.code}: {detail[:1000]}") from exc

    parsed = json.loads(raw_body)
    choices = parsed.get("choices") or []
    message_content = str(((choices[0] or {}).get("message") or {}).get("content") or "") if choices else ""
    result = _extract_json_object(message_content)
    raw_usage = parsed.get("usage") or {}
    # OpenAI's classic chat-completions usage object uses prompt_tokens/
    # completion_tokens, but some newer model families echo back
    # input_tokens/output_tokens instead (the Responses-API naming) even on
    # this endpoint - check both rather than assuming one, since a name miss
    # here silently zeroes out cost with no visible error.
    input_tokens = raw_usage.get("prompt_tokens", raw_usage.get("input_tokens"))
    output_tokens = raw_usage.get("completion_tokens", raw_usage.get("output_tokens"))
    cached_tokens = (
        (raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if raw_usage.get("prompt_tokens_details") is not None
        else (raw_usage.get("input_tokens_details") or {}).get("cached_tokens")
    )
    return result, {
        "provider": "tds_api_openai",
        "model": selected_model,
        "image_count": len(image_urls),
        "prompt": prompt,
        "image_urls": image_urls,
        "raw_response": parsed,
        "raw_usage": raw_usage,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_input_tokens": cached_tokens,
        },
    }


def _openai_model_cost_rates() -> dict[str, tuple[float, float]]:
    # Built lazily (not at module import time) so a live settings override is
    # always reflected instead of a rate baked in at process start.
    return {
        "gpt-4.1-nano": (
            settings.openai_gpt_4_1_nano_input_cost_per_1m_tokens_usd,
            settings.openai_gpt_4_1_nano_output_cost_per_1m_tokens_usd,
        ),
        "gpt-4o-mini": (
            settings.openai_gpt_4o_mini_input_cost_per_1m_tokens_usd,
            settings.openai_gpt_4o_mini_output_cost_per_1m_tokens_usd,
        ),
        "gpt-5-nano": (
            settings.openai_gpt_5_nano_input_cost_per_1m_tokens_usd,
            settings.openai_gpt_5_nano_output_cost_per_1m_tokens_usd,
        ),
    }


def _openai_usage_cost(openai_meta: Mapping[str, Any]) -> tuple[float | None, dict[str, Any]]:
    usage = openai_meta.get("usage") if isinstance(openai_meta.get("usage"), Mapping) else {}
    model_name = str(openai_meta.get("model") or "")
    input_tokens = _positive_float(usage.get("input_tokens")) or 0.0
    output_tokens = _positive_float(usage.get("output_tokens")) or 0.0
    cached_input_tokens = _positive_float(usage.get("cached_input_tokens")) or 0.0
    rates_by_model = _openai_model_cost_rates()
    normalized_model = model_name.strip().lower()
    matched_rates = next(
        (rates for key, rates in rates_by_model.items() if key.lower() == normalized_model),
        None,
    )
    if matched_rates is None:
        logger.warning(
            "No OpenAI cost rate configured for model=%r (known: %s); cost will record as 0.",
            model_name,
            sorted(rates_by_model.keys()),
        )
        matched_rates = (0.0, 0.0)
    input_rate, output_rate = matched_rates
    # OpenAI's published cached-input discount is 50% off the input rate - no
    # separate cached rate is published per model, unlike DeepSeek/GLM.
    cached_rate = input_rate * 0.5
    billable_input_tokens = max(0.0, input_tokens - cached_input_tokens)
    amount = (billable_input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
    amount += cached_input_tokens * cached_rate / 1_000_000
    detail = {
        "model": model_name,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "cached_input_tokens": int(cached_input_tokens),
        "input_cost_per_1m_tokens_usd": input_rate,
        "output_cost_per_1m_tokens_usd": output_rate,
        "cached_input_cost_per_1m_tokens_usd": cached_rate,
        "estimated_cost_usd": amount,
    }
    if amount <= 0:
        return None, detail
    return amount, detail


def _record_openai_cost(db: Session, script_run_id: int, openai_meta: Mapping[str, Any]) -> dict[str, Any]:
    amount, detail = _openai_usage_cost(openai_meta)
    repositories.add_script_run_cost(
        db,
        script_run_id,
        cost_amount=amount,
        cost_currency="USD",
        cost_source="openai_estimate",
    )
    return detail


# Maps a grouping_provider enum value to the real "vendor/model" string
# OpenRouter expects - adding a new OpenRouter-hosted model to test only
# means adding a line here (plus the matching entries in _GROUPING_PROVIDERS
# and the dashboard's PROVIDER_LABELS), not a new integration.
_OPENROUTER_MODELS: dict[str, str] = {
    # mimo-v2.5 is being retired by Xiaomi on 2026-10-21 (auto-routed to
    # v2.6-flash at v2.6 rates starting 2026-10-14 regardless) - kept here
    # so anything still pointed at it keeps working until then, but
    # openrouter-mimo-v2.6-flash is the one to actually select going forward.
    "openrouter-mimo-v2.5": "xiaomi/mimo-v2.5",
    "openrouter-mimo-v2.6-flash": "xiaomi/mimo-v2.6-flash",
    "openrouter-qwen3.8-flash": "qwen/qwen3.8-flash",
}


def _call_openrouter_vision_summary(
    *,
    prompt: str,
    image_urls: list[str],
    model_name: str,
    allow_text_only: bool = False,
    image_resize_scale: float | None = None,
    temperature: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    api_key = str(settings.openrouter_api_key or os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("OpenRouter API key is not configured in tds_api. Set THEFT_API_OPENROUTER_API_KEY.")
    if not image_urls and not allow_text_only:
        raise RuntimeError("No image URLs were provided for the OpenRouter vision call.")

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if image_urls:
        # Same OpenAI-compatible request shape as DeepSeek/GLM/OpenAI - reuses
        # the same generic download/crop/resize/base64-embed helper.
        with ThreadPoolExecutor(max_workers=min(8, len(image_urls))) as executor:
            data_urls = list(
                executor.map(
                    lambda image_url: _download_image_data_url_for_deepseek(
                        image_url, resize_scale=image_resize_scale
                    ),
                    image_urls,
                )
            )
        for data_url in data_urls:
            content.append({"type": "image_url", "image_url": {"url": data_url}})

    request_body = {
        "model": model_name,
        "messages": [{"role": "user", "content": content}],
        "response_format": {"type": "json_object"},
    }
    if temperature is not None:
        request_body["temperature"] = temperature
    url = f"{str(settings.openrouter_base_url).rstrip('/')}/chat/completions"
    request = Request(
        url,
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "X-Title": "TDS Grouping",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=settings.openrouter_timeout_seconds) as response:
            raw_body = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter request failed with HTTP {exc.code}: {detail[:1000]}") from exc

    parsed = json.loads(raw_body)
    choices = parsed.get("choices") or []
    message_content = str(((choices[0] or {}).get("message") or {}).get("content") or "") if choices else ""
    raw_usage = parsed.get("usage") or {}
    meta = {
        "provider": "tds_api_openrouter",
        "model": model_name,
        "image_count": len(image_urls),
        "prompt": prompt,
        "image_urls": image_urls,
        "raw_response": parsed,
        "raw_usage": raw_usage,
        # OpenRouter reports the real billed amount directly - no rate table
        # needed, unlike _openai_usage_cost.
        "usage": {
            "input_tokens": raw_usage.get("prompt_tokens"),
            "output_tokens": raw_usage.get("completion_tokens"),
            "cached_input_tokens": (raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "actual_cost_usd": raw_usage.get("cost"),
        },
    }
    message = ((choices[0] or {}).get("message") or {}) if choices else {}
    try:
        if message.get("refusal") or (choices and choices[0].get("finish_reason") == "content_filter"):
            raise ProviderRefusalError("Provider rejected the request (refusal/content filter); automatic retries stopped.")
        result = _extract_json_object(message_content)
    except ProviderRefusalError as exc:
        exc.meta = meta
        raise
    return result, meta


def _openrouter_usage_cost(openrouter_meta: Mapping[str, Any]) -> tuple[float | None, dict[str, Any]]:
    usage = openrouter_meta.get("usage") if isinstance(openrouter_meta.get("usage"), Mapping) else {}
    model_name = str(openrouter_meta.get("model") or "")
    reported_cost = usage.get("actual_cost_usd")
    try:
        amount = float(reported_cost) if reported_cost is not None and not isinstance(reported_cost, bool) else None
    except (TypeError, ValueError):
        amount = None
    if amount is not None and (not math.isfinite(amount) or amount < 0):
        amount = None
    detail = {
        "model": model_name,
        "input_tokens": int(_positive_float(usage.get("input_tokens")) or 0.0),
        "output_tokens": int(_positive_float(usage.get("output_tokens")) or 0.0),
        "cached_input_tokens": int(_positive_float(usage.get("cached_input_tokens")) or 0.0),
        "estimated_cost_usd": amount,
        "cost_is_actual_not_estimated": True,
    }
    return amount, detail


def _record_openrouter_cost(db: Session, script_run_id: int, openrouter_meta: Mapping[str, Any]) -> dict[str, Any]:
    amount, detail = _openrouter_usage_cost(openrouter_meta)
    repositories.add_script_run_cost(
        db,
        script_run_id,
        cost_amount=amount,
        cost_currency="USD",
        # Not "_estimate" - OpenRouter reports the real billed amount, this
        # isn't a rate-table computation like the deepseek/glm/openai sources.
        cost_source="openrouter_actual",
    )
    return detail


def _usage_cost_for_call_meta(call_meta: Mapping[str, Any]) -> tuple[float | None, dict[str, Any]]:
    # Picks the right cost formula (and pricing) for a single chunk's own
    # provider, rather than always pricing it as if it were Gemini - a batch's
    # chunks list can be a mix (main call on deepseek, verification on gemini).
    provider = str(call_meta.get("provider") or "")
    if provider == "tds_api_deepseek":
        return _deepseek_usage_cost(call_meta)
    if provider == "tds_api_glm":
        return _glm_usage_cost(call_meta)
    if provider == "tds_api_openai":
        return _openai_usage_cost(call_meta)
    if provider == "tds_api_openrouter":
        return _openrouter_usage_cost(call_meta)
    return _gemini_usage_cost(call_meta)


def _count_items_from_kiosk_vlm_result(result: Mapping[str, Any]) -> int:
    # customers_left_with_items is the model's explicit per-customer "who
    # carried what out" breakdown - the most directly attributable count, so
    # it takes priority whenever present. Falling back to a top-level field
    # first (as this used to) meant a response with a real, non-empty
    # customer breakdown but a merely-present suspected_total_count of 0
    # (a "no *additional hidden* items suspected" signal, not "nothing was
    # taken") silently reported 0 regardless of what was actually confirmed.
    has_customer_breakdown = False
    total_from_customers = 0
    for item in result.get("customers_left_with_items") or []:
        if not isinstance(item, Mapping):
            continue
        has_customer_breakdown = True
        try:
            total_from_customers += max(0, int(item.get("carried_out_count") or 0))
        except (TypeError, ValueError):
            continue
    if has_customer_breakdown:
        return total_from_customers
    for key in ("confirmed_visible_count", "total_items_taken_out", "suspected_total_count"):
        try:
            value = int(result.get(key) or 0)
            if value >= 0:
                return value
        except (TypeError, ValueError):
            continue
    return 0


def _trigger_frame_image_urls_for_identity(db: Session, trigger_id: int | None, *, limit: int = 6) -> list[str]:
    if trigger_id is None:
        return []
    try:
        assets = repositories.list_trigger_frame_assets(db, limit=1, trigger_id=int(trigger_id))
    except Exception:
        logger.exception("Could not load frame asset for identity reference trigger_id=%s", trigger_id)
        return []
    if not assets:
        return []
    frames = sorted(
        (frame for frame in (assets[0].get("frames") or []) if str(frame.get("status") or "").strip().lower() == "ok"),
        key=lambda frame: frame.get("frame_index") or 0,
    )
    urls: list[str] = []
    for frame in frames[: max(1, limit)]:
        image_url = str(frame.get("image_url") or "").strip()
        if image_url:
            urls.append(image_url)
    return urls


def _identity_reference_image_urls_for_session(db: Session, session_id: int | None) -> list[str]:
    # Entrance analysis used to build the customer gallery for kiosk matching;
    # with it disabled, these entry/exit trigger stills (already captured for
    # grouping) are given to Gemini instead so it can identify which candidate
    # in the kiosk footage is actually this session's customer before counting
    # items, rather than counting for whichever person the runner happened to
    # group evidence around.
    if session_id is None:
        return []
    try:
        session_row = repositories.get_session(db, int(session_id))
    except Exception:
        logger.exception("Could not load session for identity reference session_id=%s", session_id)
        return []
    entry_urls = _trigger_frame_image_urls_for_identity(db, session_row.get("entry_trigger_id"))
    exit_urls = _trigger_frame_image_urls_for_identity(db, session_row.get("exit_trigger_id"))
    return entry_urls + exit_urls


def _entry_customer_count_for_session(db: Session, session_id: int | None) -> int | None:
    # unique_customer_count is a grouping-stage estimate of how many distinct
    # people were visible together in the entry trigger's own frames - a
    # rough headcount hint for the kiosk model, not a guarantee (the kiosk
    # footage itself is still the definitive source for who's actually there).
    if session_id is None:
        return None
    try:
        session_row = repositories.get_session(db, int(session_id))
        entry_trigger_id = session_row.get("entry_trigger_id")
        if entry_trigger_id is None:
            return None
        count = repositories.get_trigger(db, int(entry_trigger_id)).get("unique_customer_count")
        return int(count) if count is not None else None
    except Exception:
        logger.exception("Could not load entry customer count for session_id=%s", session_id)
        return None


_KIOSK_BATCH_SCHEMA_INSTRUCTIONS = (
    "You are reviewing evidence images for retail loss analysis, covering several completely independent customer "
    "groups in one request - each group's own instructions below apply ONLY to that group's own numbered image "
    "range; never compare one group's images or conclusions against another group's. "
    "Return strict JSON only with schema: "
    '{"groups":[{"group_id":integer,"left_store":true|false,"confirmed_visible_count":integer,'
    '"suspected_total_count":integer,"visible_items":[{"type":string,"count":integer,"confidence":number}],'
    '"per_person_items":[{"person_id":integer|null,"status":string,'
    '"visible_items":[{"type":string,"count":integer,"confidence":number}],"suspected_hidden_count":integer,'
    '"carried_out_count":integer,"confidence":number}],'
    '"customers_left_with_items":[{"person_id":integer|null,"carried_out_count":integer,"confidence":number}],'
    '"hidden_item_suspected":true|false,"confidence":number,"reasoning_summary":string}]}. '
    "Include exactly one entry per group listed below, using its group_id."
)


def _build_kiosk_group_call_block(
    *,
    group_id: Any,
    prompt: str,
    image_count: int,
    image_offset: int,
    identity_reference_image_count: int,
    expected_customer_count: int | None,
) -> str:
    range_start = image_offset + 1
    range_end = image_offset + image_count
    reference_note = ""
    if identity_reference_image_count:
        customer_count_hint = (
            f"Entrance analysis estimated approximately {expected_customer_count} customer"
            f"{'s' if expected_customer_count != 1 else ''} entered together in this group - use this only as a "
            "rough guide for how many distinct people to expect, not a guarantee; the kiosk footage itself is the "
            "definitive source for who is actually there. "
            if expected_customer_count is not None and expected_customer_count > 0
            else ""
        )
        reference_note = (
            f"Images 1 to {identity_reference_image_count} (shared across every group in this request) show the "
            "store customer whose entry and exit are already confirmed - this is the specific customer you must "
            "evaluate for THIS group. First identify which person (if any) in this group's own images below is the "
            "same physical customer shown in those reference images, based on clothing, build, and hair - do not "
            "assume it is whichever person the evidence happens to be centered on. Only count items carried out by "
            "that confirmed customer; ignore items associated with any other person visible in this group's "
            "evidence. " + customer_count_hint
        )
    return (
        f"=== Group {group_id} (use images {range_start} to {range_end} ONLY for this group) ===\n"
        f"{reference_note}"
        "This group's own instructions (ignore any image numbering mentioned inside them - the range above is "
        f"authoritative for this combined request):\n{prompt}\n"
    )


def _complete_kiosk_summary_with_tds_gemini(
    db: Session,
    kiosk_summary: dict[str, Any] | None,
    *,
    identity_reference_image_urls: list[str] | None = None,
    expected_customer_count: int | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    # Every group that still needs Gemini analysis is sent in ONE combined
    # call instead of one call per group - a session's kiosk videos can
    # produce several groups (one per tracked customer per video, now
    # possibly across several videos batched into one job - see
    # run_kiosk_for_session), and batching avoids paying a separate Gemini
    # request (and its fixed prompt/instruction overhead) per group.
    if not kiosk_summary:
        return kiosk_summary, {
            "status": "skipped",
            "skip_reason": "no_kiosk_summary",
            "provider": "tds_api_gemini",
            "groups": [],
            "detected_total_items": 0,
        }
    groups = kiosk_summary.get("groups")
    if not isinstance(groups, list):
        return kiosk_summary, {
            "status": "skipped",
            "skip_reason": "no_kiosk_groups",
            "provider": "tds_api_gemini",
            "groups": [],
            "detected_total_items": 0,
        }

    enriched_groups: list[dict[str, Any]] = []
    diagnostics_groups: list[dict[str, Any]] = []
    match_diagnostics = (
        dict(kiosk_summary.get("match_diagnostics") or {})
        if isinstance(kiosk_summary.get("match_diagnostics"), Mapping)
        else {}
    )

    # First pass: resolve each group's prompt/image_urls and split into
    # "needs a call" vs "already resolved" (skipped/failed by the runner
    # before it even reached Gemini) - identical validation to before, just
    # deferring the actual dispatch until every group has been collected.
    pending_calls: list[tuple[dict[str, Any], dict[str, Any], str, list[str]]] = []
    for group in groups:
        if not isinstance(group, dict):
            continue
        enriched_group = dict(group)
        diagnostics_group = {
            "group_id": enriched_group.get("group_id"),
            "vlm_pending": bool(enriched_group.get("vlm_pending")),
        }
        prompt = str(enriched_group.get("vlm_prompt") or "").strip()
        image_urls = [
            str(url).strip()
            for url in (enriched_group.get("llm_input_image_urls") or [])
            if str(url).strip()
        ]
        diagnostics_group["prompt"] = prompt
        if not image_urls:
            image_urls = [
                _spaces_download_url_for_object_key(str(upload["object_key"]))
                for upload in (enriched_group.get("llm_input_image_uploads") or [])
                if isinstance(upload, Mapping) and str(upload.get("object_key") or "").strip()
            ]
            if image_urls:
                enriched_group["llm_input_image_urls"] = image_urls
        diagnostics_group["image_urls"] = image_urls
        if enriched_group.get("vlm_pending") and prompt and not image_urls:
            diagnostics_group["status"] = "failed"
            diagnostics_group["error"] = (
                f"Kiosk group {enriched_group.get('group_id')} requires TDS Gemini, "
                "but runner returned no evidence image URLs or Spaces object keys."
            )
            diagnostics_groups.append(diagnostics_group)
            raise GeminiKioskSummaryError(
                diagnostics_group["error"],
                diagnostics={
                    "provider": "tds_api_gemini",
                    "groups": diagnostics_groups,
                    "detected_total_items": 0,
                },
            )
        if enriched_group.get("vlm_pending") and prompt and image_urls:
            pending_calls.append((enriched_group, diagnostics_group, prompt, image_urls))
        else:
            meta_status = str((enriched_group.get("vlm_meta") or {}).get("status") or "").strip()
            diagnostics_group["status"] = "skipped"
            diagnostics_group["skip_reason"] = meta_status or "runner_completed_without_tds_gemini"
            diagnostics_group["result"] = (enriched_group.get("kiosk_event_summary") or {}).get("vlm_result")
            diagnostics_group["meta"] = enriched_group.get("vlm_meta")
            enriched_groups.append(enriched_group)
            diagnostics_groups.append(diagnostics_group)

    if pending_calls:
        reference_images = list(identity_reference_image_urls or [])
        call_image_urls = list(reference_images)
        call_blocks: list[str] = []
        offset = len(reference_images)
        for enriched_group, _diagnostics_group, prompt, image_urls in pending_calls:
            call_blocks.append(
                _build_kiosk_group_call_block(
                    group_id=enriched_group.get("group_id"),
                    prompt=prompt,
                    image_count=len(image_urls),
                    image_offset=offset,
                    identity_reference_image_count=len(reference_images),
                    expected_customer_count=expected_customer_count,
                )
            )
            call_image_urls.extend(image_urls)
            offset += len(image_urls)
        call_prompt = _KIOSK_BATCH_SCHEMA_INSTRUCTIONS + "\n\n" + "\n".join(call_blocks)

        try:
            batch_result, vlm_meta = _call_kiosk_vision(db, prompt=call_prompt, image_urls=call_image_urls)
        except Exception as exc:
            for _enriched_group, diagnostics_group, _prompt, _image_urls in pending_calls:
                diagnostics_group["status"] = "failed"
                diagnostics_group["error"] = str(exc)
                diagnostics_groups.append(diagnostics_group)
            raise GeminiKioskSummaryError(
                f"TDS Gemini failed for a batch of {len(pending_calls)} kiosk group(s): {exc}",
                diagnostics={
                    "provider": "tds_api_gemini",
                    "groups": diagnostics_groups,
                    "detected_total_items": 0,
                },
            ) from exc

        results_by_group_id = {
            str(entry.get("group_id")): entry
            for entry in (batch_result.get("groups") or [])
            if isinstance(entry, Mapping)
        }
        for enriched_group, diagnostics_group, _prompt, _image_urls in pending_calls:
            group_key = str(enriched_group.get("group_id"))
            vlm_result = results_by_group_id.get(group_key)
            if vlm_result is None:
                diagnostics_group["status"] = "failed"
                diagnostics_group["error"] = (
                    f"Gemini's batched response did not include a result for group_id={group_key}."
                )
                diagnostics_groups.append(diagnostics_group)
                enriched_groups.append(enriched_group)
                continue
            enriched_group["vlm_result"] = vlm_result
            enriched_group["vlm_meta"] = vlm_meta
            enriched_group["vlm_pending"] = False
            diagnostics_group["status"] = "success"
            diagnostics_group["result"] = vlm_result
            diagnostics_group["meta"] = vlm_meta
            kiosk_event_summary = dict(enriched_group.get("kiosk_event_summary") or {})
            kiosk_event_summary["total_items_taken_out"] = _count_items_from_kiosk_vlm_result(vlm_result)
            kiosk_event_summary["vlm_result"] = vlm_result
            enriched_group["kiosk_event_summary"] = kiosk_event_summary
            diagnostics_group["group_detected_total_items"] = kiosk_event_summary["total_items_taken_out"]
            enriched_groups.append(enriched_group)
            diagnostics_groups.append(diagnostics_group)

    detected_total = sum(
        int((group.get("kiosk_event_summary") or {}).get("total_items_taken_out") or 0) for group in enriched_groups
    )
    for diagnostics_group in diagnostics_groups:
        diagnostics_group.setdefault(
            "group_detected_total_items",
            next(
                (
                    int((group.get("kiosk_event_summary") or {}).get("total_items_taken_out") or 0)
                    for group in enriched_groups
                    if str(group.get("group_id")) == str(diagnostics_group.get("group_id"))
                ),
                0,
            ),
        )

    completed_summary = {
        **kiosk_summary,
        "groups": enriched_groups,
        "detected_total_items": detected_total,
        "vlm_completed_by": "tds_api",
    }
    diagnostics = {
        "status": "success",
        "provider": "tds_api_gemini",
        "model": settings.kiosk_gemini_model,
        "groups": diagnostics_groups,
        "detected_total_items": detected_total,
        "match_diagnostics": match_diagnostics,
    }
    if not enriched_groups:
        diagnostics["status"] = "skipped"
        diagnostics["skip_reason"] = str(match_diagnostics.get("gemini_skip_reason") or "no_kiosk_groups")
        diagnostics["message"] = str(
            match_diagnostics.get("gemini_skip_message")
            or "Gemini skipped because the kiosk runner produced no groups to summarize."
        )
    elif all(str(group.get("status") or "") == "skipped" for group in diagnostics_groups):
        diagnostics["status"] = "skipped"
        diagnostics["skip_reason"] = str(
            match_diagnostics.get("gemini_skip_reason")
            or next(
                (
                    str(group.get("skip_reason") or "")
                    for group in diagnostics_groups
                    if str(group.get("skip_reason") or "").strip()
                ),
                "runner_skipped_all_groups",
            )
        )
        diagnostics["message"] = str(
            match_diagnostics.get("gemini_skip_message")
            or "Gemini skipped because the kiosk runner did not produce usable evidence groups."
        )
    return completed_summary, diagnostics


def _kiosk_summary_requires_tds_gemini(kiosk_summary: Mapping[str, Any] | None) -> bool:
    if not isinstance(kiosk_summary, Mapping):
        return False
    groups = kiosk_summary.get("groups")
    if not isinstance(groups, list):
        return False
    for group in groups:
        if not isinstance(group, Mapping):
            continue
        prompt = str(group.get("vlm_prompt") or "").strip()
        image_urls = [
            str(url).strip()
            for url in (group.get("llm_input_image_urls") or [])
            if str(url).strip()
        ]
        image_uploads = [
            upload
            for upload in (group.get("llm_input_image_uploads") or [])
            if isinstance(upload, Mapping) and str(upload.get("object_key") or "").strip()
        ]
        if group.get("vlm_pending") and prompt and (image_urls or image_uploads):
            return True
    return False


def _finalize_remote_entry_script_run(
    db: Session,
    *,
    script_run: dict[str, Any],
    remote_result: RemoteRunnerResult,
) -> ScriptExecutionResult:
    if (
        str(script_run.get("status") or "").strip().lower() != "running"
        and not _script_run_was_stale_timeout_forced(script_run)
    ):
        return ScriptExecutionResult(
            script_run_id=int(script_run["id"]),
            runner_job_id=str(script_run.get("runner_job_id") or ""),
            script_name="entry",
            model_name=script_run.get("model_name"),
            status=str(script_run.get("status") or "success"),
            command=["runpod_serverless", "entry"],
            stdout=str(script_run.get("stdout_log") or ""),
            stderr=str(script_run.get("stderr_log") or ""),
            message="Runpod callback already processed for this script run.",
        )
    runner_payload = dict(script_run.get("runner_payload") or {})
    script_run_id = int(script_run["id"])
    session_id = int(script_run["session_id"]) if script_run.get("session_id") is not None else None
    trigger_id = int(script_run["trigger_id"]) if script_run.get("trigger_id") is not None else None
    location_id = int(runner_payload["location_id"])
    video_path = str(runner_payload["video_path"])
    output_dir = Path(str(runner_payload["output_dir"]))
    gallery_state_path = Path(str(runner_payload["gallery_state_path"]))
    video_asset_id = int(runner_payload["video_asset_id"])
    processed_video_url = str(remote_result.processed_video_url or runner_payload.get("processed_video_url") or "")
    repositories.assign_script_run_runner_job(
        db,
        script_run_id,
        runner_job_id=str(script_run.get("runner_job_id") or ""),
        runner_payload={
            **runner_payload,
            "processed_video_url": processed_video_url or runner_payload.get("processed_video_url"),
            "log_object_key": remote_result.log_object_key or runner_payload.get("log_object_key"),
            "log_url": remote_result.log_url or runner_payload.get("log_url"),
        },
    )
    video_asset_row = repositories.get_video_asset(db, video_asset_id)
    trigger = repositories.get_trigger(db, int(trigger_id)) if trigger_id is not None else None
    session = repositories.get_session(db, session_id) if session_id is not None else None

    remote_status = "success" if remote_result.status == "success" else "failed"
    repositories.finish_script_run(
        db,
        script_run_id,
        status=remote_status,
        stdout_log=remote_result.stdout,
        stderr_log=remote_result.stderr,
    )
    _record_remote_runner_cost(db, script_run_id, remote_result)
    result = ScriptExecutionResult(
        script_run_id=script_run_id,
        runner_job_id=str(script_run.get("runner_job_id") or ""),
        script_name="entry",
        model_name=script_run.get("model_name"),
        status=remote_status,
        command=["runpod_serverless", "entry"],
        stdout=remote_result.stdout,
        stderr=remote_result.stderr,
    )
    if result.status != "success":
        repositories.update_video_asset_status(db, video_asset_id, "issue")
        return result
    if not remote_result.tracking_summary:
        repositories.update_video_asset_status(db, video_asset_id, "issue")
        stderr = f"{result.stderr}\nRemote runner did not return tracking_summary.".strip()
        _record_followup_failure(
            db,
            script_run_id=result.script_run_id,
            session_id=session_id,
            trigger_id=trigger_id,
            script_name="entry",
            model_name=str(script_run.get("model_name") or "remote_runner_tracking_summary_missing"),
            stdout=result.stdout,
            stderr=stderr,
        )
        return ScriptExecutionResult(
            script_run_id=result.script_run_id,
            runner_job_id=result.runner_job_id,
            script_name=result.script_name,
            model_name=result.model_name,
            status="failed",
            command=result.command,
            stdout=result.stdout,
            stderr=stderr,
        )
    _write_remote_entry_summaries(
        video_path=video_path,
        output_dir=output_dir,
        tracking_summary=remote_result.tracking_summary,
        reid_views_summary=remote_result.reid_views_summary,
    )
    try:
        _sync_gallery_state_after_entry(
            location_id=location_id,
            session_id=session_id,
            video_asset_id=video_asset_id,
            exit_trigger_id=trigger_id,
            video_path=video_path,
            output_dir=output_dir,
            gallery_state_path=gallery_state_path,
            enter_time=(
                session.get("start_time")
                if session
                else (trigger.get("trigger_time") if trigger else video_asset_row.get("captured_start_time"))
            ),
            leave_time=(trigger.get("trigger_time") if trigger else video_asset_row.get("captured_end_time")),
            captured_start_time=video_asset_row.get("captured_start_time"),
            captured_end_time=video_asset_row.get("captured_end_time"),
        )
    except Exception as exc:
        repositories.update_video_asset_status(db, video_asset_id, "issue")
        stderr = f"{result.stderr}\nGallery persistence failed: {exc}".strip()
        _record_followup_failure(
            db,
            script_run_id=result.script_run_id,
            session_id=session_id,
            trigger_id=trigger_id,
            script_name="entry",
            model_name=str(script_run.get("model_name") or "remote_runner_gallery_persistence"),
            stdout=result.stdout,
            stderr=stderr,
        )
        return ScriptExecutionResult(
            script_run_id=result.script_run_id,
            runner_job_id=result.runner_job_id,
            script_name=result.script_name,
            model_name=result.model_name,
            status="failed",
            command=result.command,
            stdout=result.stdout,
            stderr=stderr,
        )
    if not remote_result.processed_video_object_key:
        repositories.update_video_asset_status(db, video_asset_id, "issue")
        stderr = f"{result.stderr}\nRemote runner did not return processed video object key.".strip()
        _record_followup_failure(
            db,
            script_run_id=result.script_run_id,
            session_id=session_id,
            trigger_id=trigger_id,
            script_name="entry",
            model_name=str(script_run.get("model_name") or "remote_runner_processed_video_missing"),
            stdout=result.stdout,
            stderr=stderr,
        )
        return ScriptExecutionResult(
            script_run_id=result.script_run_id,
            runner_job_id=result.runner_job_id,
            script_name=result.script_name,
            model_name=result.model_name,
            status="failed",
            command=result.command,
            stdout=result.stdout,
            stderr=stderr,
        )
    _apply_processed_video_upload_result(
        db,
        video_asset_row=video_asset_row,
        object_key=remote_result.processed_video_object_key,
        video_url=processed_video_url,
    )
    session_id = script_run.get("session_id")
    try:
        completed_kiosk_summary = _complete_kiosk_summary_with_tds_gemini(db, remote_result.kiosk_summary)
    except Exception as exc:
        repositories.update_video_asset_status(db, video_asset_id, "issue")
        stderr = f"{result.stderr}\nTDS API Gemini kiosk summary failed: {exc}".strip()
        repositories.revise_script_run(
            db,
            result.script_run_id,
            status="failed",
            stdout_log=result.stdout,
            stderr_log=stderr,
        )
        if session_id is not None:
            repositories.update_session_fields(
                db,
                session_id=int(session_id),
                status="issue",
                issue_reason=f"TDS API Gemini kiosk summary failed: {exc}",
            )
        return ScriptExecutionResult(
            script_run_id=result.script_run_id,
            runner_job_id=result.runner_job_id,
            script_name=result.script_name,
            model_name=result.model_name,
            status="failed",
            command=result.command,
            stdout=result.stdout,
            stderr=stderr,
        )
    if session_id is not None and completed_kiosk_summary:
        session_row = repositories.get_session(db, int(session_id))
        existing_summary = dict(session_row.get("result_summary") or {})
        kiosk_runs = dict(existing_summary.get("kiosk_runs") or {})
        kiosk_runs[str(video_asset_id)] = completed_kiosk_summary
        cumulative_detected_total = sum(
            int(run.get("detected_total_items") or 0)
            for run in kiosk_runs.values()
            if isinstance(run, dict)
        )
        merged_summary = {
            **existing_summary,
            "kiosk_runs": kiosk_runs,
            "kiosk_detected_total_items": cumulative_detected_total,
            "last_kiosk_video_asset_id": video_asset_id,
        }
        repositories.update_session_summary(
            db,
            session_id=int(session_id),
            status="pending",
            result_summary=merged_summary,
        )
        session_videos = repositories.list_session_video_assets(
            db,
            session_id=int(session_id),
            section="kiosk",
        )
        has_pending_kiosk = any(
            str(item.get("video_status") or "").strip().lower()
            in {"not_retrieved", "retrieving", "ready", "processing"}
            for item in session_videos
        )
        if not has_pending_kiosk:
            repositories.finalize_session_result(
                db,
                session_id=int(session_id),
                kiosk_total_items=cumulative_detected_total,
                tolerance=1,
                extra_result_summary=merged_summary,
            )
    return result


def _finalize_remote_kiosk_script_run(
    db: Session,
    *,
    script_run: dict[str, Any],
    remote_result: RemoteRunnerResult,
) -> ScriptExecutionResult:
    if (
        str(script_run.get("status") or "").strip().lower() != "running"
        and not _script_run_was_stale_timeout_forced(script_run)
    ):
        return ScriptExecutionResult(
            script_run_id=int(script_run["id"]),
            runner_job_id=str(script_run.get("runner_job_id") or ""),
            script_name="kiosk",
            model_name=script_run.get("model_name"),
            status=str(script_run.get("status") or "success"),
            command=["runpod_serverless", "kiosk"],
            stdout=str(script_run.get("stdout_log") or ""),
            stderr=str(script_run.get("stderr_log") or ""),
            message="Runpod callback already processed for this script run.",
        )
    runner_payload = dict(script_run.get("runner_payload") or {})
    script_run_id = int(script_run["id"])
    # Kiosk jobs now cover every kiosk video for one session in a single
    # RunPod call - runner_payload carries "video_asset_ids" (plural) going
    # forward; "video_asset_id" (singular) is only read as a fallback for a
    # job already in flight from before this change was deployed.
    video_asset_ids: list[int] = (
        [int(v) for v in runner_payload["video_asset_ids"]]
        if runner_payload.get("video_asset_ids")
        else [int(runner_payload["video_asset_id"])]
    )
    processed_video_url = str(remote_result.processed_video_url or runner_payload.get("processed_video_url") or "")
    repositories.assign_script_run_runner_job(
        db,
        script_run_id,
        runner_job_id=str(script_run.get("runner_job_id") or ""),
        runner_payload={
            **runner_payload,
            "processed_video_url": processed_video_url or runner_payload.get("processed_video_url"),
            "log_object_key": remote_result.log_object_key or runner_payload.get("log_object_key"),
            "log_url": remote_result.log_url or runner_payload.get("log_url"),
        },
    )
    video_asset_rows = {video_asset_id: repositories.get_video_asset(db, video_asset_id) for video_asset_id in video_asset_ids}

    def _mark_all_kiosk_video_assets_issue() -> None:
        for asset_id in video_asset_ids:
            repositories.update_video_asset_status(db, asset_id, "issue")

    remote_status = "success" if remote_result.status == "success" else "failed"
    repositories.finish_script_run(
        db,
        script_run_id,
        status=remote_status,
        stdout_log=remote_result.stdout,
        stderr_log=remote_result.stderr,
    )
    _record_remote_runner_cost(db, script_run_id, remote_result)
    result = ScriptExecutionResult(
        script_run_id=script_run_id,
        runner_job_id=str(script_run.get("runner_job_id") or ""),
        script_name="kiosk",
        model_name=script_run.get("model_name"),
        status=remote_status,
        command=["runpod_serverless", "kiosk"],
        stdout=remote_result.stdout,
        stderr=remote_result.stderr,
    )
    session_id = script_run.get("session_id")

    def persist_gemini_log(payload: Mapping[str, Any]) -> None:
        repositories.assign_script_run_runner_job(
            db,
            script_run_id,
            runner_job_id=str(script_run.get("runner_job_id") or ""),
            runner_payload={
                **dict(script_run.get("runner_payload") or {}),
                **dict(payload),
            },
        )

    def sync_gemini_script_run_payload(target_script_run_id: int | None, payload: Mapping[str, Any]) -> None:
        # finish_script_run() (used to close out gemini_script_run_id below)
        # only ever writes stdout_log/stderr_log, never runner_payload - and
        # get_session_pipeline_log_details/readGeminiLog specifically reads
        # runner_payload.gemini_log off whichever "kiosk" script_run has the
        # highest id (gemini_script_run_id, created after the original
        # dispatch script_run_id). Without this, that field is never set on
        # the row the UI actually resolves as "latest", even though
        # persist_gemini_log correctly wrote it onto the older one.
        if target_script_run_id is None:
            return
        try:
            existing = repositories.get_script_run(db, target_script_run_id)
        except Exception:
            logger.exception(
                "Could not load gemini script_run for payload sync script_run_id=%s", target_script_run_id
            )
            existing = {}
        repositories.assign_script_run_runner_job(
            db,
            target_script_run_id,
            runner_job_id=str(existing.get("runner_job_id") or ""),
            runner_payload={
                **dict(existing.get("runner_payload") or {}),
                **dict(payload),
            },
        )

    if result.status != "success":
        _mark_all_kiosk_video_assets_issue()
        if session_id is not None:
            repositories.update_session_fields(
                db,
                session_id=int(session_id),
                status="issue",
                issue_reason=remote_result.stderr or "Kiosk analysis failed in the remote runner.",
        )
        return result
    persist_gemini_log(
        {
            "gemini_log": {
                "status": "pending",
                "message": "Waiting for TDS Gemini kiosk enrichment.",
            }
        }
    )
    has_any_processed_video = bool(remote_result.processed_videos) or bool(remote_result.processed_video_object_key)
    if not has_any_processed_video:
        _mark_all_kiosk_video_assets_issue()
        stderr = f"{result.stderr}\nRemote runner did not return any processed video object key.".strip()
        repositories.revise_script_run(
            db,
            result.script_run_id,
            status="failed",
            stdout_log=result.stdout,
            stderr_log=stderr,
        )
        if session_id is not None:
            repositories.update_session_fields(
                db,
                session_id=int(session_id),
                status="issue",
                issue_reason="Kiosk analysis finished without a processed video object key.",
            )
        return ScriptExecutionResult(
            script_run_id=result.script_run_id,
            runner_job_id=result.runner_job_id,
            script_name=result.script_name,
            model_name=result.model_name,
            status="failed",
            command=result.command,
            stdout=result.stdout,
            stderr=stderr,
        )
    if session_id is not None and not remote_result.kiosk_summary:
        _mark_all_kiosk_video_assets_issue()
        stderr = f"{result.stderr}\nRemote runner did not return kiosk summary.".strip()
        repositories.revise_script_run(
            db,
            result.script_run_id,
            status="failed",
            stdout_log=result.stdout,
            stderr_log=stderr,
        )
        repositories.update_session_fields(
            db,
            session_id=int(session_id),
            status="issue",
            issue_reason="Kiosk analysis finished without kiosk summary data.",
        )
        return ScriptExecutionResult(
            script_run_id=result.script_run_id,
            runner_job_id=result.runner_job_id,
            script_name=result.script_name,
            model_name=result.model_name,
            status="failed",
            command=result.command,
            stdout=result.stdout,
            stderr=stderr,
        )
    gemini_script_run_id: int | None = None
    if _kiosk_summary_requires_tds_gemini(remote_result.kiosk_summary):
        gemini_script_run_id = _create_gemini_script_run(
            db,
            session_id=int(session_id) if session_id is not None else None,
            trigger_id=None,
            script_name="kiosk",
            model_name=f"{_current_kiosk_model_name(db)}_kiosk_summary",
            runner_payload={
                "parent_script_run_id": result.script_run_id,
                "video_asset_ids": video_asset_ids,
                "session_id": int(session_id) if session_id is not None else None,
                "source": "tds_api_kiosk_enrichment",
            },
        )
    try:
        identity_reference_image_urls = _identity_reference_image_urls_for_session(db, session_id)
        expected_customer_count = _entry_customer_count_for_session(db, session_id)
        completed_kiosk_summary, gemini_log = _complete_kiosk_summary_with_tds_gemini(
            db,
            remote_result.kiosk_summary,
            identity_reference_image_urls=identity_reference_image_urls,
            expected_customer_count=expected_customer_count,
        )
        gemini_status = str(gemini_log.get("status") or "success")
        gemini_cost = (
            _record_gemini_log_cost(db, gemini_script_run_id, gemini_log)
            if gemini_script_run_id is not None
            else {}
        )
        if gemini_script_run_id is not None:
            repositories.finish_script_run(
                db,
                gemini_script_run_id,
                status="success" if gemini_status != "failed" else "failed",
                stdout_log=json.dumps(gemini_log, indent=2, default=str),
                stderr_log="" if gemini_status != "failed" else str(gemini_log.get("error") or "Gemini kiosk summary failed."),
            )
        gemini_summary_payload = {
            "gemini_log": {
                "script_run_id": gemini_script_run_id,
                "status": gemini_status,
                "cost": gemini_cost,
                **{key: value for key, value in gemini_log.items() if key != "status"},
            }
        }
        persist_gemini_log(gemini_summary_payload)
        sync_gemini_script_run_payload(gemini_script_run_id, gemini_summary_payload)
    except GeminiKioskSummaryError as exc:
        if gemini_script_run_id is not None:
            repositories.finish_script_run(
                db,
                gemini_script_run_id,
                status="failed",
                stdout_log=json.dumps(dict(exc.diagnostics or {}), indent=2, default=str),
                stderr_log=str(exc),
            )
        gemini_error_payload = {
            "gemini_log": {
                "script_run_id": gemini_script_run_id,
                "status": "failed",
                "error": str(exc),
                **dict(exc.diagnostics or {}),
            }
        }
        persist_gemini_log(gemini_error_payload)
        sync_gemini_script_run_payload(gemini_script_run_id, gemini_error_payload)
        _mark_all_kiosk_video_assets_issue()
        stderr = f"{result.stderr}\nTDS API Gemini kiosk summary failed: {exc}".strip()
        repositories.revise_script_run(
            db,
            result.script_run_id,
            status="failed",
            stdout_log=result.stdout,
            stderr_log=stderr,
        )
        if session_id is not None:
            repositories.update_session_fields(
                db,
                session_id=int(session_id),
                status="issue",
                issue_reason=f"TDS API Gemini kiosk summary failed: {exc}",
            )
        return ScriptExecutionResult(
            script_run_id=result.script_run_id,
            runner_job_id=result.runner_job_id,
            script_name=result.script_name,
            model_name=result.model_name,
            status="failed",
            command=result.command,
            stdout=result.stdout,
            stderr=stderr,
        )
    except Exception as exc:
        if gemini_script_run_id is not None:
            repositories.finish_script_run(
                db,
                gemini_script_run_id,
                status="failed",
                stdout_log="",
                stderr_log=str(exc),
            )
        gemini_exception_payload = {
            "gemini_log": {
                "script_run_id": gemini_script_run_id,
                "status": "failed",
                "error": str(exc),
            }
        }
        persist_gemini_log(gemini_exception_payload)
        sync_gemini_script_run_payload(gemini_script_run_id, gemini_exception_payload)
        _mark_all_kiosk_video_assets_issue()
        stderr = f"{result.stderr}\nTDS API Gemini kiosk summary failed: {exc}".strip()
        repositories.revise_script_run(
            db,
            result.script_run_id,
            status="failed",
            stdout_log=result.stdout,
            stderr_log=stderr,
        )
        if session_id is not None:
            repositories.update_session_fields(
                db,
                session_id=int(session_id),
                status="issue",
                issue_reason=f"TDS API Gemini kiosk summary failed: {exc}",
            )
        return ScriptExecutionResult(
            script_run_id=result.script_run_id,
            runner_job_id=result.runner_job_id,
            script_name=result.script_name,
            model_name=result.model_name,
            status="failed",
            command=result.command,
            stdout=result.stdout,
            stderr=stderr,
        )
    # Applied BEFORE the has_pending_kiosk check below, not after - that check
    # looks at every kiosk video_asset's current status to decide whether this
    # was the last one still outstanding, and this run's own video(s) are
    # still sitting at 'processing' (unchanged since dispatch) until this
    # call updates them. Checking first meant every invocation always saw its
    # own video as "still pending" and skipped finalize_session_result no
    # matter what - for a multi-video session, neither run's check ever
    # caught the true "everything's done" moment, so the session sat at
    # status='pending' forever even after both kiosk videos genuinely
    # finished (confirmed live on session 243).
    if remote_result.processed_videos:
        for entry in remote_result.processed_videos:
            entry_video_asset_id = int(entry.get("video_asset_id"))
            entry_video_asset_row = video_asset_rows.get(entry_video_asset_id)
            entry_object_key = entry.get("processed_video_object_key")
            if entry_video_asset_row is None or not entry_object_key:
                continue
            _apply_processed_video_upload_result(
                db,
                video_asset_row=entry_video_asset_row,
                object_key=str(entry_object_key),
                video_url=entry.get("processed_video_url"),
            )
    elif video_asset_rows:
        # Fallback for a job dispatched before this multi-video change - the
        # response only ever carried one processed video for one video_asset.
        _apply_processed_video_upload_result(
            db,
            video_asset_row=next(iter(video_asset_rows.values())),
            object_key=remote_result.processed_video_object_key,
            video_url=processed_video_url,
        )

    if session_id is not None and completed_kiosk_summary:
        # A session's kiosk videos are now all dispatched together as one
        # RunPod job (see run_kiosk_for_session), so this normally only ever
        # runs once per session - but a video that becomes ready for analysis
        # AFTER this batch was already claimed still forms its own separate
        # job/script_run, so this keeps summing across script_runs (keyed by
        # script_run_id, since one script_run can now cover several
        # video_asset_ids) rather than overwriting, same reasoning as the
        # identical fix already applied to _finalize_remote_entry_script_run
        # above for this exact section="kiosk" video-asset relationship.
        session_row = repositories.get_session(db, int(session_id))
        existing_summary = dict(session_row.get("result_summary") or {})
        kiosk_runs = dict(existing_summary.get("kiosk_runs") or {})
        kiosk_runs[str(script_run_id)] = completed_kiosk_summary
        cumulative_detected_total = sum(
            int(run.get("detected_total_items") or 0)
            for run in kiosk_runs.values()
            if isinstance(run, dict)
        )
        merged_summary = {
            **existing_summary,
            "kiosk_runs": kiosk_runs,
            "kiosk_detected_total_items": cumulative_detected_total,
            "last_kiosk_video_asset_ids": video_asset_ids,
        }
        repositories.update_session_summary(
            db,
            session_id=int(session_id),
            status="pending",
            result_summary=merged_summary,
        )
        session_videos = repositories.list_session_video_assets(
            db,
            session_id=int(session_id),
            section="kiosk",
        )
        has_pending_kiosk = any(
            str(item.get("video_status") or "").strip().lower()
            in {"not_retrieved", "retrieving", "ready", "processing"}
            for item in session_videos
        )
        if not has_pending_kiosk:
            repositories.finalize_session_result(
                db,
                session_id=int(session_id),
                kiosk_total_items=cumulative_detected_total,
                tolerance=1,
                extra_result_summary=merged_summary,
            )
    return result


def process_runpod_webhook(
    db: Session,
    *,
    kind: str,
    body: dict[str, Any],
    token: str | None = None,
) -> dict[str, Any]:
    secret = str(settings.runpod_webhook_secret or "").strip()
    if secret and token != secret:
        raise PermissionError("Invalid Runpod webhook token.")

    job_id = str(body.get("id") or body.get("jobId") or "").strip()
    script_run_id_value = body.get("script_run_id")
    script_run = None
    if job_id:
        script_run = repositories.get_script_run_by_runner_job_id(db, job_id)
    elif script_run_id_value is not None:
        try:
            script_run = repositories.get_script_run(db, int(script_run_id_value))
        except (TypeError, ValueError) as exc:
            raise ValueError("Runpod webhook payload has invalid script_run_id.") from exc
    else:
        raise ValueError("Runpod webhook payload is missing job id.")
    if script_run is None:
        raise ValueError("Runpod webhook does not match any script_run.")

    effective_body = body
    runner_job_id = str(script_run.get("runner_job_id") or job_id or "").strip()
    normalized_kind = str(kind or "").strip().lower()
    if not isinstance(body.get("output"), dict):
        if not runner_job_id:
            raise ValueError("Runpod webhook is missing runner job id for status fetch.")
        script_name = str(script_run.get("script_name") or normalized_kind or "").strip().lower()
        if script_name not in {"entry", "kiosk", "grouping"}:
            raise ValueError("Unsupported Runpod webhook kind.")
        effective_body = _fetch_runpod_status_with_retries(
            runner_job_id=runner_job_id,
            script_name=script_name,
            attempts=3,
            sleep_seconds=2.0,
        )

    runpod_status, remote_result = _remote_runner_result_from_runpod_body(effective_body)
    if not _is_runpod_terminal_status(runpod_status):
        logger.info(
            "Runpod webhook received before terminal state for job_id=%s script_run_id=%s kind=%s status=%s",
            runner_job_id or job_id,
            script_run.get("id"),
            normalized_kind,
            runpod_status or "UNKNOWN",
        )
        return {
            "ok": True,
            "job_id": runner_job_id or job_id,
            "script_run_id": int(script_run["id"]),
            "runpod_status": runpod_status,
            "status": str(script_run.get("status") or "running"),
            "message": "Runpod job is not terminal yet; reconciliation worker will retry.",
        }
    if normalized_kind == "entry":
        result = _finalize_remote_entry_script_run(db, script_run=script_run, remote_result=remote_result)
    elif normalized_kind == "kiosk":
        result = _finalize_remote_kiosk_script_run(db, script_run=script_run, remote_result=remote_result)
    elif normalized_kind == "grouping":
        result = _finalize_remote_grouping_script_run(db, script_run=script_run, remote_result=remote_result)
    else:
        raise ValueError("Unsupported Runpod webhook kind.")

    return {
        "ok": True,
        "job_id": job_id,
        "script_run_id": result.script_run_id,
        "runpod_status": runpod_status,
        "status": result.status,
    }


def _is_runpod_terminal_status(status: str) -> bool:
    normalized = str(status or "").strip().upper()
    return normalized in {"COMPLETED", "FAILED", "CANCELLED", "CANCELED", "TIMED_OUT", "ABORTED"}


def _fetch_runpod_status_with_retries(
    *,
    runner_job_id: str,
    script_name: str,
    attempts: int = 3,
    sleep_seconds: float = 2.0,
) -> dict[str, Any]:
    last_body: dict[str, Any] | None = None
    total_attempts = max(1, attempts)
    for attempt in range(1, total_attempts + 1):
        body = _runpod_request(
            method="GET",
            path=f"/status/{quote(runner_job_id)}",
            kind=script_name,
            timeout_seconds=settings.runpod_status_timeout_seconds,
        )
        last_body = body
        runpod_status = str(body.get("status") or "").strip().upper()
        if _is_runpod_terminal_status(runpod_status):
            if attempt > 1:
                logger.info(
                    "Runpod status reached terminal state on retry %s for job_id=%s script=%s status=%s",
                    attempt,
                    runner_job_id,
                    script_name,
                    runpod_status,
                )
            return body
        if attempt < total_attempts:
            logger.info(
                "Runpod status still pending for job_id=%s script=%s attempt=%s/%s status=%s; retrying in %.1fs",
                runner_job_id,
                script_name,
                attempt,
                total_attempts,
                runpod_status or "UNKNOWN",
                sleep_seconds,
            )
            time.sleep(max(0.0, sleep_seconds))
    assert last_body is not None
    return last_body


def _script_run_was_stale_timeout_forced(script_run: Mapping[str, Any]) -> bool:
    return str(script_run.get("stderr_log") or "").startswith(STALE_RUNNING_FORCE_FAIL_STDERR_PREFIX)


def reconcile_running_remote_analysis_script_runs(db: Session) -> list[dict[str, Any]]:
    reconciled: list[dict[str, Any]] = []
    for stale_run in repositories.list_stale_running_remote_analysis_script_runs(
        db, stale_seconds=settings.runpod_stale_running_script_run_seconds
    ):
        repositories.finish_script_run(
            db,
            int(stale_run["id"]),
            status="failed",
            stdout_log="",
            stderr_log=(
                f"{STALE_RUNNING_FORCE_FAIL_STDERR_PREFIX} for over "
                f"{settings.runpod_stale_running_script_run_seconds}s with no terminal status ever reported by "
                "RunPod for this job."
            ),
        )
        logger.warning(
            "Force-failed stale remote script_run_id=%s script=%s runner_job_id=%s (stuck 'running' too long)",
            stale_run.get("id"),
            stale_run.get("script_name"),
            stale_run.get("runner_job_id"),
        )
    for script_run in repositories.list_running_remote_analysis_script_runs(db):
        job_id = str(script_run.get("runner_job_id") or "").strip()
        script_name = str(script_run.get("script_name") or "").strip().lower()
        if not job_id or script_name not in {"entry", "kiosk", "grouping"}:
            continue
        try:
            body = _runpod_request(
                method="GET",
                path=f"/status/{quote(job_id)}",
                kind=script_name,
                timeout_seconds=settings.runpod_status_timeout_seconds,
            )
        except Exception:
            continue
        runpod_status = str(body.get("status") or "").strip().upper()
        if not _is_runpod_terminal_status(runpod_status):
            continue
        remote_status, remote_result = _remote_runner_result_from_runpod_body(body)
        if script_name == "entry":
            result = _finalize_remote_entry_script_run(db, script_run=script_run, remote_result=remote_result)
        elif script_name == "grouping":
            result = _finalize_remote_grouping_script_run(db, script_run=script_run, remote_result=remote_result)
        else:
            result = _finalize_remote_kiosk_script_run(db, script_run=script_run, remote_result=remote_result)
        reconciled.append(
            {
                "script_run_id": result.script_run_id,
                "runner_job_id": result.runner_job_id,
                "script_name": script_name,
                "runpod_status": remote_status,
                "status": result.status,
            }
        )
    return reconciled


def _post_remote_runner_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=settings.runner_timeout_seconds) as response:
            response_text = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Runner request failed with HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Runner request failed: {exc}") from exc

    try:
        return json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Runner returned invalid JSON: {response_text[:1000]}") from exc


def _download_remote_json(url: str) -> dict[str, Any]:
    request = Request(url, method="GET")
    with urlopen(request, timeout=settings.runner_timeout_seconds) as response:
        response_text = response.read().decode("utf-8", errors="replace")
    payload = json.loads(response_text)
    if not isinstance(payload, dict):
        raise RuntimeError("Remote JSON artifact did not contain an object.")
    return payload


def _resolve_grouping_summary_from_remote_result(
    remote_result: RemoteRunnerResult,
) -> tuple[dict[str, Any], str | None]:
    grouping_summary = dict(remote_result.grouping_summary or {})
    meta = dict(remote_result.meta or {})
    summary_url = str(meta.get("grouping_summary_url") or "").strip()
    summary_object_key = str(meta.get("grouping_summary_object_key") or "").strip()
    if not summary_url and summary_object_key:
        try:
            summary_url = generate_public_object_url(summary_object_key)
        except Exception:
            logger.exception("Could not build public grouping summary URL for %s", summary_object_key)
    if not summary_url:
        return grouping_summary, None
    try:
        full_summary = _download_remote_json(summary_url)
        full_summary.setdefault("artifact_url", summary_url)
        if summary_object_key:
            full_summary.setdefault("artifact_object_key", summary_object_key)
        return full_summary, None
    except Exception as exc:
        error = f"Could not load grouping summary artifact: {exc}"
        logger.exception("Could not load grouping summary artifact url=%s", summary_url)
        grouping_summary["artifact_url"] = summary_url
        if summary_object_key:
            grouping_summary["artifact_object_key"] = summary_object_key
        grouping_summary["artifact_fetch_error"] = error
        return grouping_summary, error


def _group_trigger_id_list(value: Any) -> list[int]:
    raw_values = value if isinstance(value, list) else ([] if value is None else [value])
    trigger_ids: list[int] = []
    for raw_value in raw_values:
        try:
            trigger_id = int(raw_value)
        except (TypeError, ValueError):
            continue
        if trigger_id not in trigger_ids:
            trigger_ids.append(trigger_id)
    return trigger_ids


def _person_frame_urls_by_trigger(db: Session, batch_id: int | None) -> dict[int, list[str]]:
    # This used to read grouping_summary["diagnostics"] expecting a list of
    # per-trigger {trigger_id, samples: [{person_count, image_url}]} entries
    # from an older person-detection pre-pass. The current gemini-direct
    # pipeline's diagnostics is a {"mode", "model", "chunks": [...]} dict
    # instead, so that lookup always returned nothing and this repair pass
    # silently never ran on any batch. Pull frame URLs from the grouping
    # items themselves instead - the same source _run_gemini_grouping_for_batch
    # uses - which works regardless of diagnostics shape.
    frames_by_trigger: dict[int, list[str]] = {}
    if batch_id is None:
        return frames_by_trigger
    for item in repositories.list_grouping_items(db, batch_id):
        trigger_id = item.get("trigger_id")
        if trigger_id is None:
            continue
        frame_payload = item.get("frame_payload") if isinstance(item.get("frame_payload"), Mapping) else {}
        frame_urls = [
            str(frame.get("image_url") or "").strip()
            for frame in (frame_payload.get("frames") or [])
            if isinstance(frame, Mapping) and str(frame.get("image_url") or "").strip()
        ]
        if frame_urls:
            frames_by_trigger[int(trigger_id)] = frame_urls[:6]
    return frames_by_trigger


_MAX_REPAIR_ATTEMPTS = 3


def _repair_grouping_with_gemini(
    db: Session,
    *,
    parent_script_run_id: int | None,
    batch_id: int | None = None,
    location_id: int | None = None,
    grouping_summary: dict[str, Any],
) -> dict[str, Any]:
    existing_repair = grouping_summary.get("gemini_repair")
    existing_repair_status = existing_repair.get("status") if isinstance(existing_repair, Mapping) else None
    existing_repair_attempt = int(existing_repair.get("attempt", 1)) if isinstance(existing_repair, Mapping) else 0
    # "skipped" (genuinely nothing to repair) and "success" are terminal - never
    # redone. "failed" (a real API/parse error, as opposed to a hang, which
    # never reaches this stored state at all - see the caller, which only
    # persists this dict after the whole function returns) is NOT terminal:
    # without this, one transient failure (rate limit, malformed response,
    # etc.) permanently disabled repair for that batch forever, since nothing
    # else ever retries it automatically. Retry it a bounded number of times
    # instead of leaving it stuck.
    if existing_repair_status in ("skipped", "success"):
        return grouping_summary
    if existing_repair_status == "failed" and existing_repair_attempt >= _MAX_REPAIR_ATTEMPTS:
        return grouping_summary
    groups = grouping_summary.get("groups") or grouping_summary.get("Groups") or []
    if not isinstance(groups, list):
        return grouping_summary
    unknown_trigger_ids = _group_trigger_id_list(grouping_summary.get("unknown"))
    completed_groups: list[dict[str, Any]] = []
    # This never actually matches anything in practice: the main grouping pass
    # never appends an entry-only object to "groups" (see normalized_groups in
    # _run_gemini_grouping_for_batch, which only appends once both entry and exit
    # are known). Real still-open entries live separately in the flat
    # grouping_summary["open_entries"] list below - kept here too only in case
    # some other producer (e.g. a self-grouping batch) ever does shape it this way.
    open_groups: list[dict[str, Any]] = []
    for index, group in enumerate(groups, start=1):
        if not isinstance(group, Mapping):
            continue
        normalized_group = dict(group)
        normalized_group.setdefault("group_id", index)
        entry_ids = _group_trigger_id_list(normalized_group.get("entry"))
        exit_ids = _group_trigger_id_list(normalized_group.get("exit"))
        if entry_ids and exit_ids:
            completed_groups.append(normalized_group)
        elif entry_ids:
            open_groups.append(normalized_group)

    open_entry_trigger_ids = _group_trigger_id_list(grouping_summary.get("open_entries"))
    for group in open_groups:
        for trigger_id in _group_trigger_id_list(group.get("entry")):
            if trigger_id not in open_entry_trigger_ids:
                open_entry_trigger_ids.append(trigger_id)

    if not open_entry_trigger_ids and not unknown_trigger_ids:
        return grouping_summary

    frames_by_trigger = _person_frame_urls_by_trigger(db, batch_id)
    candidate_trigger_ids: list[int] = []
    for trigger_id in open_entry_trigger_ids:
        if trigger_id not in candidate_trigger_ids:
            candidate_trigger_ids.append(trigger_id)
    for trigger_id in unknown_trigger_ids:
        if trigger_id not in candidate_trigger_ids:
            candidate_trigger_ids.append(trigger_id)

    # Descriptions grouping_direct (or an earlier repair pass, on any batch)
    # already wrote for these exact trigger ids - reused verbatim as a
    # matching aid instead of making repair re-derive everything from raw
    # pixels with no memory of what an earlier pass already concluded.
    known_appearances = repositories.get_trigger_appearances(db, candidate_trigger_ids)

    image_urls: list[str] = []
    image_notes: list[dict[str, Any]] = []
    for trigger_id in candidate_trigger_ids:
        for image_url in frames_by_trigger.get(trigger_id, [])[:4]:
            if image_url in image_urls:
                continue
            image_urls.append(image_url)
            image_notes.append(
                {
                    "image_number": len(image_urls),
                    "trigger_id": trigger_id,
                    "role_hint": "open_entry" if trigger_id in open_entry_trigger_ids else "unknown",
                }
            )

    # One entry per trigger, not per image - image_notes above already has
    # up to 4 rows per trigger, and repeating the same known_appearance
    # string on every one of them just bloats the prompt for no benefit.
    known_appearance_notes = [
        {
            "trigger_id": trigger_id,
            "known_appearance": known.get("appearance_description"),
            "known_direction": known.get("appearance_direction"),
        }
        for trigger_id in candidate_trigger_ids
        if (known := known_appearances.get(trigger_id))
    ]

    if len(candidate_trigger_ids) < 2 or not image_urls:
        grouping_summary["gemini_repair"] = {
            "status": "skipped",
            "reason": "not_enough_problematic_person_frames",
            "candidate_trigger_ids": candidate_trigger_ids,
        }
        return grouping_summary

    repair_script_run_id = _create_gemini_script_run(
        db,
        session_id=None,
        trigger_id=None,
        script_name="grouping",
        model_name=_grouping_stage_label(db, "repair"),
        runner_payload={
            "batch_id": batch_id,
            "location_id": location_id,
            "parent_script_run_id": parent_script_run_id,
            "candidate_trigger_ids": candidate_trigger_ids,
            "image_count": len(image_urls),
        },
    )
    prompt = (
        "You are repairing retail entrance/exit grouping. Each trigger is a door event. "
        "A group should identify the same person across triggers. A trigger must never be both entry and exit in the same group. "
        "Use the image-number mapping to compare people by clothing, body shape, bags, and direction. "
        "This camera has a fixed orientation: a customer facing right and walking to the right is an entry. A customer facing left and "
        "walking to the left is an exit. A customer entering also faces toward the camera (front of their body/face visible); a customer "
        "exiting has their back to the camera (only the back of their head and body visible). Use whichever of these two cues is clearer. "
        "Judge this from the sequence of frames for that trigger, not a single still frame. "
        "If clear walking direction conflicts with simple timestamp assumptions, prioritize the walking direction. "
        "Most visits are short - when checking whether an entry has an exit among these candidates, try the closest-in-time ones first rather than "
        "assuming the exit must be far away or that a nearby trigger belongs to someone else just because it is close in time. "
        "Check each trigger's whole image sequence, especially its last frame, not just one frame - if the person is gone by the last frame they went "
        "through the door either way. "
        "Each string in notes must be a single finished conclusion, not your reasoning process - no self-corrections, "
        "hedging, or thinking-out-loud phrases such as 'wait' or 'let me check'. Resolve uncertainty internally first, "
        "then write only the final answer. "
        "Carry observation rule: for every matched pair, describe what the customer visibly carries at entry and at exit. "
        "Count bags, plastic bags, woven/reusable bags, backpacks, boxes, cartons, bottles, and loose items only when visibly held, worn, or moving with the person. "
        "Record color, type, approximate size, count, and confidence. Use 0 count when the customer appears empty-handed. "
        "Also, for every trigger listed below (entries and unknown triggers both), count how many distinct, separate "
        "people appear together in that trigger's own images - usually 1, but count higher when a group of customers "
        "clearly entered or exited together in the same trigger. Give your confidence in that count. "
        "Also classify that trigger's customer_group_type as one of solo, couple, family, or friends, based on how "
        "many people appear together and visible cues like relative age and interaction - use solo for a single "
        "person. Also give age_brackets: one entry per distinct person you counted, each one of child, adult, or "
        "senior, based only on visible appearance. "
        "Known-appearance rule: the known appearances list below may give a known_appearance and known_direction for a trigger - a short description "
        "and direction an EARLIER pass already concluded for it. Treat these as a hint to help you compare triggers faster, never as a substitute for "
        "looking at the actual images - the earlier pass can be wrong, so confirm or override it based on what you actually see. "
        "Appearance field rule: for every trigger listed below, give a SHORT, reusable description of its primary actor's appearance - clothing top, "
        "clothing bottom, footwear, and any carried item, in one short phrase under 15 words, using only concrete, distinguishing visual details, never "
        "vague filler like 'a person'. Also state your best judgment of that trigger's own direction (entry, exit, or unclear) as a plain conclusion. "
        "Return strict JSON only with schema: "
        '{"groups":[{"entry":[integer],"exit":[integer],"confidence":number,"reason":string,'
        '"entry_carry":{"bag_count":integer,"item_count":integer,"items":[{"type":string,"color":string,"size":string,"count":integer,"confidence":number}],"summary":string},'
        '"exit_carry":{"bag_count":integer,"item_count":integer,"items":[{"type":string,"color":string,"size":string,"count":integer,"confidence":number}],"summary":string},'
        '"carry_change_summary":string}],'
        '"unknown":[integer],"notes":[string],'
        '"trigger_customer_counts":[{"trigger_id":integer,"unique_customer_count":integer,"confidence":number,'
        '"customer_group_type":"solo"|"couple"|"family"|"friends","age_brackets":[string]}],'
        '"trigger_appearances":[{"trigger_id":integer,"direction":"entry"|"exit"|"unclear","description":string}]}. '
        "Include one trigger_customer_counts entry AND one trigger_appearances entry per trigger listed below. "
        f"Entries still waiting for an exit match: {json.dumps(open_entry_trigger_ids)}. "
        "Every id in that list is a CONFIRMED entry, already established by an earlier pass - do not relabel, "
        "reinterpret, or move any of them; only use them as the entry side of a pairing, exactly as given. "
        f"Unknown triggers: {json.dumps(unknown_trigger_ids)}. "
        f"Known appearances from an earlier pass (one entry per trigger_id, may be wrong - confirm from images): "
        f"{json.dumps(known_appearance_notes)}. "
        f"Image mapping: {json.dumps(image_notes)}. "
        "Only create an exit match if the same person is clearly visible. If unsure, leave the trigger in unknown."
    )
    try:
        # Note: the gemini branch here has always fallen back to
        # settings.kiosk_gemini_model (via _call_kiosk_gemini_summary's own
        # default) rather than settings.grouping_gemini_model, unlike every
        # other grouping call site - preserved as-is via an explicit
        # gemini_model_name=None rather than silently "fixing" it here.
        repair_result, repair_meta = _call_grouping_vision(
            db,
            prompt=prompt,
            image_urls=image_urls,
            gemini_model_name=None,
            gemini_resize_scale=None,
            script_run_id=repair_script_run_id,
        )
        repair_cost = _record_grouping_cost(db, repair_script_run_id, repair_meta)
        _persist_trigger_unique_customer_counts(db, repair_result, source="repair")
        _persist_trigger_appearances(db, repair_result, source="repair")
    except Exception as exc:
        repositories.finish_script_run(
            db,
            repair_script_run_id,
            status="failed",
            # Merges into the "calls" already incrementally persisted by
            # _call_vision_with_retry, instead of replacing them.
            stdout_log=repositories.merge_script_run_stdout_fields(
                db,
                repair_script_run_id,
                {
                    "candidate_trigger_ids": candidate_trigger_ids,
                    "image_count": len(image_urls),
                    "image_mapping": image_notes,
                },
            ),
            stderr_log=str(exc),
        )
        grouping_summary["gemini_repair"] = {
            "status": "failed",
            "attempt": existing_repair_attempt + 1,
            "script_run_id": repair_script_run_id,
            "error": str(exc),
            "candidate_trigger_ids": candidate_trigger_ids,
            "image_urls": image_urls,
        }
        logger.exception("Gemini grouping repair failed")
        return grouping_summary

    repaired_groups: list[dict[str, Any]] = []
    consumed_trigger_ids: set[int] = set()
    repair_verification_notes: list[str] = []
    repair_verification_metas: list[dict[str, Any]] = []
    next_group_id = len(completed_groups) + 1
    # grouping_adjacent's clearest-1-2-frame pick, persisted to the DB (see
    # repositories.set_trigger_best_verification_frames) since repair runs as
    # its own separate process/pass with no access to adjacent's in-memory
    # results. A trigger with no entry here either never went through
    # adjacent, or has no curated pick yet - falls back to frames_by_trigger's
    # full list in that case.
    try:
        best_verification_frame_urls_by_trigger = repositories.list_best_verification_frame_urls_by_trigger(
            db, candidate_trigger_ids
        )
    except Exception:
        logger.exception("Could not load best-verification-frame selections for repair batch_id=%s", batch_id)
        best_verification_frame_urls_by_trigger = {}
    for repaired in repair_result.get("groups") or []:
        if not isinstance(repaired, Mapping):
            continue
        entry_ids = _group_trigger_id_list(repaired.get("entry"))
        exit_ids = _group_trigger_id_list(repaired.get("exit"))
        if not entry_ids:
            continue
        entry_ids = entry_ids[:1]
        entry_trigger_id = entry_ids[0]
        # trigger_id is assigned in the same chronological order as trigger_time, so a
        # real exit can never have a smaller id than its own entry - the same free,
        # no-cost check grouping_direct's chunk scan already applies (see
        # _run_gemini_grouping_for_batch), which repair was missing entirely, letting
        # structurally-impossible pairs consume a paid verification call for nothing.
        exit_ids = [
            trigger_id for trigger_id in exit_ids if trigger_id not in entry_ids and trigger_id > entry_trigger_id
        ]
        if not exit_ids:
            continue
        confidence = _coerce_number(repaired.get("confidence"), 0.0)
        if confidence < 0.75:
            continue
        # Repair pairings never went through the same independent double-check the
        # main grouping pass gets, which was letting bad repair pairs (e.g. a
        # different person matched only on generic clothing similarity) through
        # unverified. Run the same focused re-check here before accepting one.
        entry_verification_urls = (
            best_verification_frame_urls_by_trigger.get(entry_ids[0]) or frames_by_trigger.get(entry_ids[0], [])
        )
        exit_verification_urls = (
            best_verification_frame_urls_by_trigger.get(exit_ids[0]) or frames_by_trigger.get(exit_ids[0], [])
        )
        entry_trigger_input = {"frames": [{"image_url": url} for url in entry_verification_urls]}
        exit_trigger_input = {"frames": [{"image_url": url} for url in exit_verification_urls]}
        verification, verification_meta = _verify_gemini_grouping_match(
            db,
            repair_script_run_id,
            entry_trigger=entry_trigger_input,
            exit_triggers=[exit_trigger_input],
            model_name=settings.grouping_gemini_model,
            resize_scale=_grouping_gemini_resize_scale(),
        )
        if verification_meta is not None:
            repair_verification_metas.append(verification_meta)
        verification_confidence = verification["confidence"]
        # A missing/failed verification call (confidence is None) fails open -
        # that's a tooling problem, not evidence the match is wrong. A real
        # score below the threshold is rejected outright.
        if verification_confidence is not None and verification_confidence < _VERIFICATION_MATCH_CONFIDENCE_THRESHOLD:
            repair_verification_notes.append(
                f"Verification rejected repaired match between entry {entry_ids[0]} and exit {exit_ids[0]}: "
                f"confidence-of-a-match was only {verification_confidence:.2f}, below the "
                f"{_VERIFICATION_MATCH_CONFIDENCE_THRESHOLD:.2f} bar."
            )
            continue
        group_payload = {
            "group_id": next_group_id,
            "entry": entry_ids,
            "exit": exit_ids[:1],
            "score": confidence,
            "source": _grouping_stage_label(db, "repair"),
            "reason": str(repaired.get("reason") or "gemini_grouping_repair"),
            "verified": verification_confidence is not None and verification_confidence >= _VERIFICATION_MATCH_CONFIDENCE_THRESHOLD,
            "verification": verification,
            "entry_carry": repaired.get("entry_carry") if isinstance(repaired.get("entry_carry"), Mapping) else None,
            "exit_carry": repaired.get("exit_carry") if isinstance(repaired.get("exit_carry"), Mapping) else None,
            "carry_change_summary": str(repaired.get("carry_change_summary") or ""),
        }
        next_group_id += 1
        repaired_groups.append(group_payload)
        consumed_trigger_ids.update(entry_ids)
        consumed_trigger_ids.update(exit_ids[:1])

    repositories.finish_script_run(
        db,
        repair_script_run_id,
        status="success",
        # Merges into the "calls" already incrementally persisted by
        # _call_vision_with_retry, instead of replacing them.
        stdout_log=repositories.merge_script_run_stdout_fields(
            db,
            repair_script_run_id,
            {
                "candidate_trigger_ids": candidate_trigger_ids,
                "image_mapping": image_notes,
                "result": repair_result,
                "applied_groups": repaired_groups,
                "remaining_unknown": sorted(
                    {
                        trigger_id
                        for trigger_id in candidate_trigger_ids + unknown_trigger_ids
                        if trigger_id not in consumed_trigger_ids
                    }
                ),
                "verification_cost_details": [
                    _usage_cost_for_call_meta(meta)[1] for meta in repair_verification_metas
                ],
                "main_call": _compact_gemini_meta_for_log(repair_meta),
                "verification_calls": [_compact_gemini_meta_for_log(meta) for meta in repair_verification_metas],
            },
        ),
        stderr_log="",
    )
    repaired_unknown = set(_group_trigger_id_list(repair_result.get("unknown")))
    # A confirmed open entry can only leave "open" status by actually being
    # consumed into an accepted group here - never just because the model's own
    # free-text "unknown" list mentions it (seen in production: repair narrated
    # trigger 822 as "an exit" despite it being a locked, pre-confirmed entry,
    # while its structured groups output never actually used it as one).
    remaining_open_entries = sorted(
        {trigger_id for trigger_id in open_entry_trigger_ids if trigger_id not in consumed_trigger_ids}
    )
    remaining_unknown = sorted(
        {
            trigger_id
            for trigger_id in candidate_trigger_ids + unknown_trigger_ids
            if trigger_id not in consumed_trigger_ids and trigger_id not in open_entry_trigger_ids
        }
        | {
            trigger_id
            for trigger_id in repaired_unknown
            if trigger_id not in consumed_trigger_ids and trigger_id not in open_entry_trigger_ids
        }
    )
    grouping_summary["groups"] = completed_groups + repaired_groups
    grouping_summary["open_entries"] = remaining_open_entries
    grouping_summary["unknown"] = remaining_unknown
    if repair_verification_notes:
        existing_notes = grouping_summary.get("notes")
        prior_notes = [str(note) for note in existing_notes if note] if isinstance(existing_notes, list) else []
        grouping_summary["notes"] = prior_notes + repair_verification_notes
    grouping_summary["gemini_repair"] = {
        "status": "success",
        "script_run_id": repair_script_run_id,
        "input": {
            "open_entry_trigger_ids": open_entry_trigger_ids,
            "unknown": unknown_trigger_ids,
            "image_mapping": image_notes,
        },
        "result": repair_result,
        "cost": repair_cost,
        "applied_group_count": len(repaired_groups),
    }
    return grouping_summary


def _persist_grouping_items_from_summary(
    db: Session,
    *,
    batch_id: int,
    grouping_summary: Mapping[str, Any],
) -> None:
    # A trigger can be shared by multiple groups. Rebuild the memberships from
    # the authoritative summary, retaining each trigger's retrieved frame data.
    frame_payloads = {int(item["trigger_id"]): item.get("frame_payload")
                      for item in repositories.list_grouping_items(db, batch_id) if item.get("frame_payload")}
    db.execute(text(f"delete from {repositories._table('filter_grouping_item')} where batch_id=:batch_id"), {"batch_id": batch_id})
    groups = grouping_summary.get("groups") or grouping_summary.get("Groups") or []
    grouped_trigger_ids: set[int] = set()
    if isinstance(groups, list):
        for group_index, group in enumerate(groups, start=1):
            if not isinstance(group, Mapping):
                continue
            group_key = str(group.get("group_id") or group.get("id") or group_index)
            for role in ("entry", "exit"):
                trigger_ids = group.get(role) or []
                if not isinstance(trigger_ids, list):
                    continue
                for trigger_id in trigger_ids:
                    try:
                        normalized_trigger_id = int(trigger_id)
                        grouped_trigger_ids.add(normalized_trigger_id)
                        repositories.upsert_grouping_item(
                            db,
                            batch_id=batch_id,
                            trigger_id=normalized_trigger_id,
                            video_asset_id=None,
                            group_key=group_key,
                            role=role,
                            status="grouped",
                            frame_payload=frame_payloads.get(normalized_trigger_id),
                            score=float(group.get("score")) if group.get("score") is not None else None,
                            result_payload=dict(group),
                            commit=False,
                        )
                    except Exception:
                        logger.exception("Could not persist grouping item batch_id=%s trigger_id=%s", batch_id, trigger_id)
                        db.rollback()
                        raise
    open_entries = grouping_summary.get("open_entries") or []
    if isinstance(open_entries, list):
        for trigger_id in open_entries:
            try:
                normalized_trigger_id = int(trigger_id)
                if normalized_trigger_id in grouped_trigger_ids:
                    continue
                repositories.upsert_grouping_item(
                    db,
                    batch_id=batch_id,
                    trigger_id=normalized_trigger_id,
                    video_asset_id=None,
                    group_key=None,
                    role="unknown",
                    status="unknown",
                    frame_payload=frame_payloads.get(normalized_trigger_id),
                    result_payload={"reason": "open_entry_waiting_for_exit"},
                    commit=False,
                )
            except Exception:
                logger.exception("Could not persist open grouping item batch_id=%s trigger_id=%s", batch_id, trigger_id)
                db.rollback()
                raise
    unknown = grouping_summary.get("unknown") or []
    if isinstance(unknown, list):
        for trigger_id in unknown:
            try:
                normalized_trigger_id = int(trigger_id)
                if normalized_trigger_id in grouped_trigger_ids:
                    continue
                repositories.upsert_grouping_item(
                    db,
                    batch_id=batch_id,
                    trigger_id=normalized_trigger_id,
                    video_asset_id=None,
                    group_key=None,
                    role="unknown",
                    status="unknown",
                    frame_payload=frame_payloads.get(normalized_trigger_id),
                    result_payload={"reason": "runner_or_repair_returned_unknown"},
                    commit=False,
                )
            except Exception:
                logger.exception("Could not persist unknown grouping item batch_id=%s trigger_id=%s", batch_id, trigger_id)
                db.rollback()
                raise
    issues = grouping_summary.get("issues") or []
    frame_retrieval_issue_trigger_ids = {
        int(trigger_id) for trigger_id in (grouping_summary.get("frame_retrieval_issue_trigger_ids") or [])
    }
    if isinstance(issues, list):
        for trigger_id in issues:
            try:
                normalized_trigger_id = int(trigger_id)
                if normalized_trigger_id in grouped_trigger_ids:
                    continue
                reason = (
                    "no_frames_retrieved"
                    if normalized_trigger_id in frame_retrieval_issue_trigger_ids
                    else "no_visible_person_in_any_frame"
                )
                repositories.upsert_grouping_item(
                    db,
                    batch_id=batch_id,
                    trigger_id=normalized_trigger_id,
                    video_asset_id=None,
                    group_key=None,
                    role="unknown",
                    status="issue",
                    frame_payload=frame_payloads.get(normalized_trigger_id),
                    result_payload={"reason": reason},
                    commit=False,
                )
            except Exception:
                logger.exception("Could not persist issue grouping item batch_id=%s trigger_id=%s", batch_id, trigger_id)
                db.rollback()
                raise
    db.commit()


def _invoke_remote_runner(
    *,
    endpoint: str,
    payload: dict[str, Any],
) -> RemoteRunnerResult:
    base_url = str(settings.runner_base_url or "").strip().rstrip("/")
    if not base_url:
        raise RuntimeError("Remote runner base URL is not configured.")
    body = _post_remote_runner_json(f"{base_url}{endpoint}", payload)
    return RemoteRunnerResult(
        status=str(body.get("status") or "failed"),
        stdout=str(body.get("stdout") or ""),
        stderr=str(body.get("stderr") or ""),
        processed_video_object_key=body.get("processed_video_object_key"),
        processed_video_url=body.get("processed_video_url"),
        tracking_summary=body.get("tracking_summary"),
        reid_views_summary=body.get("reid_views_summary"),
        kiosk_summary=body.get("kiosk_summary"),
        transaction_match_summary=body.get("transaction_match_summary"),
        grouping_summary=body.get("grouping_summary"),
        meta=body.get("meta") if isinstance(body.get("meta"), dict) else None,
    )


def _runpod_endpoint_id(kind: str | None = None) -> str:
    normalized_kind = str(kind or "").strip().lower()
    endpoint_id = ""
    if normalized_kind == "entry":
        endpoint_id = str(settings.runpod_entry_endpoint_id or "").strip()
    elif normalized_kind == "kiosk":
        endpoint_id = str(settings.runpod_kiosk_endpoint_id or "").strip()
    elif normalized_kind == "grouping":
        endpoint_id = str(settings.runpod_grouping_endpoint_id or "").strip()
    if not endpoint_id:
        endpoint_id = str(settings.runpod_endpoint_id or "").strip()
    if not endpoint_id:
        raise RuntimeError("Runpod endpoint id is not configured.")
    return endpoint_id


def _runpod_endpoint_url(path: str, *, kind: str | None = None) -> str:
    endpoint_id = _runpod_endpoint_id(kind)
    normalized_path = path if path.startswith("/") else f"/{path}"
    return f"https://api.runpod.ai/v2/{quote(endpoint_id)}{normalized_path}"


def _runpod_request(
    *,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    kind: str | None = None,
    timeout_seconds: int | float | None = None,
) -> dict[str, Any]:
    api_key = str(settings.runpod_api_key or "").strip()
    if not api_key:
        raise RuntimeError("Runpod API key is not configured.")
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        _runpod_endpoint_url(path, kind=kind),
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method=method,
    )
    request_timeout = float(
        timeout_seconds
        if timeout_seconds is not None
        else settings.runner_timeout_seconds
    )
    try:
        with urlopen(request, timeout=request_timeout) as response:
            response_text = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Runpod request failed with HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Runpod request failed: {exc}") from exc
    try:
        return json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Runpod returned invalid JSON: {response_text[:1000]}") from exc


def _build_runpod_webhook_url(kind: str) -> str:
    base_url = str(settings.runpod_webhook_base_url or "").strip().rstrip("/")
    if not base_url:
        raise RuntimeError("Runpod webhook base URL is not configured.")
    webhook_url = f"{base_url}/api/v1/runpod/webhooks/{quote(kind)}"
    secret = str(settings.runpod_webhook_secret or "").strip()
    if secret:
        webhook_url = f"{webhook_url}?token={quote(secret, safe='')}"
    return webhook_url


def _enqueue_runpod_runner(
    *,
    kind: str,
    payload: dict[str, Any],
) -> RunpodEnqueueResult:
    enqueue_body = _runpod_request(
        method="POST",
        path="/run",
        payload={
            "input": payload,
            "webhook": _build_runpod_webhook_url(kind),
        },
        kind=kind,
        timeout_seconds=settings.runpod_enqueue_timeout_seconds,
    )
    job_id = str(enqueue_body.get("id") or "").strip()
    if not job_id:
        raise RuntimeError(f"Runpod did not return a job id: {enqueue_body}")
    return RunpodEnqueueResult(job_id=job_id)


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return


def _is_under_tmp_media_root(path: Path) -> bool:
    try:
        resolved = path.resolve()
        root = tmp_media_root().resolve()
    except OSError:
        return False
    return resolved == root or root in resolved.parents


def _expected_processed_video_path(video_path: str, output_dir: Path) -> Path:
    stem = Path(video_path).stem
    if stem.endswith("_output"):
        return output_dir / f"{stem}.mp4"
    return output_dir / f"{stem}_output.mp4"


def _resolve_processed_video_path(video_path: str, output_dir: Path) -> Path | None:
    expected_path = _expected_processed_video_path(video_path, output_dir)
    if expected_path.exists():
        return expected_path

    stem = Path(video_path).stem
    candidate_names = [
        f"{stem}_output.mp4",
        f"{stem}.mp4",
    ]
    for candidate_name in candidate_names:
        candidate_path = output_dir / candidate_name
        if candidate_path.exists():
            return candidate_path

    candidates = sorted(
        path
        for path in output_dir.glob(f"{stem}*.mp4")
        if path.is_file()
    )
    if candidates:
        return candidates[0]

    return None


def _tracking_summary_path(video_path: str, output_dir: Path) -> Path:
    return output_dir / f"{Path(video_path).stem}_tracking_summary.json"


def _reid_views_summary_path(video_path: str, output_dir: Path) -> Path:
    return output_dir / f"{Path(video_path).stem}_reid_views_summary.json"


def _load_tracking_summary(video_path: str, output_dir: Path) -> dict[str, Any]:
    summary_path = _tracking_summary_path(video_path, output_dir)
    if not summary_path.exists():
        raise FileNotFoundError(f"Tracking summary not found at {summary_path}")
    return json.loads(summary_path.read_text())


def _load_reid_views_summary(video_path: str, output_dir: Path) -> dict[str, Any]:
    summary_path = _reid_views_summary_path(video_path, output_dir)
    if not summary_path.exists():
        return {"customers": []}
    return json.loads(summary_path.read_text())


def _customer_event_time(
    *,
    customer: dict[str, Any],
    tracking_summary: dict[str, Any],
    captured_start_time: datetime | None,
    fallback_time: datetime | None,
    event_key: str,
) -> datetime | None:
    if captured_start_time is None:
        return fallback_time

    offset_value = customer.get(f"{event_key}_time_offset_seconds")
    if offset_value is None:
        frame_value = customer.get(f"{event_key}_frame")
        fps_value = tracking_summary.get("fps")
        try:
            if frame_value is not None and fps_value is not None and float(fps_value) > 0:
                offset_value = float(frame_value) / float(fps_value)
        except (TypeError, ValueError, ZeroDivisionError):
            offset_value = None

    try:
        if offset_value is not None:
            return captured_start_time + timedelta(seconds=max(0.0, float(offset_value)))
    except (TypeError, ValueError):
        pass
    return fallback_time


def _load_cross_state_pickle(gallery_state_path: Path) -> dict[str, Any]:
    import pickle

    if not gallery_state_path.exists():
        return {"next_gid": 1, "persistent_gallery": {}, "persistent_gallery_view_paths": {}}
    with gallery_state_path.open("rb") as handle:
        data = pickle.load(handle)
    if not isinstance(data, dict):
        return {"next_gid": 1, "persistent_gallery": {}, "persistent_gallery_view_paths": {}}
    data.setdefault("persistent_gallery", {})
    data.setdefault("persistent_gallery_view_paths", {})
    return data


def _write_cross_state_pickle(gallery_state_path: Path, cross_state: dict[str, Any]) -> None:
    import pickle

    gallery_state_path.parent.mkdir(parents=True, exist_ok=True)
    with gallery_state_path.open("wb") as handle:
        pickle.dump(cross_state, handle)


def _tensor_like_to_float_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [float(item) for item in value]
    return None


def _float_list_to_tensor(value: Any):
    import torch

    floats = _tensor_like_to_float_list(value)
    if not floats:
        return None
    return torch.tensor(floats, dtype=torch.float32)


def _combine_fashion_embedding(upper: Any, lower: Any) -> list[float] | None:
    upper_list = _tensor_like_to_float_list(upper)
    lower_list = _tensor_like_to_float_list(lower)
    if upper_list and lower_list:
        return upper_list + lower_list
    return upper_list or lower_list


def _split_fashion_embedding(value: Any) -> tuple[list[float] | None, list[float] | None]:
    combined = _tensor_like_to_float_list(value)
    if not combined:
        return None, None
    if len(combined) < 2 or len(combined) % 2 != 0:
        return combined, None
    midpoint = len(combined) // 2
    return combined[:midpoint], combined[midpoint:]


def _merge_metadata(base: Any, extra: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(base) if isinstance(base, Mapping) else {}
    payload.update(extra)
    return payload


def _resolve_session_effective_end_time(db: Session, session_id: int) -> datetime | None:
    session = repositories.get_session(db, session_id)
    end_time = _coerce_datetime_value(session.get("end_time"))
    if end_time is not None:
        return end_time
    session_customers = repositories.list_session_customers(db, session_id)
    leave_times = [
        _coerce_datetime_value(row.get("leave_time"))
        for row in session_customers
        if row.get("leave_time") is not None
    ]
    leave_times = [value for value in leave_times if value is not None]
    if leave_times:
        return max(leave_times)
    return _coerce_datetime_value(session.get("start_time"))


def _time_window_overlap_seconds(
    first_start: datetime | None,
    first_end: datetime | None,
    second_start: datetime | None,
    second_end: datetime | None,
) -> float:
    if first_start is None or first_end is None or second_start is None or second_end is None:
        return 0.0
    overlap_start = max(first_start, second_start)
    overlap_end = min(first_end, second_end)
    return max(0.0, (overlap_end - overlap_start).total_seconds())


def _seconds_to_nearest_transaction(db: Session, session_id: int, anchor_time: datetime) -> float:
    transaction_rows = repositories.list_session_transactions(db, session_id)
    transaction_times = [
        _coerce_datetime_value(row.get("transaction_time"))
        for row in transaction_rows
        if row.get("transaction_time") is not None
    ]
    transaction_times = [value for value in transaction_times if value is not None]
    if not transaction_times:
        return float("inf")
    return min(abs((value - anchor_time).total_seconds()) for value in transaction_times)


_RETRIEVAL_FFMPEG_LOCK_NAME = retrieval_lease.LOCK_NAME


class RetrievalSlotBusy(RuntimeError):
    """No NVR work started; the claimed job should return to the queue."""


def _retrieval_ffmpeg_lock_owner(db: Session) -> int | None:
    row = db.execute(text("select is_used_lock(:lock_name) as owner_connection_id"),
                     {"lock_name": _RETRIEVAL_FFMPEG_LOCK_NAME}).mappings().first()
    if row is None:
        raise RuntimeError("MySQL did not return the shared NVR/FFmpeg lock state.")
    owner = (row or {}).get("owner_connection_id")
    return int(owner) if owner is not None else None


def _acquire_retrieval_ffmpeg_lock(*, wait_seconds: int) -> retrieval_lease.RetrievalLease | None:
    return retrieval_lease.acquire(wait_seconds=wait_seconds,
                                   max_hold_seconds=max(60, settings.retrieval_stale_seconds))


def _release_retrieval_ffmpeg_lock(conn: Connection | retrieval_lease.RetrievalLease) -> None:
    if isinstance(conn, retrieval_lease.RetrievalLease):
        conn.close()
        return
    try:
        conn.execute(text("select release_lock(:lock_name)"), {"lock_name": _RETRIEVAL_FFMPEG_LOCK_NAME})
    except BaseException:
        # Never return a connection with an unreleased named lock to the pool.
        conn.invalidate()
        raise
    finally:
        conn.close()


def _capture_snapshot_frame(
    *,
    location_id: int,
    session_id: int,
    section: str,
    recorder_channel: str,
    start_time: datetime,
    delayed_seconds: int,
    snapshot_path: Path,
) -> dict[str, Any]:
    session_db = TransactionalSessionLocal()
    try:
        location = repositories.get_location_endpoint(session_db, location_id)
    finally:
        session_db.close()
    adjusted_start = start_time - timedelta(seconds=delayed_seconds)
    adjusted_end = adjusted_start + timedelta(seconds=2)
    rtsp_url = _build_dahua_rtsp_playback_url(
        host=str(location.get("dahua_host") or "").strip(),
        username=str(location.get("dahua_username") or "").strip(),
        password=decrypt_secret(str(location.get("dahua_password_encrypted") or "").strip()),
        rtsp_port=int(location.get("rtsp_port") or settings.dahua_rtsp_port),
        channel=recorder_channel,
        start_time=adjusted_start,
        end_time=adjusted_end,
    )
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        settings.ffmpeg_bin,
        "-y",
        "-rtsp_transport",
        "tcp",
        "-threads",
        str(max(1, int(settings.dahua_ffmpeg_threads))),
        "-i",
        rtsp_url,
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(snapshot_path),
    ]
    lock_conn = _acquire_retrieval_ffmpeg_lock(wait_seconds=settings.retrieval_ffmpeg_lock_wait_seconds)
    if lock_conn is None:
        return {
            "status": "failed",
            "stderr": (
                f"Could not get exclusive ffmpeg/NVR access within "
                f"{settings.retrieval_ffmpeg_lock_wait_seconds}s (retrieval worker busy)."
            ),
        }
    try:
        completed = retrieval_lease.run_capture(
            command,
            capture_output=True,
            text=True,
            timeout=settings.dahua_snapshot_timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        # No timeout here used to mean a hung RTSP connection (camera briefly
        # unreachable, network blip) blocked forever with nothing to stop it -
        # confirmed live: this froze an entire theft-confidence batch's
        # subprocess for 900s until the worker's own stale-process safety net
        # had to force-kill it, leaving every other group in that batch
        # unscored. Treated as a normal failed capture (same shape as a
        # nonzero ffmpeg exit) so one bad frame grab degrades gracefully
        # instead of hanging the whole worker.
        return {
            "status": "failed",
            "stderr": f"ffmpeg snapshot capture timed out after {settings.dahua_snapshot_timeout_seconds}s",
        }
    finally:
        _release_retrieval_ffmpeg_lock(lock_conn)
    return {
        "status": "ok" if completed.returncode == 0 and snapshot_path.exists() else "failed",
        "stderr": str(completed.stderr or "").strip()[-1000:],
    }


_KIOSK_TRANSACTION_MATCH_MIN_CONFIDENCE = 0.6

# Frame offsets (seconds relative to paymentAttemptAt) used to probe each
# candidate transaction's own moment at the kiosk, before committing to a full
# video retrieval for it - cheap enough (a handful of single-frame ffmpeg
# grabs) to run for every candidate, paid or not.
_KIOSK_TRANSACTION_PROBE_FRAME_OFFSETS_SECONDS: tuple[float, ...] = (-4, -3, -2, -1, 0, 1)

# A transaction GROUP (see _group_transactions_by_machine_and_initiated_at)
# doesn't have one single instant to probe the way a single transaction row
# does - its window can span from when the customer started scanning to
# whenever payment last resolved (or, for a group that never got a payment
# response, the session's own exit trigger). 10 evenly-spaced stills across
# that whole span gives the model a real look at the customer's presence
# there instead of gambling on one narrow instant that might land on an
# empty kiosk if the anchor is even slightly off.
_KIOSK_TRANSACTION_GROUP_PROBE_FRAME_COUNT = 10

_KIOSK_TRANSACTION_MATCH_INSTRUCTIONS = (
    "You are verifying which kiosk self-checkout transaction(s) belong to a specific confirmed store customer, "
    "using still images only (not video). Images 1 to {reference_count} show that confirmed customer, captured "
    "at store entry and exit - this is the specific customer you must check for. "
    "Below are one or more transaction candidates. Each candidate lists its own receipt number, which physical "
    "kiosk machine it was made on, its status (paid, pending, or failed), and its own numbered range of kiosk "
    "camera stills captured within a few seconds of that transaction's payment attempt. Each of those stills has "
    "two boxes drawn on it marking the two physical kiosk machines in the camera's view, labeled RIGHT and LEFT "
    "- these labels match the candidate's stated kiosk machine below (e.g. a machine name containing 'Right' "
    "corresponds to the box labeled RIGHT), not necessarily the literal left/right side of the image. For EACH "
    "candidate, decide whether the confirmed customer from the reference images is the same physical person "
    "shown standing at that candidate's own labeled box - compare clothing, build, and hair, and use which "
    "labeled box they are standing at as a supporting clue when it helps tell candidates apart. More than one "
    "candidate can belong to the same customer (e.g. they paid at the kiosk twice), so judge every candidate "
    "independently rather than assuming only one can match. Return strict JSON only with schema: "
    '{{"candidates":[{{"candidate_index":integer,"belongs_to_customer":true|false,"confidence":number,'
    '"reasoning":string}}]}}. Include exactly one entry per candidate listed below, using its candidate_index.'
)

_KIOSK_TRANSACTION_GROUP_MATCH_INSTRUCTIONS = (
    "You are verifying which kiosk self-checkout attempt(s) belong to a specific confirmed store customer, "
    "using still images only (not video). Images 1 to {reference_count} show that confirmed customer, captured "
    "at store entry and exit - this is the specific customer you must check for. "
    "Below are one or more candidate checkout attempts. Each candidate can involve multiple transaction rows "
    "(e.g. a failed payment attempt followed by a retried pending or paid one) - all rows in one candidate are "
    "the SAME physical checkout attempt, not separate people. Each candidate lists which physical kiosk machine "
    "it was made on, its transaction row(s) with their own statuses, and its own numbered range of kiosk camera "
    "stills, evenly spaced across the whole time this checkout attempt could have been in progress (from when "
    "the customer started scanning to whenever payment last resolved, or to when this session's customer left "
    "if payment never resolved). Each of those stills has two boxes drawn on it marking the two physical kiosk "
    "machines in the camera's view, labeled RIGHT and LEFT - these labels match the candidate's stated kiosk "
    "machine below (e.g. a machine name containing 'Right' corresponds to the box labeled RIGHT), not "
    "necessarily the literal left/right side of the image. For EACH candidate, decide whether the confirmed "
    "customer from the reference images is the same physical person shown standing at that candidate's own "
    "labeled box across its stills - compare clothing, build, and hair, and use which labeled box they are "
    "standing at as a supporting clue when it helps tell candidates apart. More than one candidate can belong "
    "to the same customer (e.g. they paid at the kiosk twice), so judge every candidate independently rather "
    "than assuming only one can match. Return strict JSON only with schema: "
    '{{"candidates":[{{"candidate_index":integer,"belongs_to_customer":true|false,"confidence":number,'
    '"reasoning":string}}]}}. Include exactly one entry per candidate listed below, using its candidate_index.'
)


def _kiosk_machine_side_label(machine_name: str) -> str | None:
    normalized = machine_name.strip().lower()
    if "right" in normalized:
        return "RIGHT"
    if "left" in normalized:
        return "LEFT"
    return None


def _kiosk_transaction_machine_name(transaction: Mapping[str, Any]) -> str | None:
    raw_payload = transaction.get("raw_payload")
    raw_payload = raw_payload if isinstance(raw_payload, Mapping) else {}
    machine_name = (
        raw_payload.get("machineName") or raw_payload.get("machine_name") or raw_payload.get("machinename")
    )
    return str(machine_name).strip() or None if machine_name else None


def _transaction_group_key(row: Mapping[str, Any]) -> tuple[str | None, datetime | None]:
    return (_kiosk_transaction_machine_name(row), _coerce_datetime_value(row.get("initiated_at")))


def _group_transactions_by_machine_and_initiated_at(
    rows: list[Mapping[str, Any]],
) -> list[tuple[tuple[Any, Any], list[Mapping[str, Any]]]]:
    """Groups candidate transactions into distinct checkout attempts. The POS
    writes a new row per PAYMENT ATTEMPT, not per customer visit - a failed
    attempt followed by a retried pending or eventually-paid one share the
    same kiosk machine and the same initiated_at (when the customer started
    scanning, set once per visit, before any payment attempt). Confirmed
    live on session 445: a 'failed' and a 'pending' row shared machineName
    and initiated_at exactly - they were the same checkout, not two
    candidates to disambiguate between.

    A row missing either field can't be safely grouped with anything else,
    so it gets its own singleton group keyed by its own receipt/transaction
    id rather than silently colliding with other ungroupable rows under the
    same (None, None) key.
    """
    groups: dict[Any, list[Mapping[str, Any]]] = {}
    order: list[Any] = []
    for row in rows:
        machine_name, initiated_at = _transaction_group_key(row)
        if machine_name is None or initiated_at is None:
            key: Any = ("_unidentified", str(row.get("receipt_number") or row.get("transaction_id") or id(row)))
        else:
            key = (machine_name, initiated_at)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(row)
    return [(key, groups[key]) for key in order]


def _build_kiosk_transaction_candidate_block(
    *,
    candidate_index: int,
    transaction: Mapping[str, Any],
    image_count: int,
    image_offset: int,
) -> str:
    range_start = image_offset + 1
    range_end = image_offset + image_count
    machine_name = _kiosk_transaction_machine_name(transaction) or "unknown machine"
    side_label = _kiosk_machine_side_label(machine_name)
    machine_line = (
        f"Kiosk machine used: {machine_name} (matches the box labeled {side_label} in this candidate's stills)"
        if side_label
        else f"Kiosk machine used: {machine_name} (side unknown - rely on appearance matching only)"
    )
    receipt_number = transaction.get("receipt_number") or transaction.get("transaction_id") or "unknown"
    status = transaction.get("status") or "unknown"
    transaction_time = transaction.get("transaction_time")
    return (
        f"=== Candidate {candidate_index} (use images {range_start} to {range_end} ONLY for this candidate) ===\n"
        f"Receipt number: {receipt_number}\n"
        f"{machine_line}\n"
        f"Transaction status: {status}\n"
        f"Transaction time: {transaction_time}\n"
        "These stills were captured from the kiosk camera roughly 4 seconds before to 1 second after this "
        "transaction's payment attempt.\n"
    )


def _build_kiosk_transaction_group_candidate_block(
    *,
    candidate_index: int,
    machine_name: str | None,
    rows: list[Mapping[str, Any]],
    anchor_start: datetime,
    anchor_end: datetime,
    image_count: int,
    image_offset: int,
) -> str:
    range_start = image_offset + 1
    range_end = image_offset + image_count
    display_machine_name = machine_name or "unknown machine"
    side_label = _kiosk_machine_side_label(display_machine_name)
    machine_line = (
        f"Kiosk machine used: {display_machine_name} (matches the box labeled {side_label} in this candidate's stills)"
        if side_label
        else f"Kiosk machine used: {display_machine_name} (side unknown - rely on appearance matching only)"
    )
    rows_line = "; ".join(
        f"receipt {row.get('receipt_number') or row.get('transaction_id') or 'unknown'} (status: {row.get('status') or 'unknown'})"
        for row in rows
    )
    return (
        f"=== Candidate {candidate_index} (use images {range_start} to {range_end} ONLY for this candidate) ===\n"
        f"Transaction row(s) in this one checkout attempt: {rows_line}\n"
        f"{machine_line}\n"
        f"This checkout attempt spans from {anchor_start.isoformat()} to {anchor_end.isoformat()}.\n"
        "These stills are evenly spaced across that whole span.\n"
    )


def _parse_kiosk_box(box_str: str) -> tuple[int, int, int, int] | None:
    try:
        x1, y1, x2, y2 = (int(float(part.strip())) for part in str(box_str).split(","))
        return x1, y1, x2, y2
    except (TypeError, ValueError):
        return None


def _label_kiosk_machines_on_frame(image_path: Path) -> bool:
    """Draws the two configured kiosk-machine zones directly onto a captured
    probe still, labeled RIGHT/LEFT to match the machineName substring
    convention (see _kiosk_machine_side_label) - a VLM follows a visual
    box+label far more reliably than a text description of camera layout.
    kiosk_1_box/kiosk_2_box mirror the KIOSK_1_BOX/KIOSK_2_BOX env vars
    kiosk_runtime.py uses, calibrated against a frame resized to
    kiosk_box_resize_width wide - scaled here to whatever resolution the raw
    ffmpeg snapshot actually came in at.
    """
    box_right = _parse_kiosk_box(settings.kiosk_1_box)
    box_left = _parse_kiosk_box(settings.kiosk_2_box)
    if box_right is None or box_left is None:
        return False
    image = cv2.imread(str(image_path))
    if image is None:
        return False
    height, width = image.shape[:2]
    reference_width = max(1, int(settings.kiosk_box_resize_width))
    scale = width / reference_width
    font_scale = max(0.5, 0.9 * scale)
    thickness = max(1, round(2 * scale))
    for box, label, color in ((box_right, "RIGHT", (60, 60, 255)), (box_left, "LEFT", (255, 140, 0))):
        x1, y1, x2, y2 = (int(round(value * scale)) for value in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        text_origin = (x1 + 6, max(20, y1 - 10))
        cv2.putText(image, label, text_origin, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
    cv2.imwrite(str(image_path), image)
    return True


def _capture_kiosk_probe_frames(
    *,
    location_id: int,
    session_id: int,
    transaction: Mapping[str, Any],
    recorder_channel: str,
    delayed_seconds: int,
    snapshot_root: Path,
) -> list[str]:
    anchor = _utc_naive_to_local(_coerce_datetime_value(transaction.get("payment_attempt_at")))
    if anchor is None:
        # A still-pending transaction never got a payment gateway response, so
        # payment_attempt_at is null - initiated_at (when the customer started
        # scanning items, also UTC from the POS DB) is a much closer stand-in
        # for "customer is physically at the kiosk now" than transaction_time,
        # which for a pending record isn't guaranteed to reflect real customer
        # presence at all. Confirmed live on session 445: initiated_at fell
        # squarely inside the session's own window while transaction_time was
        # ~1.5 minutes after the session's exit trigger - probe frames only
        # span a 5s window around the anchor, so that gap alone was enough to
        # capture nothing.
        anchor = _utc_naive_to_local(_coerce_datetime_value(transaction.get("initiated_at")))
    if anchor is None:
        anchor = _coerce_datetime_value(transaction.get("transaction_time"))
    if anchor is None:
        return []
    receipt_number = str(transaction.get("receipt_number") or transaction.get("transaction_id") or "candidate")
    safe_receipt = re.sub(r"[^A-Za-z0-9._-]+", "_", receipt_number) or "candidate"
    image_urls: list[str] = []
    for index, offset_seconds in enumerate(_KIOSK_TRANSACTION_PROBE_FRAME_OFFSETS_SECONDS, start=1):
        sample_time = anchor + timedelta(seconds=offset_seconds)
        snapshot_path = (
            snapshot_root / safe_receipt / f"probe_{index:02d}_{sample_time.strftime('%Y%m%d_%H%M%S')}.jpg"
        )
        capture_meta = _capture_snapshot_frame(
            location_id=location_id,
            session_id=session_id,
            section="kiosk",
            recorder_channel=recorder_channel,
            start_time=sample_time,
            delayed_seconds=delayed_seconds,
            snapshot_path=snapshot_path,
        )
        if capture_meta["status"] != "ok":
            continue
        try:
            _label_kiosk_machines_on_frame(snapshot_path)
        except Exception:
            logger.exception("Could not draw kiosk machine labels on probe frame %s", snapshot_path)
        _object_key, image_url = _upload_runner_input_file(
            snapshot_path,
            kind="kiosk_transaction_probe_image",
            location_id=location_id,
            session_id=session_id,
            trigger_id=None,
            section="kiosk",
        )
        image_urls.append(image_url)
    return image_urls


def _capture_kiosk_probe_frames_for_range(
    *,
    location_id: int,
    session_id: int,
    group_label: str,
    recorder_channel: str,
    delayed_seconds: int,
    snapshot_root: Path,
    start_time: datetime,
    end_time: datetime,
    frame_count: int = _KIOSK_TRANSACTION_GROUP_PROBE_FRAME_COUNT,
) -> list[str]:
    """Same capture mechanics as _capture_kiosk_probe_frames, but for a
    transaction GROUP that spans a real time range rather than one instant -
    frame_count stills spaced evenly across [start_time, end_time] instead of
    a handful of offsets around one anchor."""
    if end_time <= start_time:
        # Degenerate range (e.g. a group with no payment_attempt_at and no
        # exit_trigger_time to fall back on) - still needs SOME span so the
        # frames aren't all identical.
        end_time = start_time + timedelta(seconds=30)
    span_seconds = (end_time - start_time).total_seconds()
    safe_label = re.sub(r"[^A-Za-z0-9._-]+", "_", group_label) or "group"
    image_urls: list[str] = []
    frame_count = max(1, int(frame_count))
    for index in range(frame_count):
        fraction = index / (frame_count - 1) if frame_count > 1 else 0.0
        sample_time = start_time + timedelta(seconds=span_seconds * fraction)
        snapshot_path = (
            snapshot_root / safe_label / f"probe_{index + 1:02d}_{sample_time.strftime('%Y%m%d_%H%M%S')}.jpg"
        )
        capture_meta = _capture_snapshot_frame(
            location_id=location_id,
            session_id=session_id,
            section="kiosk",
            recorder_channel=recorder_channel,
            start_time=sample_time,
            delayed_seconds=delayed_seconds,
            snapshot_path=snapshot_path,
        )
        if capture_meta["status"] != "ok":
            continue
        try:
            _label_kiosk_machines_on_frame(snapshot_path)
        except Exception:
            logger.exception("Could not draw kiosk machine labels on probe frame %s", snapshot_path)
        _object_key, image_url = _upload_runner_input_file(
            snapshot_path,
            kind="kiosk_transaction_probe_image",
            location_id=location_id,
            session_id=session_id,
            trigger_id=None,
            section="kiosk",
        )
        image_urls.append(image_url)
    return image_urls


def _identify_kiosk_transactions_for_session(
    db: Session,
    *,
    session_id: int,
    location_id: int,
    candidates: list[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Confirms which of a session's candidate transactions actually belong to
    this session's customer, using probe stills around each candidate's own
    paymentAttemptAt plus the session's own entry/exit trigger frames as the
    reference identity - one combined Gemini call regardless of how many
    candidates there are. Replaces the old embedding/gallery-based kiosk_match
    RunPod job, which is no longer used.
    """
    try:
        cctv = repositories.get_cctv_by_location_section(db, location_id=location_id, section="kiosk")
    except Exception as exc:
        return [], {"status": "failed", "error": f"Could not load kiosk CCTV record: {exc}"}
    recorder_channel = str(cctv.get("recorder_channel") or "").strip()
    if not recorder_channel:
        return [], {"status": "failed", "error": "Kiosk CCTV record does not have a recorder_channel."}
    delayed_seconds = _current_delayed_seconds(db, location_id=location_id, section="kiosk", cctv=cctv)

    snapshot_root = build_session_workdir(location_id, session_id) / "kiosk" / "transaction_identification_inputs"
    snapshot_root.mkdir(parents=True, exist_ok=True)

    reference_image_urls = _identity_reference_image_urls_for_session(db, session_id)

    call_image_urls = list(reference_image_urls)
    offset = len(reference_image_urls)
    candidate_blocks: list[str] = []
    indexed_candidates: list[tuple[int, Mapping[str, Any]]] = []
    candidate_image_urls: dict[int, list[str]] = {}
    for candidate_index, transaction in enumerate(candidates, start=1):
        image_urls = _capture_kiosk_probe_frames(
            location_id=location_id,
            session_id=session_id,
            transaction=transaction,
            recorder_channel=recorder_channel,
            delayed_seconds=delayed_seconds,
            snapshot_root=snapshot_root,
        )
        if not image_urls:
            continue
        candidate_blocks.append(
            _build_kiosk_transaction_candidate_block(
                candidate_index=candidate_index,
                transaction=transaction,
                image_count=len(image_urls),
                image_offset=offset,
            )
        )
        call_image_urls.extend(image_urls)
        offset += len(image_urls)
        indexed_candidates.append((candidate_index, transaction))
        candidate_image_urls[candidate_index] = image_urls

    if not indexed_candidates:
        return [], {
            "status": "failed",
            "error": "Could not capture any kiosk probe frames for the candidate transaction(s).",
        }

    prompt = (
        _KIOSK_TRANSACTION_MATCH_INSTRUCTIONS.format(reference_count=len(reference_image_urls))
        + "\n\n"
        + "\n".join(candidate_blocks)
    )
    try:
        result, _meta = _call_kiosk_vision(db, prompt=prompt, image_urls=call_image_urls)
    except Exception as exc:
        logger.exception("Kiosk transaction identification call failed session_id=%s", session_id)
        return [], {"status": "failed", "error": str(exc)}

    results_by_index: dict[int, Mapping[str, Any]] = {}
    for item in (result.get("candidates") if isinstance(result, Mapping) else None) or []:
        if isinstance(item, Mapping) and item.get("candidate_index") is not None:
            try:
                results_by_index[int(item["candidate_index"])] = item
            except (TypeError, ValueError):
                continue

    matched: list[dict[str, Any]] = []
    diagnostics_candidates: list[dict[str, Any]] = []
    for candidate_index, transaction in indexed_candidates:
        item = results_by_index.get(candidate_index) or {}
        confidence = _coerce_number(item.get("confidence"), 0.0)
        belongs = bool(item.get("belongs_to_customer")) and confidence >= _KIOSK_TRANSACTION_MATCH_MIN_CONFIDENCE
        diagnostics_candidates.append(
            {
                "candidate_index": candidate_index,
                "receipt_number": transaction.get("receipt_number"),
                "belongs_to_customer": belongs,
                "confidence": confidence,
                "reasoning": item.get("reasoning"),
                # The exact probe stills this candidate was judged from, so the
                # dashboard can show what the model actually saw next to why it
                # decided what it did - not persisted anywhere else, since these
                # frames only ever otherwise exist transiently for this one call.
                "image_urls": candidate_image_urls.get(candidate_index, []),
            }
        )
        if belongs:
            matched.append(dict(transaction))

    return matched, {
        "status": "success",
        "reference_image_urls": reference_image_urls,
        "candidates": diagnostics_candidates,
    }


def _kiosk_transaction_group_anchor_range(
    *,
    group_key: tuple[Any, Any],
    rows: list[Mapping[str, Any]],
    exit_trigger_time: datetime | None,
) -> tuple[datetime | None, datetime | None]:
    """Start = initiated_at (when the customer started scanning - the same
    for every row in the group by construction). End = the latest
    payment_attempt_at among the group's rows if any resolved, else the
    session's own exit trigger time - a group that never got a payment
    response (pure pending, no attempt at all) has no better signal for
    "when did this customer stop being at the kiosk" than when they left the
    store. Both are UTC from the POS DB / already-local trigger_time
    respectively, so only the POS-derived one gets _utc_naive_to_local.
    """
    _machine_name, initiated_at = group_key
    anchor_start = _utc_naive_to_local(initiated_at) if isinstance(initiated_at, datetime) else None
    if anchor_start is None:
        # Ungroupable row (see _group_transactions_by_machine_and_initiated_at) -
        # fall back to the same anchor chain a lone transaction already uses.
        fallback_row = rows[0]
        anchor_start = _utc_naive_to_local(_coerce_datetime_value(fallback_row.get("payment_attempt_at")))
        if anchor_start is None:
            anchor_start = _utc_naive_to_local(_coerce_datetime_value(fallback_row.get("initiated_at")))
        if anchor_start is None:
            anchor_start = _coerce_datetime_value(fallback_row.get("transaction_time"))
    payment_attempt_times = [
        value
        for row in rows
        if (value := _coerce_datetime_value(row.get("payment_attempt_at"))) is not None
    ]
    anchor_end = _utc_naive_to_local(max(payment_attempt_times)) if payment_attempt_times else exit_trigger_time
    return anchor_start, anchor_end


def _identify_kiosk_transaction_groups_for_session(
    db: Session,
    *,
    session_id: int,
    location_id: int,
    groups: list[tuple[tuple[Any, Any], list[Mapping[str, Any]]]],
    exit_trigger_time: datetime | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Group-level counterpart to _identify_kiosk_transactions_for_session -
    used whenever a session's window has more than one distinct transaction
    GROUP (see _group_transactions_by_machine_and_initiated_at), so there's
    genuine ambiguity about which checkout attempt(s) belong to this
    session's customer. One combined Gemini call covers every group, each
    represented by frames spread across its own whole time span rather than
    a handful of instants around one anchor."""
    try:
        cctv = repositories.get_cctv_by_location_section(db, location_id=location_id, section="kiosk")
    except Exception as exc:
        return [], {"status": "failed", "error": f"Could not load kiosk CCTV record: {exc}"}
    recorder_channel = str(cctv.get("recorder_channel") or "").strip()
    if not recorder_channel:
        return [], {"status": "failed", "error": "Kiosk CCTV record does not have a recorder_channel."}
    delayed_seconds = _current_delayed_seconds(db, location_id=location_id, section="kiosk", cctv=cctv)

    snapshot_root = build_session_workdir(location_id, session_id) / "kiosk" / "transaction_group_identification_inputs"
    snapshot_root.mkdir(parents=True, exist_ok=True)

    reference_image_urls = _identity_reference_image_urls_for_session(db, session_id)

    call_image_urls = list(reference_image_urls)
    offset = len(reference_image_urls)
    candidate_blocks: list[str] = []
    indexed_groups: list[tuple[int, tuple[Any, Any], list[Mapping[str, Any]]]] = []
    group_image_urls: dict[int, list[str]] = {}

    for candidate_index, (group_key, rows) in enumerate(groups, start=1):
        anchor_start, anchor_end = _kiosk_transaction_group_anchor_range(
            group_key=group_key, rows=rows, exit_trigger_time=exit_trigger_time
        )
        if anchor_start is None:
            continue
        if anchor_end is None or anchor_end <= anchor_start:
            anchor_end = anchor_start + timedelta(seconds=30)
        machine_name = group_key[0]
        group_label = f"{machine_name or 'unknown'}_{anchor_start.strftime('%Y%m%d%H%M%S')}"
        image_urls = _capture_kiosk_probe_frames_for_range(
            location_id=location_id,
            session_id=session_id,
            group_label=group_label,
            recorder_channel=recorder_channel,
            delayed_seconds=delayed_seconds,
            snapshot_root=snapshot_root,
            start_time=anchor_start,
            end_time=anchor_end,
        )
        if not image_urls:
            continue
        candidate_blocks.append(
            _build_kiosk_transaction_group_candidate_block(
                candidate_index=candidate_index,
                machine_name=machine_name,
                rows=rows,
                anchor_start=anchor_start,
                anchor_end=anchor_end,
                image_count=len(image_urls),
                image_offset=offset,
            )
        )
        call_image_urls.extend(image_urls)
        offset += len(image_urls)
        indexed_groups.append((candidate_index, group_key, rows))
        group_image_urls[candidate_index] = image_urls

    if not indexed_groups:
        return [], {
            "status": "failed",
            "error": "Could not capture any kiosk probe frames for the candidate transaction group(s).",
        }

    prompt = (
        _KIOSK_TRANSACTION_GROUP_MATCH_INSTRUCTIONS.format(reference_count=len(reference_image_urls))
        + "\n\n"
        + "\n".join(candidate_blocks)
    )
    try:
        result, _meta = _call_kiosk_vision(db, prompt=prompt, image_urls=call_image_urls)
    except Exception as exc:
        logger.exception("Kiosk transaction group identification call failed session_id=%s", session_id)
        return [], {"status": "failed", "error": str(exc)}

    results_by_index: dict[int, Mapping[str, Any]] = {}
    for item in (result.get("candidates") if isinstance(result, Mapping) else None) or []:
        if isinstance(item, Mapping) and item.get("candidate_index") is not None:
            try:
                results_by_index[int(item["candidate_index"])] = item
            except (TypeError, ValueError):
                continue

    matched: list[dict[str, Any]] = []
    diagnostics_candidates: list[dict[str, Any]] = []
    for candidate_index, group_key, rows in indexed_groups:
        item = results_by_index.get(candidate_index) or {}
        confidence = _coerce_number(item.get("confidence"), 0.0)
        belongs = bool(item.get("belongs_to_customer")) and confidence >= _KIOSK_TRANSACTION_MATCH_MIN_CONFIDENCE
        receipt_numbers = [row.get("receipt_number") or row.get("transaction_id") for row in rows]
        diagnostics_candidates.append(
            {
                "candidate_index": candidate_index,
                "machine_name": group_key[0],
                "receipt_numbers": receipt_numbers,
                "belongs_to_customer": belongs,
                "confidence": confidence,
                "reasoning": item.get("reasoning"),
                "image_urls": group_image_urls.get(candidate_index, []),
            }
        )
        if belongs:
            matched.extend(dict(row) for row in rows)

    return matched, {
        "status": "success",
        "reference_image_urls": reference_image_urls,
        "candidates": diagnostics_candidates,
    }


def _time_value_to_parts(value: Any) -> tuple[int, int, int]:
    if hasattr(value, "hour") and hasattr(value, "minute"):
        return int(value.hour), int(value.minute), int(getattr(value, "second", 0) or 0)
    if isinstance(value, timedelta):
        total_seconds = int(value.total_seconds())
        return (total_seconds // 3600) % 24, (total_seconds // 60) % 60, total_seconds % 60
    text_value = str(value or "00:00:00")
    parts = [int(part) for part in text_value.split(":")[:3]]
    while len(parts) < 3:
        parts.append(0)
    return parts[0], parts[1], parts[2]


def _combine_local_datetime(day: datetime, value: Any) -> datetime:
    hour, minute, second = _time_value_to_parts(value)
    return day.replace(hour=hour, minute=minute, second=second, microsecond=0)


def _time_period_zoneinfo() -> ZoneInfo:
    try:
        return ZoneInfo(settings.time_period_timezone)
    except ZoneInfoNotFoundError:
        logger.warning(
            "Invalid THEFT_API_TIME_PERIOD_TIMEZONE=%s; falling back to Asia/Kuala_Lumpur",
            settings.time_period_timezone,
        )
        return ZoneInfo("Asia/Kuala_Lumpur")


def _time_period_now() -> datetime:
    return datetime.now(_time_period_zoneinfo()).replace(tzinfo=None, microsecond=0)


def _utc_naive_to_local(value: datetime | None) -> datetime | None:
    # initiatedAt/paymentAttemptAt come back from the POS DB as UTC (naive,
    # like everything else this codebase reads), while transaction_time
    # ("Formatted Timestamp") is already Malaysia local time - mixing them
    # without converting first is exactly the UTC-vs-local bug that broke
    # kiosk video timing earlier (2:34am vs 10:34am). Every value this
    # codebase otherwise works with is a naive datetime implicitly meaning
    # Malaysia local time, so this normalizes to match that convention rather
    # than introducing timezone-aware datetimes into the mix.
    if value is None:
        return None
    aware_utc = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    return aware_utc.astimezone(_time_period_zoneinfo()).replace(tzinfo=None)


def _local_naive_to_utc(value: datetime | None) -> datetime | None:
    # Inverse of _utc_naive_to_local above - converts a naive datetime
    # implicitly meaning Malaysia local time (e.g. start_time/end_time,
    # derived from trigger_event.trigger_time) into naive UTC, for comparing
    # against a column actually stored in UTC (e.g. tds_thief_alert.createdAt).
    # Missing this is the exact same class of bug _utc_naive_to_local exists
    # to prevent, just in the opposite direction - confirmed live:
    # multiple_minus_button_alert never fired because
    # list_minus_button_alerts_for_window compared a UTC createdAt directly
    # against a local start_time/end_time window with no conversion, an
    # 8-hour mismatch that pushed every real alert outside the window it was
    # actually computed to cover.
    if value is None:
        return None
    aware_local = value.replace(tzinfo=_time_period_zoneinfo()) if value.tzinfo is None else value.astimezone(_time_period_zoneinfo())
    return aware_local.astimezone(UTC).replace(tzinfo=None)


def _to_time_period_local_naive(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=None, microsecond=0)
    return value.astimezone(_time_period_zoneinfo()).replace(tzinfo=None, microsecond=0)


def _last_completed_period_window(period: Mapping[str, Any], *, now: datetime | None = None) -> tuple[datetime, datetime]:
    current = _to_time_period_local_naive(now) if now is not None else _time_period_now()
    today = current.replace(hour=0, minute=0, second=0, microsecond=0)
    start_today = _combine_local_datetime(today, period.get("start_time"))
    end_today = _combine_local_datetime(today, period.get("end_time"))
    if end_today <= start_today:
        end_today += timedelta(days=1)
    if current >= end_today:
        return start_today, end_today
    return start_today - timedelta(days=1), end_today - timedelta(days=1)


def _period_window_for_local_datetime(period: Mapping[str, Any], value: datetime) -> tuple[datetime, datetime] | None:
    current = value.replace(tzinfo=None, microsecond=0)
    day = current.replace(hour=0, minute=0, second=0, microsecond=0)
    window_start = _combine_local_datetime(day, period.get("start_time"))
    window_end = _combine_local_datetime(day, period.get("end_time"))
    if window_end <= window_start:
        if current < window_end:
            window_start -= timedelta(days=1)
        else:
            window_end += timedelta(days=1)
    if window_start <= current < window_end:
        return window_start, window_end
    return None


def _period_window_for_datetime(period: Mapping[str, Any], value: datetime) -> tuple[datetime, datetime] | None:
    return _period_window_for_local_datetime(period, _to_time_period_local_naive(value))


def _is_recently_completed_grouping_window(window_end: datetime, current: datetime) -> bool:
    # Bounds both (a) how long prepare_due_grouping_batches will keep waiting for
    # straggling frame retrievals to finish for a window (see
    # has_pending_trigger_frame_retrieval_in_window below), and (b) how long a
    # window stays eligible to be picked up at all if the worker itself was down
    # (a restart/rebuild) when it closed. Kept generous (hours, not minutes) so a
    # brief outage doesn't permanently orphan that period's triggers - it does NOT
    # mean scheduled grouping will backfill old windows indefinitely; a
    # newly-enabled period still only reaches back this far, not to its full history.
    grace_minutes = max(1, int(settings.grouping_window_grace_minutes or 60))
    return window_end <= current < window_end + timedelta(minutes=grace_minutes)


def _period_code_for_datetime(db: Session, location_id: int, value: datetime | None) -> str | None:
    if value is None:
        return None
    periods = repositories.list_filter_time_periods(db, selected_only=False)
    scoped_periods = [
        period
        for period in periods
        if period.get("location_id") is None or int(period["location_id"]) == int(location_id)
    ]
    scoped_periods.sort(key=lambda period: 0 if period.get("location_id") is not None else 1)
    for period in scoped_periods:
        if _period_window_for_datetime(period, value) is not None:
            return str(period.get("period_code") or "period")
    return None


def _grouping_candidate_periods_for_location(periods: list[dict[str, Any]], location_id: int) -> list[dict[str, Any]]:
    local_periods = [
        period
        for period in periods
        if period.get("location_id") is not None and int(period["location_id"]) == int(location_id)
    ]
    return local_periods if local_periods else [period for period in periods if period.get("location_id") is None]


def _selected_grouping_periods_for_location(periods: list[dict[str, Any]], location_id: int, *, now: datetime | None = None) -> list[dict[str, Any]]:
    from .period_weekdays import enabled_on
    current = now if now is not None else _time_period_now()
    return [
        period
        for period in _grouping_candidate_periods_for_location(periods, location_id)
        if enabled_on(period, _last_completed_period_window(period, now=current)[0])
    ]


def _unselected_grouping_periods_for_location(periods: list[dict[str, Any]], location_id: int, *, now: datetime | None = None) -> list[dict[str, Any]]:
    # The other half of _selected_grouping_periods_for_location's candidate
    # set - periods that exist and apply to this location but aren't turned
    # on. prepare_due_grouping_batches still creates a 'avoid' batch row for
    # these once their window closes, purely so the Grouping/Report list has
    # a complete picture of every window (on or off) instead of a gap that
    # looks identical to a genuinely missed one.
    from .period_weekdays import enabled_on
    current = now if now is not None else _time_period_now()
    return [
        period
        for period in _grouping_candidate_periods_for_location(periods, location_id)
        if not enabled_on(period, _last_completed_period_window(period, now=current)[0])
    ]


def _grouping_time_from_trigger_frame_asset(row: Mapping[str, Any]) -> datetime | None:
    trigger_time = _coerce_datetime_value(row.get("trigger_time"))
    if trigger_time is not None:
        # trigger_event.trigger_time is the store event time used for period grouping.
        return trigger_time.replace(tzinfo=None, microsecond=0)
    frame_start_time = _coerce_datetime_value(row.get("frame_asset_start_time"))
    return frame_start_time.replace(tzinfo=None, microsecond=0) if frame_start_time is not None else None


def _frame_urls_from_video_asset(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    metadata = row.get("video_asset_metadata")
    if not isinstance(metadata, Mapping):
        return []
    frames = metadata.get("frames")
    if not isinstance(frames, list):
        return []
    payload: list[dict[str, Any]] = []
    for frame in frames:
        if not isinstance(frame, Mapping):
            continue
        image_url = str(frame.get("image_url") or "").strip()
        if not image_url:
            continue
        payload.append(
            {
                "index": frame.get("index"),
                "sample_time": frame.get("sample_time"),
                "offset_seconds": frame.get("offset_seconds"),
                "image_object_key": frame.get("image_object_key"),
                "image_url": image_url,
            }
        )
    return payload


def _frame_urls_from_trigger_frame_asset(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    frames = row.get("trigger_frames")
    if not isinstance(frames, list):
        return []
    payload: list[dict[str, Any]] = []
    for frame in frames:
        if not isinstance(frame, Mapping):
            continue
        image_url = str(frame.get("image_url") or "").strip()
        if not image_url:
            continue
        payload.append(
            {
                "index": frame.get("frame_index"),
                "sample_time": frame.get("sample_time"),
                "image_url": image_url,
            }
        )
    return payload


_GROUPING_FRAMES_PER_TRIGGER_APP_SETTING_KEY = "grouping_frames_per_trigger"


def _grouping_frames_per_trigger(db: Session | None = None) -> int:
    # Live-adjustable from the Settings page via app_setting when a db
    # session is available, falling back to the .env default otherwise (a
    # few call sites - e.g. _first_trigger_frame_payload's bare default -
    # don't have a session handy, and a stale display-cap fallback there is
    # low-stakes enough not to force one through).
    if db is not None:
        stored = repositories.get_app_setting(db, _GROUPING_FRAMES_PER_TRIGGER_APP_SETTING_KEY)
        if stored:
            try:
                return max(1, int(stored))
            except (TypeError, ValueError):
                pass
    return max(1, int(settings.grouping_gemini_frames_per_trigger or 5))


def _grouping_gemini_max_images_per_request() -> int:
    return max(1, int(settings.grouping_gemini_max_images_per_request or 90))


def _grouping_gemini_resize_scale() -> float | None:
    scale = _coerce_number(settings.grouping_gemini_image_scale, 1.0)
    return scale if 0 < scale < 1 else None


def _grouping_deepseek_resize_scale() -> float | None:
    scale = _coerce_number(settings.grouping_deepseek_image_scale, 1.0)
    return scale if 0 < scale < 1 else None


def _grouping_glm_resize_scale() -> float | None:
    scale = _coerce_number(settings.glm_image_scale, 1.0)
    return scale if 0 < scale < 1 else None


def _grouping_openai_resize_scale() -> float | None:
    scale = _coerce_number(settings.openai_image_scale, 1.0)
    return scale if 0 < scale < 1 else None


def _grouping_openrouter_resize_scale() -> float | None:
    scale = _coerce_number(settings.openrouter_image_scale, 1.0)
    return scale if 0 < scale < 1 else None


def _first_trigger_frame_payload(frames: list[dict[str, Any]], limit: int | None = None) -> list[dict[str, Any]]:
    if limit is None:
        limit = _grouping_frames_per_trigger()
    return frames[: max(1, int(limit))]


_MOTION_SENSOR_TRIGGER_SOURCE = "motion_sensor"

_MOTION_PERSON_PRESENCE_PROMPT = (
    "These images are sampled frames from a single store security trigger. Determine "
    "whether any image shows a real human physically present in front of the store door, "
    "in the immediate doorway/entrance area. A person need not open the door or enter the store. "
    "Do not count people visible only farther away on the sidewalk, road, or in the background. "
    "Do not count posters, screen images, carts, pets, shadows, or lighting changes as a real human. "
    'Respond with a JSON object only: {"person_present": true|false, "confidence": <0-1 number>}.'
)


def _check_motion_sensor_person_presence(db: Session, row: Mapping[str, Any]) -> bool:
    """For a single motion_sensor-sourced trigger whose frames are ready, asks
    the vision model whether a person is physically in front of the store door - motion sensors can
    false-trigger on carts/pets/shadows/lighting changes, unlike
    front_door_sensor where the door physically opening is already a strong
    signal, so only motion_sensor triggers go through this gate at all.
    Returns True (use this trigger in grouping) when a person is confirmed OR
    the check itself fails for any reason - a flaky API call must never cost a
    real customer, so this fails open. Returns False only on an explicit "no
    person" reading, which gets cached on trigger_event so it's never
    re-checked by a later batch-build pass or retry.
    """
    trigger_id = int(row["trigger_id"])
    frame_urls = [
        frame["image_url"]
        for frame in _first_trigger_frame_payload(_frame_urls_from_trigger_frame_asset(row))
        if frame.get("image_url")
    ]
    if not frame_urls:
        return True

    provider = _current_jev_stage_provider(db, "presence")
    default_model = str(settings.grouping_gemini_model or "gemini-3.5-flash-lite").strip()
    model = "openrouter-jev-1.14" if provider == "jev" else _current_grouping_model_name(db, default_model)
    run_id = repositories.create_script_run_started(
        db, session_id=None, trigger_id=trigger_id, script_name="grouping",
        model_name=f"{model}_person_presence", command=SCRIPT_RUN_COMMAND_REDACTED,
        runner_payload={"stage": "person_presence", "trigger_id": trigger_id,
                        "location_id": row.get("location_id"), "image_urls": frame_urls},
    )
    try:
        if provider == "jev":
            result = jev_pipeline.check_person_presence(db, run_id, frame_urls)
        else:
            result, call_meta = _call_grouping_vision(
                db,
                prompt=_MOTION_PERSON_PRESENCE_PROMPT,
                image_urls=frame_urls,
                gemini_model_name=default_model,
                gemini_resize_scale=_grouping_gemini_resize_scale(),
                script_run_id=run_id,
            )
            _record_grouping_cost(db, run_id, call_meta)
        if not isinstance(result.get("person_present"), bool):
            raise ValueError("Presence response must contain a boolean person_present.")
        repositories.finish_script_run(
            db, run_id, status="success",
            stdout_log=repositories.merge_script_run_stdout_fields(db, run_id, result), stderr_log="",
        )
    except Exception as exc:
        repositories.finish_script_run(
            db, run_id, status="failed",
            stdout_log=repositories.merge_script_run_stdout_fields(db, run_id, {"error": str(exc), "fail_open": True}),
            stderr_log=str(exc),
        )
        logger.warning(
            "Motion-sensor person-presence check failed for trigger_id=%s - using it in grouping anyway "
            "(fail open)",
            trigger_id,
            exc_info=True,
        )
        return True

    present = bool(result.get("person_present", True))
    confidence = _coerce_number(result.get("confidence"))
    if result.get("uncertain"):
        return True
    repositories.set_trigger_motion_person_present(db, trigger_id, present=present, confidence=confidence)
    if not present:
        logger.info(
            "Motion-sensor trigger_id=%s has no confirmed person present (confidence=%s) - excluding from "
            "grouping",
            trigger_id,
            confidence,
        )
    return present


def _filter_motion_sensor_ready_assets(db: Session, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drops motion_sensor-sourced triggers with no confirmed person in their
    frames before they're ever linked into a grouping batch - every other
    trigger_source (front_door_sensor, aqara, etc.) passes through untouched.
    Applied at every call site that lists ready trigger frame assets for
    grouping, so adjacent/text/direct/repair never see an excluded trigger.
    """
    kept: list[dict[str, Any]] = []
    for row in rows:
        if row.get("trigger_source") != _MOTION_SENSOR_TRIGGER_SOURCE:
            kept.append(row)
            continue
        cached = row.get("motion_person_present")
        if cached is not None:
            if bool(cached):
                kept.append(row)
            continue
        if _check_motion_sensor_person_presence(db, row):
            kept.append(row)
    return kept


def _link_ready_triggers_into_batch(
    db: Session,
    *,
    batch_id: int,
    window_start: datetime,
    window_end: datetime,
    ready_assets: list[dict[str, Any]],
) -> int:
    # Same eligibility list prepare_manual_grouping_batches_for_range uses -
    # list_manual_grouping_ready_trigger_frame_assets already excludes any
    # trigger already linked to a pending/dispatching/running batch or
    # already 'grouped', so linking the same rows here to a 'missed'/'avoid'
    # placeholder can't double up with whatever a later window or a manual
    # Run-By-Time-Range call also picks up - those triggers stay eligible
    # until something actually processes them.
    matched_rows = [
        row
        for row in ready_assets
        if (grouping_time := _grouping_time_from_trigger_frame_asset(row)) is not None
        and window_start <= grouping_time < window_end
    ]
    for row in matched_rows:
        repositories.upsert_grouping_item(
            db,
            batch_id=batch_id,
            trigger_id=int(row["trigger_id"]),
            video_asset_id=None,
            frame_payload={"frames": _first_trigger_frame_payload(_frame_urls_from_trigger_frame_asset(row))},
        )
    return len(matched_rows)


def prepare_due_grouping_batches(db: Session) -> list[dict[str, Any]]:
    periods = repositories.list_filter_time_periods(db, selected_only=False)
    if not periods:
        return []
    locations = repositories.list_locations(db)
    location_ids = [int(row["id"]) for row in locations if row.get("id") is not None]
    prepared: list[dict[str, Any]] = []
    current = _time_period_now()
    for location_id in location_ids:
        for period in _unselected_grouping_periods_for_location(periods, location_id, now=current):
            period_window_start, period_window_end = _last_completed_period_window(period, now=current)
            if period_window_end > current:
                continue
            period_code = str(period.get("period_code") or "period")
            existing_batch = repositories.get_grouping_batch_by_window(
                db,
                location_id=location_id,
                period_code=period_code,
                window_start=period_window_start,
                window_end=period_window_end,
            )
            if existing_batch is not None:
                continue
            avoid_batch = repositories.create_grouping_batch(
                db,
                location_id=location_id,
                period_code=period_code,
                window_start=period_window_start,
                window_end=period_window_end,
                status="avoid",
            )
            linked_count = _link_ready_triggers_into_batch(
                db,
                batch_id=int(avoid_batch["id"]),
                window_start=period_window_start,
                window_end=period_window_end,
                ready_assets=_filter_motion_sensor_ready_assets(
                    db,
                    repositories.list_ready_trigger_frame_assets_in_window(
                        db,
                        location_id=location_id,
                        window_start=period_window_start,
                        window_end=period_window_end,
                    ),
                ),
            )
            repositories.update_grouping_batch(
                db,
                int(avoid_batch["id"]),
                {
                    "issue_reason": "Period is not active for this location on the window's start day - not automatically processed.",
                    "finished_at": datetime.now(UTC),
                },
            )
            logger.info(
                "Created 'avoid' grouping batch_id=%s with %s linked trigger(s): location_id=%s period_code=%s "
                "window_start=%s window_end=%s",
                avoid_batch["id"],
                linked_count,
                location_id,
                period_code,
                period_window_start,
                period_window_end,
            )

        selected_periods = _selected_grouping_periods_for_location(periods, location_id, now=current)
        if not selected_periods:
            continue
        # Give every trigger inside one of THIS cycle's actual due-batch
        # windows a fresh shot before grouping runs: 'issue' rows are
        # re-queued for a real retrieval retry. Scoped to real due windows
        # (the same ones the per-period loop below computes) rather than
        # "this time-of-day on any calendar day", so we don't bother
        # resetting a trigger whose calendar day has no due batch this cycle
        # anyway.
        due_windows: list[tuple[datetime, datetime]] = []
        for period in selected_periods:
            period_window_start, period_window_end = _last_completed_period_window(period, now=current)
            period_code = str(period.get("period_code") or "period")
            # Checked unconditionally, up front, so both branches below can tell
            # a genuinely-missed window apart from one that already got a batch
            # (built earlier this same day, while still within grace) - without
            # this, re-evaluating the SAME "last completed" window on every poll
            # for the rest of the day would keep flagging an already-successful
            # window as "missed" the moment it later fell outside the grace
            # period, which is exactly what happened before this fix.
            existing_batch = repositories.get_grouping_batch_by_window(
                db,
                location_id=location_id,
                period_code=period_code,
                window_start=period_window_start,
                window_end=period_window_end,
            )
            if not _is_recently_completed_grouping_window(period_window_end, current):
                # Two different things collapse into this one branch: the window
                # hasn't closed yet (normal, happens on almost every cycle), or it
                # closed so long ago (past grouping_window_grace_minutes - usually
                # because the worker itself was down/redeploying, or dispatch was
                # silently blocked, through the whole grace period) that it's too
                # late to automatically process. The second case used to just log
                # a warning and otherwise vanish - now a real batch row is created
                # with status='missed' so the gap is visible (and, if genuinely
                # wanted later, retryable via the normal Retry action) in the
                # Grouping/Report list instead of only ever showing up in a log
                # line. get_grouping_batch_by_window (via existing_batch above)
                # is itself the dedupe - this only runs once per window.
                if existing_batch is None and period_window_end <= current:
                    missed_batch = repositories.create_grouping_batch(
                        db,
                        location_id=location_id,
                        period_code=period_code,
                        window_start=period_window_start,
                        window_end=period_window_end,
                        status="missed",
                    )
                    linked_count = _link_ready_triggers_into_batch(
                        db,
                        batch_id=int(missed_batch["id"]),
                        window_start=period_window_start,
                        window_end=period_window_end,
                        ready_assets=_filter_motion_sensor_ready_assets(
                            db,
                            repositories.list_ready_trigger_frame_assets_in_window(
                                db,
                                location_id=location_id,
                                window_start=period_window_start,
                                window_end=period_window_end,
                            ),
                        ),
                    )
                    repositories.update_grouping_batch(
                        db,
                        int(missed_batch["id"]),
                        {
                            "issue_reason": (
                                f"Missed automatic batch - past the {settings.grouping_window_grace_minutes}m grace period."
                            ),
                            "finished_at": datetime.now(UTC),
                        },
                    )
                    logger.warning(
                        "Created 'missed' grouping batch_id=%s with %s linked trigger(s) (past %sm grace, never "
                        "automatically processed): location_id=%s period_code=%s window_start=%s window_end=%s",
                        missed_batch["id"],
                        linked_count,
                        settings.grouping_window_grace_minutes,
                        location_id,
                        period_code,
                        period_window_start,
                        period_window_end,
                    )
                continue
            # A window with a batch already built for it won't get a NEW one
            # this cycle either (see "if existing is not None: continue"
            # below) - resetting triggers for it here would be just as
            # pointless as resetting for a wrong-calendar-day window: nothing
            # will consume them, and the staleness sweep flags them right
            # back before the next cycle. Only reset for a window that will
            # genuinely get a fresh batch-build attempt this cycle.
            if existing_batch:
                continue
            due_windows.append(
                (
                    period_window_start
                    - timedelta(minutes=max(0, int(settings.grouping_carry_forward_buffer_minutes))),
                    period_window_end,
                )
            )
        requeued_count = repositories.reset_all_issue_frame_assets_within_periods(
            db,
            location_id=location_id,
            due_windows=due_windows,
        )
        if requeued_count:
            logger.info(
                "location_id=%s ahead of this cycle's batch construction: re-queued %s "
                "'issue' trigger_frame_asset row(s) for a real retrieval retry",
                location_id,
                requeued_count,
            )
        for period in selected_periods:
            window_start, window_end = _last_completed_period_window(period, now=current)
            if not _is_recently_completed_grouping_window(window_end, current):
                continue
            period_code = str(period.get("period_code") or "period")
            # Everything past this point only ever runs for a window that has
            # actually closed and is still within grace - logging every
            # decision from here on is cheap (a handful of times per period
            # per day, not every poll) and turns "why didn't this window get
            # a batch" from a guessing game into something the very next
            # poll answers directly.
            existing = repositories.get_grouping_batch_by_window(
                db,
                location_id=location_id,
                period_code=period_code,
                window_start=window_start,
                window_end=window_end,
            )
            if existing is not None:
                logger.info(
                    "Due-window check location_id=%s period_code=%s window=%s-%s: batch_id=%s already exists "
                    "(status=%s), skipping",
                    location_id,
                    period_code,
                    window_start,
                    window_end,
                    existing.get("id"),
                    existing.get("status"),
                )
                continue

            # Only pull in triggers from this exact window, plus a short buffer just
            # before it starts (for an entry that fired a few minutes before the
            # boundary and is still waiting on its exit) - not "however old and still
            # unresolved", which let multi-day-old orphaned triggers keep getting
            # swept into every future batch forever with no way to age out.
            carry_forward_cutoff = window_start - timedelta(
                minutes=max(0, int(settings.grouping_carry_forward_buffer_minutes))
            )
            # Don't lock in this window's trigger set while some of its own triggers
            # are still mid-retrieval, or only partially retrieved (fewer than the
            # expected frame count) - wait (up to the grace window above) for
            # everything to finish first, rather than snapshotting a partial batch.
            expected_frame_count = _grouping_frames_per_trigger(db)
            repositories.requeue_incomplete_trigger_frame_assets_in_window(
                db,
                location_id=location_id,
                window_start=carry_forward_cutoff,
                window_end=window_end,
                min_frame_count=expected_frame_count,
            )
            if repositories.has_pending_trigger_frame_retrieval_in_window(
                db,
                location_id=location_id,
                window_start=carry_forward_cutoff,
                window_end=window_end,
                min_frame_count=expected_frame_count,
            ):
                logger.info(
                    "Due-window check location_id=%s period_code=%s window=%s-%s: still has pending/incomplete "
                    "trigger frame retrieval (expected_frame_count=%s), skipping this cycle",
                    location_id,
                    period_code,
                    window_start,
                    window_end,
                    expected_frame_count,
                )
                continue

            # Fetched scoped to THIS window (plus its carry-forward buffer)
            # directly in SQL, not filtered client-side out of a flat,
            # location-wide "oldest N" list - the latter silently excluded
            # a genuinely-due window's own triggers once the location's
            # overall backlog of ready-but-unlinked triggers (e.g. from
            # older 'missed'/'avoid' windows, before those linked their own
            # triggers) exceeded the old fetch's cap. Confirmed live: this is
            # exactly why today's early_evening window never got a batch
            # despite every one of its own triggers being fully ready and
            # completely unlinked.
            window_ready_assets = _filter_motion_sensor_ready_assets(
                db,
                repositories.list_ready_trigger_frame_assets_in_window(
                    db,
                    location_id=location_id,
                    window_start=carry_forward_cutoff,
                    window_end=window_end,
                ),
            )
            current_window_rows: list[dict[str, Any]] = []
            carried_over_rows: list[dict[str, Any]] = []
            for row in window_ready_assets:
                grouping_time = _grouping_time_from_trigger_frame_asset(row)
                if grouping_time is None:
                    continue
                if window_start <= grouping_time < window_end:
                    current_window_rows.append(row)
                elif carry_forward_cutoff <= grouping_time < window_start:
                    carried_over_rows.append(row)
            trigger_assets = current_window_rows + carried_over_rows
            if not trigger_assets:
                logger.info(
                    "Due-window check location_id=%s period_code=%s window=%s-%s (carry_forward_cutoff=%s): "
                    "query returned %s ready trigger frame asset row(s), but 0 matched this window's time range "
                    "after filtering - skipping, nothing to build a batch from",
                    location_id,
                    period_code,
                    window_start,
                    window_end,
                    carry_forward_cutoff,
                    len(window_ready_assets),
                )
                continue
            batch = repositories.create_grouping_batch(
                db,
                location_id=location_id,
                period_code=period_code,
                window_start=window_start,
                window_end=window_end,
            )
            for row in trigger_assets:
                repositories.upsert_grouping_item(
                    db,
                    batch_id=int(batch["id"]),
                    trigger_id=int(row["trigger_id"]),
                    video_asset_id=None,
                    frame_payload={"frames": _first_trigger_frame_payload(_frame_urls_from_trigger_frame_asset(row))},
                )
            prepared.append(batch)
            logger.info(
                "Prepared scheduled grouping batch location_id=%s period_code=%s window_start=%s window_end=%s "
                "trigger_count=%s carried_over_count=%s batch_id=%s",
                location_id,
                period_code,
                window_start,
                window_end,
                len(trigger_assets),
                len(carried_over_rows),
                batch.get("id"),
            )
    return prepared


def prepare_manual_grouping_batches(db: Session) -> list[dict[str, Any]]:
    locations = repositories.list_locations(db)
    prepared: list[dict[str, Any]] = []
    for location in locations:
        location_id = int(location["id"])
        ready_assets = _filter_motion_sensor_ready_assets(
            db,
            repositories.list_manual_grouping_ready_trigger_frame_assets(
                db,
                location_id=location_id,
                limit=200,
            ),
        )
        if not ready_assets:
            continue
        newest_trigger_time = max(
            (_coerce_datetime_value(row.get("trigger_time")) for row in ready_assets),
            default=None,
        )
        if newest_trigger_time is None:
            continue
        window_start = newest_trigger_time - timedelta(hours=1)
        window_end = newest_trigger_time + timedelta(seconds=1)
        trigger_assets = [
            row
            for row in ready_assets
            if (grouping_time := _coerce_datetime_value(row.get("trigger_time"))) is not None
            and window_start <= grouping_time < window_end
        ]
        if not trigger_assets:
            continue
        batch = repositories.create_grouping_batch(
            db,
            location_id=location_id,
            period_code="manual",
            window_start=window_start,
            window_end=window_end,
        )
        if str(batch.get("status") or "").strip().lower() in {"failed", "issue"}:
            batch = repositories.update_grouping_batch(
                db,
                int(batch["id"]),
                {
                    "status": "pending",
                    "issue_reason": "Manual grouping retry queued.",
                },
            )
        for row in trigger_assets:
            repositories.upsert_grouping_item(
                db,
                batch_id=int(batch["id"]),
                trigger_id=int(row["trigger_id"]),
                video_asset_id=None,
                frame_payload={"frames": _first_trigger_frame_payload(_frame_urls_from_trigger_frame_asset(row))},
            )
        prepared.append(batch)
    return prepared


def prepare_manual_grouping_batches_for_range(
    db: Session,
    *,
    start_time: Any,
    end_time: Any,
    location_id: int | None = None,
) -> list[dict[str, Any]]:
    window_start = _coerce_datetime_value(start_time)
    window_end = _coerce_datetime_value(end_time)
    if window_start is None or window_end is None:
        raise ValueError("Start time and end time are required.")
    if window_end <= window_start:
        raise ValueError("End time must be after start time.")

    locations = repositories.list_locations(db)
    if location_id is not None:
        locations = [row for row in locations if int(row["id"]) == int(location_id)]
    prepared: list[dict[str, Any]] = []
    for location in locations:
        current_location_id = int(location["id"])
        ready_assets = _filter_motion_sensor_ready_assets(
            db,
            repositories.list_manual_grouping_ready_trigger_frame_assets(
                db,
                location_id=current_location_id,
                limit=1000,
            ),
        )
        trigger_assets = [
            row
            for row in ready_assets
            if (grouping_time := _coerce_datetime_value(row.get("trigger_time"))) is not None
            and window_start <= grouping_time < window_end
        ]
        if not trigger_assets:
            continue
        batch = repositories.create_grouping_batch(
            db,
            location_id=current_location_id,
            period_code="manual_range",
            window_start=window_start,
            window_end=window_end,
        )
        if str(batch.get("status") or "").strip().lower() in {"failed", "issue"}:
            batch = repositories.update_grouping_batch(
                db,
                int(batch["id"]),
                {
                    "status": "pending",
                    "issue_reason": "Manual time-range grouping retry queued.",
                },
            )
        for row in trigger_assets:
            repositories.upsert_grouping_item(
                db,
                batch_id=int(batch["id"]),
                trigger_id=int(row["trigger_id"]),
                video_asset_id=None,
                frame_payload={"frames": _first_trigger_frame_payload(_frame_urls_from_trigger_frame_asset(row))},
            )
        prepared.append(batch)
    return prepared


def create_self_grouping_batch(
    db: Session,
    *,
    location_id: int,
    start_time: Any,
    end_time: Any,
    groups: list[Mapping[str, Any]],
) -> dict[str, Any]:
    window_start = _coerce_datetime_value(start_time)
    window_end = _coerce_datetime_value(end_time)
    if window_start is None or window_end is None:
        raise ValueError("Start time and end time are required.")
    if window_end <= window_start:
        raise ValueError("End time must be after start time.")
    if not groups:
        raise ValueError("At least one self group is required.")

    frame_assets = repositories.list_trigger_frame_assets(
        db,
        limit=500,
        location_id=location_id,
        start_time=window_start,
        end_time=window_end,
    )
    frames_by_trigger = {
        int(row["trigger_id"]): _first_trigger_frame_payload(list(row.get("frames") or []))
        for row in frame_assets
        if row.get("trigger_id") is not None
    }
    times_by_trigger = {
        int(row["trigger_id"]): _coerce_datetime_value(row.get("start_time"))
        for row in frame_assets
        if row.get("trigger_id") is not None
    }
    available_trigger_ids = set(frames_by_trigger)
    normalized_groups: list[dict[str, Any]] = []
    used_trigger_ids: set[int] = set()

    for index, group in enumerate(groups, start=1):
        entry_ids = _group_trigger_id_list(group.get("entry"))
        exit_ids = [trigger_id for trigger_id in _group_trigger_id_list(group.get("exit")) if trigger_id not in entry_ids]
        if len(entry_ids) != 1:
            raise ValueError(f"Self group {index} must have exactly one entry trigger.")
        missing_ids = [trigger_id for trigger_id in entry_ids + exit_ids if trigger_id not in available_trigger_ids]
        if missing_ids:
            raise ValueError(f"Self group {index} contains trigger(s) outside this frame window: {missing_ids}.")
        entry_time = times_by_trigger.get(entry_ids[0])
        invalid_exit_ids = [
            trigger_id
            for trigger_id in exit_ids
            if entry_time is not None
            and times_by_trigger.get(trigger_id) is not None
            and times_by_trigger[trigger_id] <= entry_time
        ]
        if invalid_exit_ids:
            raise ValueError(
                f"Self group {index} has exit trigger(s) earlier than or equal to entry trigger {entry_ids[0]}: {invalid_exit_ids}."
            )
        if any(trigger_id in used_trigger_ids for trigger_id in entry_ids + exit_ids):
            raise ValueError(f"Self group {index} reuses a trigger that is already in another group.")
        used_trigger_ids.update(entry_ids + exit_ids)
        normalized_groups.append(
            {
                "group_id": str(group.get("group_id") or index),
                "entry": entry_ids,
                "exit": exit_ids,
                "score": 1.0,
                "reason": "self_grouped_by_user",
                "source": "self_group",
                "total_customer": _coerce_int(group.get("total_customer"), 1),
            }
        )

    grouping_summary = {
        "batch_id": None,
        "location_id": location_id,
        "period_code": "self_group",
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
        "groups": normalized_groups,
        "open_entries": [],
        "unknown": [],
        "notes": ["Self grouping created by dashboard user."],
        "diagnostics": {
            "mode": "self_group",
            "trigger_count": len(available_trigger_ids),
            "group_count": len(normalized_groups),
            "ignored_count": len(available_trigger_ids - used_trigger_ids),
        },
    }
    batch = repositories.create_grouping_batch(
        db,
        location_id=location_id,
        period_code="self_group",
        window_start=window_start,
        window_end=window_end,
    )
    batch_id = int(batch["id"])
    grouping_summary["batch_id"] = batch_id
    repositories.delete_filter_confidence_results_for_batch(db, batch_id)
    repositories.delete_grouping_items_for_batch(db, batch_id)
    for group in normalized_groups:
        for role in ("entry", "exit"):
            for trigger_id in group[role]:
                repositories.upsert_grouping_item(
                    db,
                    batch_id=batch_id,
                    trigger_id=int(trigger_id),
                    video_asset_id=None,
                    group_key=str(group["group_id"]),
                    role=role,
                    status="grouped",
                    score=1.0,
                    frame_payload={"frames": frames_by_trigger.get(int(trigger_id), [])},
                    result_payload=group,
                )
    now = datetime.now(UTC)
    batch = repositories.update_grouping_batch(
        db,
        batch_id,
        {
            "status": "success",
            "result_payload": grouping_summary,
            "started_at": now,
            "finished_at": now,
        },
    )
    repositories.mark_grouping_batch_frame_assets_processed(db, batch_id)
    return {
        "ok": True,
        "batch": batch,
        "batch_id": batch_id,
        "group_count": len(normalized_groups),
        "unknown_count": 0,
        "ignored_count": len(available_trigger_ids - used_trigger_ids),
        "message": f"Self grouping batch #{batch_id} created.",
    }


def add_manual_group_to_grouping_batch(
    db: Session,
    *,
    batch_id: int,
    entry_trigger_ids: list[Any],
    exit_trigger_ids: list[Any],
    total_customer: int = 1,
) -> dict[str, Any]:
    # For pairing an "Ungrouped Trigger" the model left in open_entries/unknown
    # by hand from the dashboard, without redoing the AI pass over the whole
    # batch (which would touch every other already-grouped trigger too).
    batch = repositories.get_grouping_batch(db, batch_id)
    grouping_summary = batch.get("result_payload")
    if not isinstance(grouping_summary, Mapping):
        raise ValueError(f"Grouping batch {batch_id} does not have a result payload yet.")
    grouping_summary = dict(grouping_summary)

    entry_ids = _group_trigger_id_list(entry_trigger_ids)
    exit_ids = [trigger_id for trigger_id in _group_trigger_id_list(exit_trigger_ids) if trigger_id not in entry_ids]
    if len(entry_ids) != 1:
        raise ValueError("A manual group must have exactly one entry trigger.")

    open_entries = _group_trigger_id_list(grouping_summary.get("open_entries"))
    unknown = _group_trigger_id_list(grouping_summary.get("unknown"))
    requested_ids = set(entry_ids) | set(exit_ids)
    # Checked live against filter_grouping_item rather than requiring
    # membership in THIS batch's own stored open_entries/unknown - a trigger
    # from the carry-forward window just before this batch's period can be
    # genuinely ungrouped (never made it into any batch's summary at all,
    # e.g. its frames weren't ready when that batch was built) while still
    # being a legitimate candidate to manually pair here.
    already_grouped = repositories.list_grouped_trigger_ids(db, sorted(requested_ids))
    if already_grouped:
        raise ValueError(f"Trigger(s) {sorted(already_grouped)} are already part of another group.")

    existing_frame_payloads = {
        int(item["trigger_id"]): item.get("frame_payload")
        for item in repositories.list_grouping_items(db, batch_id)
        if item.get("trigger_id") is not None
    }
    for trigger_id in requested_ids:
        if existing_frame_payloads.get(trigger_id) is not None:
            continue
        # Not part of this batch yet (e.g. a carry-forward trigger pulled in
        # from before its own window) - fetch its frames directly instead of
        # relying on a grouping_item row that was never created for it here.
        frame_assets = repositories.list_trigger_frame_assets(db, limit=1, trigger_id=trigger_id)
        if frame_assets:
            existing_frame_payloads[trigger_id] = {
                "frames": _first_trigger_frame_payload(_frame_urls_from_trigger_frame_asset(frame_assets[0]))
            }

    group_key = f"manual_{uuid4().hex[:8]}"
    group = {
        "group_id": group_key,
        "entry": entry_ids,
        "exit": exit_ids,
        "score": 1.0,
        "reason": "manually_grouped_by_user",
        "source": "manual_add",
        "total_customer": max(1, int(total_customer)),
    }
    for role, trigger_ids in (("entry", entry_ids), ("exit", exit_ids)):
        for trigger_id in trigger_ids:
            repositories.upsert_grouping_item(
                db,
                batch_id=batch_id,
                trigger_id=trigger_id,
                video_asset_id=None,
                group_key=group_key,
                role=role,
                status="grouped",
                score=1.0,
                frame_payload=existing_frame_payloads.get(trigger_id),
                result_payload=group,
            )

    grouping_summary["groups"] = [*(grouping_summary.get("groups") or []), group]
    grouping_summary["open_entries"] = [trigger_id for trigger_id in open_entries if trigger_id not in requested_ids]
    grouping_summary["unknown"] = [trigger_id for trigger_id in unknown if trigger_id not in requested_ids]
    for category in ("issues", "frame_retrieval_issue_trigger_ids"):
        grouping_summary[category] = [trigger_id for trigger_id in _group_trigger_id_list(grouping_summary.get(category)) if trigger_id not in requested_ids]
    updated_batch = repositories.update_grouping_batch(db, batch_id, {"result_payload": grouping_summary})

    # If this batch has never been confidence-analyzed at all yet, leave the
    # new group alone - the periodic worker will pick up the WHOLE batch
    # (including this group) on its one and only pass. But that pass only
    # ever runs once (it's gated on "this batch has zero confidence results
    # so far"), so if the batch already went through it, this group would
    # otherwise sit unscored forever. Score just this one group directly in
    # that case, under the same lock retry uses, so it can't race an
    # in-flight full-batch run.
    confidence_result: dict[str, Any] | None = None
    confidence_skipped_reason: str | None = None
    location_id = int(batch.get("location_id") or 0)
    if location_id <= 0:
        confidence_skipped_reason = "missing_location_id"
    elif repositories.count_filter_confidence_results(db, batch_id=batch_id) == 0:
        confidence_skipped_reason = "batch_not_yet_confidence_analyzed"
    else:
        lock_conn = _try_acquire_theft_confidence_lock(batch_id, wait_seconds=5)
        if lock_conn is None:
            confidence_skipped_reason = "theft_confidence_batch_already_running"
        else:
            try:
                factor_settings = _load_filter_factor_settings(db, location_id)
                confidence_result = score_confidence_for_single_group(
                    db,
                    batch_id=batch_id,
                    location_id=location_id,
                    group=group,
                    group_index=len(grouping_summary["groups"]),
                    factor_settings=factor_settings,
                    created_session_ids=set(),
                    queued_video_asset_ids=set(),
                )
            except Exception:
                logger.exception(
                    "Could not score theft-confidence for manual group batch_id=%s group_key=%s",
                    batch_id,
                    group_key,
                )
                confidence_skipped_reason = "confidence_scoring_failed"
            finally:
                _release_theft_confidence_lock(lock_conn, batch_id)

    return {
        "ok": True,
        "batch_id": batch_id,
        "batch": updated_batch,
        "group": group,
        "confidence_result": confidence_result,
        "confidence_skipped_reason": confidence_skipped_reason,
    }


def list_ungrouped_candidate_trigger_ids_before_batch_window(db: Session, *, batch_id: int) -> list[int]:
    # Triggers just before this batch's own window that are still ungrouped -
    # not necessarily because grouping looked at them and gave up (they might
    # not be in this batch's open_entries/unknown at all, e.g. their frames
    # weren't ready when this batch was built) - so the manual-group panel can
    # offer them as candidates too, not just what this batch's own AI pass
    # happened to record.
    batch = repositories.get_grouping_batch(db, batch_id)
    location_id = int(batch.get("location_id") or 0)
    window_start = _coerce_datetime_value(batch.get("window_start"))
    if location_id <= 0 or window_start is None:
        return []
    carry_forward_start = window_start - timedelta(
        minutes=max(0, int(settings.grouping_carry_forward_buffer_minutes))
    )
    return repositories.list_ungrouped_trigger_ids_in_window(
        db,
        location_id=location_id,
        window_start=carry_forward_start,
        window_end=window_start,
    )


def score_confidence_for_existing_group(db: Session, *, batch_id: int, group_key: str) -> dict[str, Any]:
    # For a group that's grouped but never got scored - most commonly a
    # manually-added group created after this batch's one-and-only automatic
    # confidence pass already ran (so nothing will ever come back for it on
    # its own; see add_manual_group_to_grouping_batch's
    # batch_not_yet_confidence_analyzed/confidence_skipped_reason logic).
    # Works for any group_key though, not just manual ones.
    batch = repositories.get_grouping_batch(db, batch_id)
    grouping_summary = batch.get("result_payload")
    if not isinstance(grouping_summary, Mapping):
        raise ValueError(f"Grouping batch {batch_id} does not have a result payload yet.")
    groups = grouping_summary.get("groups") or []
    if not isinstance(groups, list):
        groups = []
    group = next(
        (item for item in groups if isinstance(item, Mapping) and str(item.get("group_id") or "") == str(group_key)),
        None,
    )
    if group is None:
        raise ValueError(f"Group {group_key!r} was not found in grouping batch {batch_id}.")
    location_id = int(batch.get("location_id") or 0)
    if location_id <= 0:
        raise ValueError(f"Grouping batch {batch_id} does not have a location_id.")

    lock_conn = _try_acquire_theft_confidence_lock(batch_id, wait_seconds=5)
    if lock_conn is None:
        raise ValueError(
            f"Theft-confidence analysis is currently running for grouping batch {batch_id} - try again shortly."
        )
    try:
        factor_settings = _load_filter_factor_settings(db, location_id)
        return score_confidence_for_single_group(
            db,
            batch_id=batch_id,
            location_id=location_id,
            group=group,
            group_index=len(groups),
            factor_settings=factor_settings,
            created_session_ids=set(),
            queued_video_asset_ids=set(),
        )
    finally:
        _release_theft_confidence_lock(lock_conn, batch_id)


def delete_confidence_result_and_ungroup(db: Session, confidence_result_id: int) -> dict[str, Any]:
    # Deleting only the filter_confidence_result row left the group itself
    # (its filter_grouping_item rows, and the entry in the batch's own
    # result_payload.groups) untouched - the group would just come right
    # back the next time anything looked, e.g. it would immediately reappear
    # under "Groups Awaiting Confidence Analysis" since it's still grouped,
    # just unscored again. Delete actually means "undo this pairing": drop
    # the grouping_item rows for this group, remove it from
    # result_payload.groups, and put its trigger ids back into "unknown" so
    # they're available to re-pair (manually or automatically) instead of
    # vanishing.
    result_row = repositories.get_filter_confidence_result(db, confidence_result_id)
    if result_row is None:
        raise ValueError(f"Confidence result {confidence_result_id} was not found.")
    batch_id = int(result_row["batch_id"])
    group_key = str(result_row.get("group_key") or "")

    ungrouped_trigger_ids: list[int] = []
    batch = repositories.get_grouping_batch(db, batch_id)
    grouping_summary = batch.get("result_payload")
    if isinstance(grouping_summary, Mapping) and group_key:
        grouping_summary = dict(grouping_summary)
        groups = grouping_summary.get("groups")
        if isinstance(groups, list):
            remaining_groups: list[Any] = []
            for group in groups:
                if isinstance(group, Mapping) and str(group.get("group_id") or "") == group_key:
                    ungrouped_trigger_ids = _group_trigger_id_list(group.get("entry")) + _group_trigger_id_list(
                        group.get("exit")
                    )
                    continue
                remaining_groups.append(group)
            if ungrouped_trigger_ids:
                grouping_summary["groups"] = remaining_groups
                still_used = {value for remaining in remaining_groups if isinstance(remaining, Mapping)
                              for role in ("entry", "exit") for value in _group_trigger_id_list(remaining.get(role))}
                ungrouped_trigger_ids = [value for value in ungrouped_trigger_ids if value not in still_used]
                unknown = _group_trigger_id_list(grouping_summary.get("unknown"))
                for trigger_id in ungrouped_trigger_ids:
                    if trigger_id not in unknown:
                        unknown.append(trigger_id)
                grouping_summary["unknown"] = unknown
                repositories.update_grouping_batch(db, batch_id, {"result_payload": grouping_summary})

    if group_key:
        repositories.delete_grouping_items_for_group(db, batch_id=batch_id, group_key=group_key)
    repositories.delete_filter_confidence_result(db, confidence_result_id)
    return {
        "ok": True,
        "confidence_result_id": confidence_result_id,
        "batch_id": batch_id,
        "group_key": group_key,
        "ungrouped_trigger_ids": sorted(set(ungrouped_trigger_ids)),
    }


def build_grouping_analysis_job_from_batch(db: Session, batch_id: int) -> GroupingAnalysisQueued:
    batch = repositories.get_grouping_batch(db, batch_id)
    items = repositories.list_grouping_items(db, batch_id)
    items = list({int(item["trigger_id"]): item for item in items}.values())
    triggers_payload: list[dict[str, Any]] = []
    for item in items:
        trigger = repositories.get_trigger(db, int(item["trigger_id"]))
        frame_payload = item.get("frame_payload") if isinstance(item.get("frame_payload"), Mapping) else {}
        triggers_payload.append(
            {
                "trigger_id": int(item["trigger_id"]),
                "video_asset_id": int(item["video_asset_id"]) if item.get("video_asset_id") is not None else None,
                "phone_entry_id": trigger.get("phone_entry_id"),
                "credit_card_entry_id": trigger.get("credit_card_entry_id"),
                "entry_source_type": trigger.get("entry_source_type"),
                "trigger_time": trigger.get("trigger_time").isoformat() if hasattr(trigger.get("trigger_time"), "isoformat") else trigger.get("trigger_time"),
                "frames": _first_trigger_frame_payload(list(frame_payload.get("frames") or [])),
            }
        )
    manifest_payload = {
        "batch_id": int(batch["id"]),
        "location_id": int(batch["location_id"]),
        "period_code": batch.get("period_code"),
        "window_start": batch.get("window_start").isoformat() if hasattr(batch.get("window_start"), "isoformat") else batch.get("window_start"),
        "window_end": batch.get("window_end").isoformat() if hasattr(batch.get("window_end"), "isoformat") else batch.get("window_end"),
        "min_score": 0.74,
        "min_consecutive_matches": 3,
        "triggers": triggers_payload,
    }
    manifest_path = (
        tmp_media_root()
        / "grouping"
        / f"location_{int(batch['location_id'])}"
        / f"batch_{int(batch['id'])}"
        / "grouping_manifest.json"
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, default=str))
    manifest_object_key, manifest_url = _upload_runner_input_file(
        manifest_path,
        kind="grouping_manifest",
        location_id=int(batch["location_id"]),
        session_id=None,
        trigger_id=None,
        section="entrance",
    )
    repositories.update_grouping_batch(
        db,
        int(batch["id"]),
        {
            "manifest_object_key": manifest_object_key,
            "manifest_url": manifest_url,
        },
    )
    return GroupingAnalysisQueued(
        batch_id=int(batch["id"]),
        location_id=int(batch["location_id"]),
        period_code=str(batch.get("period_code") or "period"),
        window_start=_coerce_datetime_value(batch.get("window_start")) or datetime.now(),
        window_end=_coerce_datetime_value(batch.get("window_end")) or datetime.now(),
        manifest_url=manifest_url,
        manifest_object_key=manifest_object_key,
        model_name=None,
    )


def _select_verification_frames(trigger: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    # Prefer the 1-2 frames grouping_adjacent already flagged as this trigger's
    # clearest (see the "verification_selected" stamp applied right after
    # _run_grouping_adjacent_pass runs) - re-checking a match doesn't need
    # every frame the first pass looked at, just enough to confirm or refute
    # it. Falls back to every frame when nothing was flagged (a trigger that
    # never went through adjacent has no such stamp at all).
    frames = [frame for frame in (trigger.get("frames") or []) if isinstance(frame, Mapping)]
    selected = [frame for frame in frames if frame.get("verification_selected")]
    return selected or frames


# A verified match needs at least this much confidence-of-a-match to be
# accepted; anything below (or a missing/failed call, handled separately as
# fail-open) gets rejected. Deliberately stricter than the old effective 0.5
# bar, now that this is a single, unambiguous "how likely is this a match"
# score instead of a same_person flag plus a confidence-in-that-flag number.
_VERIFICATION_MATCH_CONFIDENCE_THRESHOLD = 0.8


def _coerce_verification_confidence(value: Any) -> float | None:
    # Verification now reports a single confidence-of-a-match number (0 to 1)
    # instead of a separate same_person flag - the caller's own threshold
    # decides accept/reject from this one value. None (missing/malformed,
    # not a real 0.0) is kept distinct from an actual low score so callers can
    # fail open on a broken/empty response instead of treating it as "confirmed
    # not a match".
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    return None


def _verify_gemini_grouping_match(
    db: Session,
    script_run_id: int,
    *,
    entry_trigger: Mapping[str, Any],
    exit_triggers: list[Mapping[str, Any]],
    model_name: str,
    resize_scale: float | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Independently re-check a single proposed entry/exit pairing with a small,
    focused Gemini call that only sees that one pair's own images. A group's
    first-pass "reason" text can sound confident while being ungrounded in the
    actual images (seen in practice at confidence 1.0), so this asks a second,
    narrower question instead of trusting the first pass's self-reported score.
    Returns (verification_result, call_meta) - call_meta is None when no call
    was actually made (missing images) or it failed; callers should fold a
    non-None meta into their own cost/diagnostics log, since the cost is
    already charged to script_run_id here either way.
    """
    entry_image_urls: list[str] = []
    for frame in _select_verification_frames(entry_trigger):
        image_url = str(frame.get("image_url") or "").strip()
        if image_url and image_url not in entry_image_urls:
            entry_image_urls.append(image_url)

    exit_image_urls: list[str] = []
    for exit_trigger in exit_triggers:
        for frame in _select_verification_frames(exit_trigger):
            image_url = str(frame.get("image_url") or "").strip()
            if image_url and image_url not in entry_image_urls and image_url not in exit_image_urls:
                exit_image_urls.append(image_url)

    if not entry_image_urls or not exit_image_urls:
        return {
            "confidence": None,
            "error": "Missing entry or exit images for verification.",
        }, None

    image_urls = entry_image_urls + exit_image_urls
    prompt = (
        "You are independently double-checking one proposed customer match from a retail door trigger grouping "
        f"system. Image set A (image numbers 1 to {len(entry_image_urls)}) shows a person at the store entrance for "
        f"a trigger already labeled as an entry. Image set B (image numbers {len(entry_image_urls) + 1} to "
        f"{len(image_urls)}) shows a person at the store entrance for a trigger already labeled as that same "
        "person's exit. "
        "Decide, based only on what is visibly present in these specific images, how confident you are that set A "
        "and set B show the same physical person. Compare clothing color and pattern, pants/skirt, shoes, hair, "
        "body build and height, and any bags or items carried. Do not assume they match just because they were "
        "already paired for you - actively look for anything that would prove they are different people, such as a "
        "different clothing color, a different build, or a different number of people present. "
        "Do not explain your reasoning - answer with just the field below. "
        "confidence (0 to 1) is how confident you are that they are the SAME physical person - 1.0 means certain "
        "they match, 0.0 means certain they do not match, 0.5 means genuinely unsure. "
        "Return strict JSON only with schema: "
        '{"confidence":number}.'
    )
    try:
        result, meta = _call_grouping_vision(
            db,
            prompt=prompt,
            image_urls=image_urls,
            gemini_model_name=model_name,
            gemini_resize_scale=resize_scale,
            script_run_id=script_run_id,
        )
        _record_grouping_cost(db, script_run_id, meta)
    except Exception as exc:
        return {
            "confidence": None,
            "error": str(exc),
        }, None

    return {
        "confidence": _coerce_verification_confidence(result.get("confidence")),
        "error": None,
    }, meta


def _verify_jev_direct_grouping_matches_batch(
    db: Session, parent_script_run_id: int, *, match_candidates: list[dict[str, Any]],
    batch_id: int | None = None, location_id: int | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any] | None]:
    if not match_candidates:
        return {}, None
    run_id = repositories.create_script_run_started(
        db, session_id=None, trigger_id=None, script_name="grouping",
        model_name="openrouter-jev-1.14_grouping_verification", command=SCRIPT_RUN_COMMAND_REDACTED,
        runner_payload={"stage": "direct_verification", "parent_script_run_id": parent_script_run_id,
                        "batch_id": batch_id, "location_id": location_id,
                        "matches": [{"match_number": item["match_number"],
                                     "entry_trigger_id": item["entry"]["trigger_id"],
                                     "exit_trigger_ids": [trigger["trigger_id"] for trigger in item["exit_triggers"]]}
                                    for item in match_candidates]},
    )
    try:
        results, meta = jev_pipeline.verify_direct_matches(db, run_id, match_candidates)
    except Exception as exc:
        repositories.finish_script_run(
            db, run_id, status="failed", stderr_log=str(exc),
            stdout_log=repositories.merge_script_run_stdout_fields(db, run_id, {"error": str(exc)}),
        )
        return {int(item["match_number"]): {"confidence": None, "error": str(exc),
                "script_run_id": run_id} for item in match_candidates}, None
    for result in results.values():
        result["script_run_id"] = run_id
    repositories.finish_script_run(
        db, run_id, status="success", stderr_log="",
        stdout_log=repositories.merge_script_run_stdout_fields(db, run_id, {"results": results}),
    )
    return results, meta


def _verify_gemini_grouping_matches_batch(
    db: Session,
    script_run_id: int,
    *,
    match_candidates: list[dict[str, Any]],
    model_name: str,
    resize_scale: float | None,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any] | None]:
    """Batched sibling of _verify_gemini_grouping_match: independently
    re-checks several already-proposed entry/exit pairings in ONE call instead
    of one call per pairing, the same way _verify_entry_groups_against_candidates_batch
    already batches adjacent's checks. Each match_candidate is
    {"match_number": int, "entry": Mapping, "exit_triggers": list[Mapping]}.
    Returns (match_number -> verification result, meta) - meta is None when no
    call was actually made (nothing had usable images) or it failed; callers
    should fold a non-None meta into their own cost/diagnostics log, since the
    cost is already charged to script_run_id here either way.
    """
    image_urls: list[str] = []
    match_blocks: list[dict[str, Any]] = []

    def _add_frames(trigger: Mapping[str, Any]) -> list[str]:
        urls: list[str] = []
        for frame in _select_verification_frames(trigger):
            image_url = str(frame.get("image_url") or "").strip()
            if not image_url:
                continue
            if image_url not in image_urls:
                image_urls.append(image_url)
            if image_url not in urls:
                urls.append(image_url)
        return urls

    for match_candidate in match_candidates:
        match_number = int(match_candidate["match_number"])
        entry_trigger = match_candidate["entry"]
        exit_triggers = match_candidate["exit_triggers"]

        entry_urls = _add_frames(entry_trigger)
        exit_urls: list[str] = []
        for exit_trigger in exit_triggers:
            for url in _add_frames(exit_trigger):
                if url not in entry_urls and url not in exit_urls:
                    exit_urls.append(url)
        if not entry_urls or not exit_urls:
            continue
        match_blocks.append(
            {
                "match_number": match_number,
                "entry_image_numbers": [image_urls.index(url) + 1 for url in entry_urls],
                "exit_image_numbers": [image_urls.index(url) + 1 for url in exit_urls],
            }
        )

    if not match_blocks:
        return {}, None

    prompt = (
        "You are independently double-checking several completely unrelated proposed customer matches from a "
        "retail door trigger grouping system, in one request. Never compare one match's images against a different "
        f"match's images. Matches: {json.dumps(match_blocks)}. "
        "For each match, image_entry_image_numbers shows a person at the store entrance for a trigger already "
        "labeled as an entry, and exit_image_numbers shows a person at the store entrance for a trigger already "
        "labeled as that same person's exit. Decide, based only on what is visibly present in these specific "
        "images, how confident you are that the entry and exit images for that match show the same physical person. "
        "Compare clothing color and pattern, pants/skirt, shoes, hair, body build and height, and any bags or items "
        "carried. Do not assume they match just because they were already paired for you - actively look for "
        "anything that would prove they are different people, such as a different clothing color, a different "
        "build, or a different number of people present. Do not explain your reasoning - answer with just the "
        "fields below. "
        "confidence (0 to 1) is how confident you are that a match's entry and exit are the SAME physical person - "
        "1.0 means certain they match, 0.0 means certain they do not match, 0.5 means genuinely unsure. "
        "Return strict JSON only with schema: "
        '{"results":[{"match_number":integer,"confidence":number}]}. Include exactly one '
        "result per match listed above, using its match_number."
    )
    try:
        result, meta = _call_grouping_vision(
            db,
            prompt=prompt,
            image_urls=image_urls,
            gemini_model_name=model_name,
            gemini_resize_scale=resize_scale,
            script_run_id=script_run_id,
        )
        _record_grouping_cost(db, script_run_id, meta)
    except Exception:
        return {}, None

    raw_results = result.get("results") if isinstance(result.get("results"), list) else []
    results_by_match: dict[int, dict[str, Any]] = {}
    for entry in raw_results:
        if not isinstance(entry, Mapping) or entry.get("match_number") is None:
            continue
        try:
            match_number = int(entry["match_number"])
        except (TypeError, ValueError):
            continue
        results_by_match[match_number] = {
            "confidence": _coerce_verification_confidence(entry.get("confidence")),
            "error": None,
        }
    return results_by_match, meta


_CUSTOMER_GROUP_TYPES = {"solo", "couple", "family", "friends"}


def _persist_trigger_unique_customer_counts(db: Session, result: Mapping[str, Any], *, source: str) -> None:
    # Shared by adjacent/direct/repair's parsing - each asks the model for a
    # "trigger_customer_counts" array (same shape) and persists every entry
    # unconditionally (confidence included) so a low-confidence estimate is
    # still visible for debugging, not silently dropped. Whether a later
    # feature trusts a given count enough to act on it is a decision for
    # whatever reads this data, not for this write path.
    raw_counts = result.get("trigger_customer_counts") if isinstance(result.get("trigger_customer_counts"), list) else []
    for entry in raw_counts:
        if not isinstance(entry, Mapping) or entry.get("trigger_id") is None:
            continue
        try:
            trigger_id = int(entry["trigger_id"])
            count = int(entry.get("unique_customer_count") or 0)
        except (TypeError, ValueError):
            continue
        if count <= 0:
            continue
        confidence = _coerce_number(entry.get("confidence"), 0.0)
        group_type = str(entry.get("customer_group_type") or "").strip().lower() or None
        if group_type not in _CUSTOMER_GROUP_TYPES:
            group_type = None
        raw_age_brackets = entry.get("age_brackets")
        age_brackets = (
            [str(bracket).strip() for bracket in raw_age_brackets if str(bracket).strip()]
            if isinstance(raw_age_brackets, list)
            else None
        )
        try:
            repositories.set_trigger_unique_customer_count(
                db,
                trigger_id,
                count=count,
                confidence=confidence,
                source=source,
                group_type=group_type,
                age_brackets=age_brackets,
            )
        except Exception:
            logger.exception(
                "Could not persist unique_customer_count for trigger_id=%s source=%s", trigger_id, source
            )


_VALID_APPEARANCE_DIRECTIONS = {"entry", "exit", "unclear"}


_APPEARANCE_ATTRIBUTE_STRING_KEYS = (
    "top_color",
    "top_type",
    "bottom_color",
    "bottom_type",
    "footwear_color",
    "footwear_type",
)


def _normalize_appearance_attributes(raw: Any) -> dict[str, Any] | None:
    # Deliberately excludes gender - noticed to be wrong often enough that
    # using it as a hard pre-filter risks wrongly rejecting a real match.
    # Values are lowercased/trimmed so grouping_text's pre-filter can compare
    # them with a plain string equality check instead of fuzzy matching.
    if not isinstance(raw, Mapping):
        return None
    attributes: dict[str, Any] = {}
    for key in _APPEARANCE_ATTRIBUTE_STRING_KEYS:
        value = str(raw.get(key) or "").strip().lower()
        if value and value not in {"unknown", "n/a", "none", "unclear"}:
            attributes[key] = value
    features = raw.get("distinguishing_features")
    if isinstance(features, list):
        normalized_features = [str(item).strip().lower() for item in features if str(item or "").strip()]
        if normalized_features:
            attributes["distinguishing_features"] = normalized_features
    return attributes or None


def _persist_trigger_appearances(db: Session, result: Mapping[str, Any], *, source: str) -> None:
    # Mirrors _persist_trigger_unique_customer_counts above - each stage asks
    # for a "trigger_appearances" array (same shape) and persists every entry
    # unconditionally, per-trigger, so it survives past this one batch/chunk's
    # lifecycle and can be reused as a matching aid by a later chunk, a later
    # repair pass, or even a completely different batch.
    raw_appearances = result.get("trigger_appearances") if isinstance(result.get("trigger_appearances"), list) else []
    for entry in raw_appearances:
        if not isinstance(entry, Mapping) or entry.get("trigger_id") is None:
            continue
        description = str(entry.get("description") or "").strip()
        if not description:
            continue
        try:
            trigger_id = int(entry["trigger_id"])
        except (TypeError, ValueError):
            continue
        direction = str(entry.get("direction") or "").strip().lower()
        if direction not in _VALID_APPEARANCE_DIRECTIONS:
            direction = None
        attributes = _normalize_appearance_attributes(entry.get("attributes"))
        try:
            repositories.set_trigger_appearance(
                db,
                trigger_id,
                description=description[:255],
                direction=direction,
                source=source,
                attributes=attributes,
            )
        except Exception:
            logger.exception("Could not persist appearance for trigger_id=%s source=%s", trigger_id, source)


def _verify_entry_groups_against_candidates_batch(
    db: Session,
    script_run_id: int,
    *,
    entry_groups: list[dict[str, Any]],
    model_name: str,
    resize_scale: float | None,
    adjacent_provider: str | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[int, list[bool]], dict[int, list[bool]], dict[str, Any] | None]:
    """Check several independent confirmed entries, each against its own small
    set of nearby candidate exits, in ONE combined call - rather than one call
    per entry. Each entry_group is {"group_number": int, "entry": Mapping,
    "candidates": list[Mapping]}. Also asks the model to flag, per image,
    whether a person is visible at all, and which 1-2 images per trigger are
    its clearest - both byproducts of this same call rather than separate
    dedicated passes. Returns (group_number -> match result, trigger_id ->
    per-frame has-person list, trigger_id -> per-frame best-for-verification
    list, meta) - the two per-frame lists are in the same order as that
    trigger's own "frames" list. A trigger with every frame false has nothing
    usable at all; one with some false and some true can still be used with
    just the true frames kept. The best-for-verification list lets a later,
    separate re-check reuse a cheap 1-2 frame subset instead of resending every
    frame.
    """
    if (adjacent_provider or _current_jev_stage_provider(db, "adjacent")) == "jev":
        return jev_pipeline.verify_adjacent(db, script_run_id, entry_groups)

    image_urls: list[str] = []
    image_numbers_by_trigger: dict[int, list[int]] = {}
    group_blocks: list[dict[str, Any]] = []

    def _add_frames(trigger: Mapping[str, Any]) -> int:
        start = len(image_urls) + 1
        trigger_id = int(trigger["trigger_id"])
        numbers = image_numbers_by_trigger.setdefault(trigger_id, [])
        for frame in trigger.get("frames") or []:
            if not isinstance(frame, Mapping):
                continue
            image_url = str(frame.get("image_url") or "").strip()
            if not image_url:
                continue
            if image_url in image_urls:
                image_number = image_urls.index(image_url) + 1
            else:
                image_urls.append(image_url)
                image_number = len(image_urls)
            numbers.append(image_number)
        return start

    for entry_group in entry_groups:
        group_number = int(entry_group["group_number"])
        entry_trigger = entry_group["entry"]
        candidate_triggers = entry_group["candidates"]

        entry_start = _add_frames(entry_trigger)
        if len(image_urls) < entry_start:
            continue
        entry_end = len(image_urls)

        candidate_blocks: list[dict[str, Any]] = []
        for candidate in candidate_triggers:
            candidate_start = _add_frames(candidate)
            if len(image_urls) < candidate_start:
                continue
            candidate_blocks.append(
                {
                    "candidate_number": len(candidate_blocks) + 1,
                    "trigger_id": int(candidate["trigger_id"]),
                    "image_numbers": f"{candidate_start} to {len(image_urls)}",
                }
            )
        if not candidate_blocks:
            continue

        group_blocks.append(
            {
                "group_number": group_number,
                "entry_trigger_id": int(entry_trigger["trigger_id"]),
                "entry_image_numbers": f"{entry_start} to {entry_end}",
                "candidates": candidate_blocks,
            }
        )

    if not group_blocks:
        return {}, {}, {}, None

    prompt = (
        "You are checking several completely independent confirmed store entries in one request, each against its "
        "own small set of nearby candidate exit triggers. Groups are unrelated to each other - never compare a "
        "group's entry or candidates against another group's images. "
        f"Groups: {json.dumps(group_blocks)}. "
        "For each group: first describe the entry customer's own appearance from their entry images alone - "
        "clothing, build, hair, and carried items - in 15 words or fewer; this is that entry trigger's "
        "customer_description. Then, for each of that group's candidates, describe that candidate trigger's own "
        "customer the same way (15 words or fewer, its own customer_description). "
        "Multi-person rule: a candidate's images may show MORE THAN ONE person - never assume there is only one. "
        "If more than one person is visible in a candidate's images, check the entry customer against EACH person "
        "shown, individually, not just whichever one looks most prominent or central. It counts as a match if ANY "
        "ONE of the people in that candidate's images is the same physical person as the entry customer, even if "
        "that person is not the one you would otherwise describe as the main subject of those images. "
        "Give a similarity score from 0 (definitely a different person) to 1 (definitely the same physical person) "
        "for every candidate, based only on clothing, build, hair, and carried items visibly present - always give "
        "this score, even when you conclude it is not a match. At most one candidate per group can be correct - "
        "candidates are different, unrelated triggers, not multiple views of the same event. If no candidate's "
        "similarity score is high enough to be confident, or you are not confident, say so for that group (return "
        "matched_candidate as null) rather than guessing. "
        "Separately, for every numbered image across all groups (1 to "
        f"{len(image_urls)}), also note whether a person is visibly present in that specific image at all - not "
        "just an empty scene, doorway, vehicle, or object. "
        "Also, within each trigger's own images only (never compare across different triggers for this), mark at "
        "most 2 of that trigger's images as best_for_verification=1 - whichever show the person's face/clothing "
        "most clearly with the least blur or occlusion. Every image with has_person=0 must be best_for_verification=0, "
        "and every other image for that trigger not among your top 2 clearest must also be best_for_verification=0. "
        "Carry observation rule: for every group, whether or not it matched, describe what the entry customer visibly "
        "carries in the entry image set, and - only if matched_candidate is not null - what they visibly carry in that "
        "matched candidate's images. Count bags, plastic bags, woven/reusable bags, backpacks, boxes, cartons, bottles, "
        "and loose items only when visibly held, worn, or moving with the person. Record color, type, approximate size, "
        "count, and confidence. Use 0 count when the customer appears empty-handed. If matched_candidate is null, still "
        "return entry_carry from the entry images, and leave exit_carry empty. "
        "Appearance field rule: for every trigger listed above (both entries and candidates), also give a SHORT, "
        "reusable description of its own customer's appearance - clothing top, clothing bottom, footwear, and any "
        "carried item, in one phrase under 15 words, using only concrete, distinguishing visual details, never "
        "vague filler like 'a person'. This is the same customer_description used for the similarity check above - "
        "report it here too so it is saved for later reuse. Also state whether that trigger is this group's entry "
        "or one of its candidates (direction: 'entry' or 'exit'). "
        "Structured attributes rule: for that same trigger, ALSO break its appearance down into separate fields - "
        "top_color, top_type (e.g. t-shirt, tank top, blouse, jacket), bottom_color, bottom_type (e.g. shorts, "
        "jeans, skirt, pants), footwear_color, footwear_type (e.g. sneakers, sandals, slides, boots), and "
        "distinguishing_features (a short list of visible items like glasses, cap, backpack, beard - not clothing "
        "already covered above). Use a single lowercase word or short phrase per field, and omit a field entirely "
        "if it is not clearly visible rather than guessing. Do NOT include gender or age in these attributes. "
        "Keep reason and each description under 15 words, and summary/carry_change_summary under 20 words each - "
        "short, specific, no filler. "
        "Return strict JSON only with schema: "
        '{"results":[{"group_number":integer,"matched_candidate":integer or null,"confidence":number,"reason":string,'
        '"entry_carry":{"bag_count":integer,"item_count":integer,"items":[{"type":string,"color":string,"size":string,"count":integer,"confidence":number}],"summary":string},'
        '"exit_carry":{"bag_count":integer,"item_count":integer,"items":[{"type":string,"color":string,"size":string,"count":integer,"confidence":number}],"summary":string},'
        '"carry_change_summary":string}],'
        '"image_presence":[{"image_number":integer,"has_person":0 or 1,"best_for_verification":0 or 1}],'
        '"trigger_appearances":[{"trigger_id":integer,"direction":"entry"|"exit"|"unclear","description":string,'
        '"attributes":{"top_color":string,"top_type":string,"bottom_color":string,"bottom_type":string,'
        '"footwear_color":string,"footwear_type":string,"distinguishing_features":[string]}}]}. '
        "Include exactly one result per group listed above, using its group_number, one image_presence entry "
        "per image number, and one trigger_appearances entry per trigger_id listed above (entries and candidates "
        "both). matched_candidate is the candidate_number of the match within that group, or null if none match. "
        "confidence is the similarity score (0 to 1) for whichever candidate you judged closest, or your "
        "similarity score against the single candidate if only one was given - always populate it, never omit it "
        "just because matched_candidate is null."
    )
    try:
        result, meta = _call_grouping_vision(
            db,
            prompt=prompt,
            image_urls=image_urls,
            gemini_model_name=model_name,
            gemini_resize_scale=resize_scale,
            script_run_id=script_run_id,
        )
        if meta is not None:
            meta["group_blocks"] = group_blocks
        _record_grouping_cost(db, script_run_id, meta)
    except Exception:
        return {}, {}, {}, None

    # unique_customer_count/customer_group_type/age_brackets were dropped
    # from this call's own schema - they never fed any real detection
    # decision (only ever shown on the session detail page), and competing
    # with them for the model's attention in the same call was diluting the
    # instructions that actually matter here (identity matching, carry-item
    # observation, best-for-verification frame selection). Direct's own
    # chunk scan still persists them for whichever triggers it processes.
    # Adjacent never contributed to this before - direct and repair both
    # already reuse whichever earlier stage's trigger_appearances a trigger
    # has (repair's "known appearance" rule explicitly says so), but until
    # now only direct's own chunk scan ever wrote one. Adjacent resolves the
    # easy, high-confidence cases first and in large volume, so this is
    # genuinely new, high-quality appearance data for later stages to reuse.
    _persist_trigger_appearances(db, result, source="adjacent")

    # Fail-open per trigger: only mark a trigger person-absent if the model
    # actually said so for every one of its images we sent - a missing/partial
    # image_presence response must never cause real evidence to be discarded.
    raw_presence = result.get("image_presence") if isinstance(result.get("image_presence"), list) else []
    has_person_by_image: dict[int, bool] = {}
    best_for_verification_by_image: dict[int, bool] = {}
    for entry in raw_presence:
        if not isinstance(entry, Mapping) or entry.get("image_number") is None:
            continue
        try:
            image_number = int(entry["image_number"])
        except (TypeError, ValueError):
            continue
        has_person_by_image[image_number] = bool(entry.get("has_person"))
        best_for_verification_by_image[image_number] = bool(entry.get("best_for_verification"))
    frame_presence_by_trigger: dict[int, list[bool]] = {
        trigger_id: [has_person_by_image.get(image_number, True) for image_number in image_numbers]
        for trigger_id, image_numbers in image_numbers_by_trigger.items()
    }
    # Fail-closed (default False) unlike presence above: if the model never
    # names a "best" image for a trigger, downstream code should fall back to
    # using all of that trigger's (person-showing) frames rather than treating
    # an empty selection as "use none of them".
    best_frames_by_trigger: dict[int, list[bool]] = {
        trigger_id: [best_for_verification_by_image.get(image_number, False) for image_number in image_numbers]
        for trigger_id, image_numbers in image_numbers_by_trigger.items()
    }

    raw_results = result.get("results") if isinstance(result.get("results"), list) else []
    results_by_group: dict[int, dict[str, Any]] = {}
    for entry in raw_results:
        if not isinstance(entry, Mapping) or entry.get("group_number") is None:
            continue
        try:
            group_number = int(entry["group_number"])
        except (TypeError, ValueError):
            continue
        matched_raw = entry.get("matched_candidate")
        matched_candidate = int(matched_raw) if isinstance(matched_raw, (int, float)) and matched_raw is not None else None
        results_by_group[group_number] = {
            "matched_candidate": matched_candidate,
            "confidence": _coerce_number(entry.get("confidence"), 0.0),
            "reason": str(entry.get("reason") or ""),
            "entry_carry": entry.get("entry_carry") if isinstance(entry.get("entry_carry"), Mapping) else None,
            "exit_carry": entry.get("exit_carry") if isinstance(entry.get("exit_carry"), Mapping) else None,
            "carry_change_summary": str(entry.get("carry_change_summary") or ""),
        }
    return results_by_group, frame_presence_by_trigger, best_frames_by_trigger, meta


_GROUPING_ADJACENT_LOOKAHEAD_COUNT = 2
_GROUPING_ADJACENT_LOOKAHEAD_MINUTES = 30
# Raised from 0.5 to match direct/repair's own independent verification bar
# (_VERIFICATION_MATCH_CONFIDENCE_THRESHOLD) - adjacent's one-shot decision
# was accepting a match at a lower bar than the separate verification step
# direct/repair each run on top of their own proposals.
_GROUPING_ADJACENT_MATCH_CONFIDENCE_THRESHOLD = 0.8


def _find_resumable_adjacent_result(
    db: Session, *, batch_id: int, trigger_inputs: list[dict[str, Any]], allow_resume: bool = True
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int] | None:
    """A retried batch re-runs _run_gemini_grouping_for_batch completely from
    scratch by design (no intermediate checkpoint exists elsewhere in that
    function) - but redoing adjacent's own real, billed Gemini/OpenRouter
    calls just to arrive at the exact same answer as last time is pure waste
    when nothing about the batch's trigger set has changed since. Confirmed
    live: a batch whose adjacent stage had already succeeded got it fully
    redone anyway after direct failed and the batch was retried.

    Reuses a prior successful adjacent run's result instead, but ONLY if the
    current trigger set exactly matches what that run was made against -
    anything different (a trigger added/removed via a later carry-forward or
    a manual re-link) falls through to a fresh run instead, which is always
    safe.

    allow_resume=False forces a fresh adjacent run unconditionally - used for
    a deliberate, human-initiated Retry (see _retry_grouping_batch_now_locked)
    as opposed to the worker's own automatic recovery of a force-killed batch
    (force_recover_killed_grouping_batch), which should still transparently
    resume. Confirmed live: someone clicking Retry on a batch expects a real,
    fresh rerun, not a silent reuse of adjacent's old result - this checkpoint
    was only ever meant to cover the automatic case.
    """
    if not allow_resume:
        return None
    prior = repositories.get_latest_successful_grouping_stage_script_run(
        db, batch_id=batch_id, stage_suffix="_adjacent"
    )
    if prior is None:
        return None
    if prior.get("model_name") != _grouping_stage_label(db, "adjacent"):
        return None
    try:
        parsed = json.loads(prior.get("stdout_log") or "")
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    input_trigger_ids = parsed.get("input_trigger_ids")
    matched_groups = parsed.get("matched_groups")
    remaining_trigger_ids = parsed.get("remaining_trigger_ids")
    if (
        not isinstance(input_trigger_ids, list)
        or not isinstance(matched_groups, list)
        or not isinstance(remaining_trigger_ids, list)
    ):
        return None
    current_trigger_ids = sorted(int(item["trigger_id"]) for item in trigger_inputs)
    try:
        if sorted(int(value) for value in input_trigger_ids) != current_trigger_ids:
            return None
    except (TypeError, ValueError):
        return None
    remaining_ids = {int(value) for value in remaining_trigger_ids}
    remaining = [item for item in trigger_inputs if int(item["trigger_id"]) in remaining_ids]
    return remaining, matched_groups, int(prior["id"])


def _plan_grouping_adjacent_checks(trigger_inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sorted_inputs = sorted(
        trigger_inputs, key=lambda item: _coerce_datetime_value(item.get("trigger_time")) or datetime.min
    )
    checks = []
    for entry in sorted_inputs:
        if entry.get("phone_entry_id") is None and entry.get("credit_card_entry_id") is None:
            continue
        entry_time = _coerce_datetime_value(entry.get("trigger_time"))
        if entry_time is None or not entry.get("frames"):
            continue
        candidates = [
            item for item in sorted_inputs
            if item["trigger_id"] != entry["trigger_id"]
            and item.get("frames")
            and item.get("phone_entry_id") is None
            and item.get("credit_card_entry_id") is None
            and (candidate_time := _coerce_datetime_value(item.get("trigger_time"))) is not None
            and entry_time < candidate_time <= entry_time + timedelta(minutes=_GROUPING_ADJACENT_LOOKAHEAD_MINUTES)
        ][:_GROUPING_ADJACENT_LOOKAHEAD_COUNT]
        if candidates:
            checks.append({"entry_id": int(entry["trigger_id"]), "entry": entry, "candidates": candidates})
    return checks


def _run_grouping_adjacent_pass(
    db: Session,
    *,
    batch_id: int,
    location_id: Any,
    trigger_inputs: list[dict[str, Any]],
    model_name: str,
    resize_scale: float | None,
    allow_resume: bool = True,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[str],
    list[dict[str, Any]],
    dict[int, list[bool]],
    dict[int, list[bool]],
    int | None,
]:
    """Before any chunk scanning, try to close out confirmed entries (ones with
    a phone_entry_id or credit_card_entry_id) against just the next few
    chronologically-following triggers. Most real visits are short, and this
    lets the far more reliable single-pair verification call do the matching
    directly instead of relying on a chunk scan across many unrelated people.
    Whatever isn't resolved here still flows into the normal chunk-based pass.
    Also returns per-trigger, per-frame person-presence, a byproduct of these
    same calls (see _verify_entry_groups_against_candidates_batch) covering
    every trigger that appeared in at least one adjacent check, whether or not
    it matched.
    """
    resumed = _find_resumable_adjacent_result(
        db, batch_id=batch_id, trigger_inputs=trigger_inputs, allow_resume=allow_resume
    )
    if resumed is not None:
        remaining, matched_groups, reused_script_run_id = resumed
        logger.warning(
            "Resuming grouping batch_id=%s adjacent stage from prior script_run_id=%s - trigger set "
            "unchanged since then, skipping its real API call(s) entirely",
            batch_id,
            reused_script_run_id,
        )
        return (
            remaining,
            matched_groups,
            [f"Adjacent stage resumed from script_run #{reused_script_run_id} (trigger set unchanged)."],
            [],
            {},
            {},
            reused_script_run_id,
        )

    consumed: set[int] = set()
    groups: list[dict[str, Any]] = []
    notes: list[str] = []
    metas: list[dict[str, Any]] = []
    frame_presence_by_trigger: dict[int, list[bool]] = {}
    best_frames_by_trigger: dict[int, list[bool]] = {}
    next_group_id = 1

    # Build every entry's candidate set up front. Each one gets its own,
    # separate verification call below - packing several unrelated (entry,
    # candidates) checks into one combined call measurably hurt match
    # accuracy (the model conflates people across groups when comparing more
    # than one pairing at once), so this deliberately costs one call per
    # entry rather than batching for fewer, larger calls.
    pending_entry_groups = _plan_grouping_adjacent_checks(trigger_inputs)

    if not pending_entry_groups:
        return trigger_inputs, groups, notes, metas, frame_presence_by_trigger, best_frames_by_trigger, None

    # Give this stage its own script_run instead of folding its calls into the
    # grouping_direct run's cost/activity - it needs to be independently
    # visible and auditable, not silently merged into another stage's row.
    adjacent_provider = _current_jev_stage_provider(db, "adjacent")
    adjacent_script_run_id = _create_gemini_script_run(
        db,
        session_id=None,
        trigger_id=None,
        script_name="grouping",
        model_name=_grouping_stage_label(db, "adjacent", adjacent_provider=adjacent_provider),
        runner_payload={
            "batch_id": batch_id,
            "location_id": location_id,
            "identity_entry_count": len(pending_entry_groups),
        },
    )

    batch: list[dict[str, Any]] = []

    def _flush_batch() -> None:
        nonlocal next_group_id
        if not batch:
            return
        numbered_groups = [
            {"group_number": index + 1, "entry": item["entry"], "candidates": item["candidates"]}
            for index, item in enumerate(batch)
        ]
        try:
            results_by_group, batch_presence, batch_best_frames, meta = _verify_entry_groups_against_candidates_batch(
                db,
                adjacent_script_run_id,
                entry_groups=numbered_groups,
                model_name=model_name,
                resize_scale=resize_scale,
                adjacent_provider=adjacent_provider,
            )
        except Exception as exc:
            repositories.finish_script_run(
                db, adjacent_script_run_id, status="failed",
                stdout_log=repositories.merge_script_run_stdout_fields(db, adjacent_script_run_id, {}),
                stderr_log=str(exc),
            )
            raise
        if meta is not None:
            metas.append(meta)
        frame_presence_by_trigger.update(batch_presence)
        best_frames_by_trigger.update(batch_best_frames)
        for index, item in enumerate(batch):
            group_number = index + 1
            entry_id = item["entry_id"]
            candidates = item["candidates"]
            candidate_trigger_ids = [int(candidate["trigger_id"]) for candidate in candidates]
            result = results_by_group.get(group_number)
            matched_trigger_id: int | None = None
            matched_trigger_ids: list[int] = []
            match_confidence: float | None = None
            match_reason: str | None = None
            if result:
                # The model gives a reason AND a similarity score either way -
                # the prompt schema explicitly asks for both even when
                # matched_candidate is null - so both are captured
                # unconditionally, not only on a confirmed match, otherwise a
                # genuine no-match decision silently lost the model's own
                # explanation and similarity score for it.
                match_reason = str(result.get("reason") or "") or None
                match_confidence = _coerce_number(result.get("confidence"), 0.0)
                selected = result.get("matched_candidates")
                if not isinstance(selected, list):
                    selected = [result["matched_candidate"]] if result.get("matched_candidate") is not None else []
                confidence_accepted = (adjacent_provider == "jev"
                                       or match_confidence >= _GROUPING_ADJACENT_MATCH_CONFIDENCE_THRESHOLD)
                valid = (selected and all(isinstance(value, int) and not isinstance(value, bool)
                                         and 1 <= value <= len(candidates) for value in selected)
                         and len(set(selected)) == len(selected))
                if valid and confidence_accepted and entry_id not in consumed:
                    exit_ids = [int(candidates[value - 1]["trigger_id"]) for value in selected]
                    # Never silently turn "both" into a different single-exit
                    # answer if another entry already owns one of those exits.
                    if not any(value in consumed for value in exit_ids):
                        matched_trigger_ids = exit_ids
                        matched_trigger_id = exit_ids[0]
                        match_reason = match_reason or "Matched by adjacency check."
            # Attached directly onto this entry's own call attempt (see
            # annotate_latest_script_run_call) so the Script Run page can show
            # every candidate this call actually considered and which one (if
            # any) it matched, without anyone having to dig through the raw
            # prompt text or response JSON to reconstruct it.
            try:
                repositories.annotate_latest_script_run_call(
                    db,
                    adjacent_script_run_id,
                    {
                        "entry_trigger_id": entry_id,
                        "candidate_trigger_ids": candidate_trigger_ids,
                        "matched_trigger_id": matched_trigger_id,
                        "matched_trigger_ids": matched_trigger_ids,
                        "match_confidence": match_confidence,
                        "match_reason": match_reason,
                    },
                )
            except Exception:
                logger.exception(
                    "Could not annotate adjacent call with candidate/match info batch_id=%s "
                    "script_run_id=%s entry_id=%s",
                    batch_id,
                    adjacent_script_run_id,
                    entry_id,
                )
            if matched_trigger_id is None:
                continue
            consumed.add(entry_id)
            consumed.update(matched_trigger_ids)
            groups.append(
                {
                    "group_id": next_group_id,
                    "entry": [entry_id],
                    "exit": matched_trigger_ids,
                    "score": match_confidence,
                    "reason": match_reason,
                    "source": "jev_grouping_adjacent" if adjacent_provider == "jev" else "grouping_adjacent",
                    "jev_decision": result.get("jev_decision") if result else None,
                    "verified": True,
                    "verification": {
                        "error": None,
                        "confidence": match_confidence,
                    },
                    "total_customer": 1,
                    "entry_has_identity": True,
                    "entry_carry": result.get("entry_carry") if result else None,
                    "exit_carry": result.get("exit_carry") if result else None,
                    "carry_change_summary": str((result or {}).get("carry_change_summary") or ""),
                }
            )
            next_group_id += 1
            notes.append(
                f"Trigger {entry_id} matched trigger(s) {matched_trigger_ids} via adjacency check "
                f"(confidence {match_confidence:.2f})."
            )

    for index, entry_group in enumerate(pending_entry_groups):
        if entry_group["entry_id"] in consumed:
            continue
        if index > 0:
            # Same spacing as the direct stage's chunk-to-chunk calls (see
            # _GROUPING_VISION_CALL_INTERVAL_SECONDS below) - firing one call
            # per identity entry back-to-back with zero gap is exactly the
            # call-density pattern already suspected of correlating with
            # provider-side throttling/hangs.
            time.sleep(_GROUPING_VISION_CALL_INTERVAL_SECONDS)
        batch = [entry_group]
        _flush_batch()
        # Persisted immediately after each entry, not just once at the end -
        # $.calls already shows every attempt as it happens, but a stage with
        # many identity entries has no way to tell "4 of 12 entries done" from
        # that alone, since a retried entry adds several attempts for the
        # SAME entry. This is a clean, retry-independent progress counter.
        try:
            repositories.merge_script_run_stdout_fields(
                db,
                adjacent_script_run_id,
                {"entries_processed": index + 1, "identity_entry_count": len(pending_entry_groups)},
            )
        except Exception:
            logger.exception(
                "Could not persist adjacent stage progress batch_id=%s script_run_id=%s",
                batch_id,
                adjacent_script_run_id,
            )

    remaining = [item for item in trigger_inputs if int(item["trigger_id"]) not in consumed]
    repositories.finish_script_run(
        db,
        adjacent_script_run_id,
        status="success",
        # Merges into the "calls" already incrementally persisted by
        # _call_vision_with_retry (see append_script_run_call) as each entry
        # was checked - does NOT overwrite them with [_compact_gemini_meta_
        # for_log(meta) for meta in metas], which would lose every attempt
        # except the final successful one per entry.
        stdout_log=repositories.merge_script_run_stdout_fields(
            db,
            adjacent_script_run_id,
            {
                "identity_entry_count": len(pending_entry_groups),
                "matched_groups": groups,
                "remaining_trigger_ids": sorted(int(item["trigger_id"]) for item in remaining),
                # The full input set this run was made against - a later
                # retry compares its own current trigger set against this to
                # decide whether it's safe to reuse this result instead of
                # re-running the real API calls (see
                # _find_resumable_adjacent_result).
                "input_trigger_ids": sorted(int(item["trigger_id"]) for item in trigger_inputs),
            },
        ),
        stderr_log="",
    )
    return remaining, groups, notes, metas, frame_presence_by_trigger, best_frames_by_trigger, adjacent_script_run_id


_GROUPING_TEXT_WINDOW_MINUTES = 15


_APPEARANCE_ATTRIBUTE_MISMATCH_THRESHOLD = 2


def _count_clear_attribute_mismatches(
    entry_attributes: Mapping[str, Any] | None, candidate_attributes: Mapping[str, Any] | None
) -> int:
    """Counts how many structured appearance attributes are present on BOTH
    sides and clearly disagree (exact string inequality - values are already
    lowercased/trimmed at persist time). A single mismatched attribute is
    NOT treated as disqualifying on its own - any one attribute can be
    misjudged, the same reason gender was ruled out as a hard filter - so
    this count only ever feeds a require-MULTIPLE-mismatches filter (see
    _APPEARANCE_ATTRIBUTE_MISMATCH_THRESHOLD), never a single-field reject.
    """
    if not entry_attributes or not candidate_attributes:
        return 0
    mismatches = 0
    for key in _APPEARANCE_ATTRIBUTE_STRING_KEYS:
        entry_value = entry_attributes.get(key)
        candidate_value = candidate_attributes.get(key)
        if entry_value and candidate_value and entry_value != candidate_value:
            mismatches += 1
    return mismatches


def _run_grouping_text_pass(
    db: Session,
    *,
    batch_id: int,
    location_id: Any,
    trigger_inputs: list[dict[str, Any]],
    model_name: str,
    resize_scale: float | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[dict[str, Any]], int | None]:
    """Stage 2, between adjacent and direct: for each identity-bearing
    trigger adjacent couldn't resolve, cheaply propose a candidate exit
    using the text appearance descriptions adjacent already wrote (see
    _persist_trigger_appearances) - no images, no vision call needed for
    this step - then confirm any proposal with a real, focused image
    verification call (_verify_gemini_grouping_match, the same single-pair
    check direct/repair already use) before accepting it. Text similarity is
    only ever a candidate filter, never a final decision on its own.

    Only ever proposes identity-trigger-as-entry pairings, same
    authoritative identity rule as adjacent and direct - a non-identity
    trigger is always the candidate exit side, never the reverse.

    Batched one call per identity trigger, not one call for the whole
    remaining pool: each identity trigger gets its own window starting at
    its own trigger_time (_GROUPING_TEXT_WINDOW_MINUTES long), and only
    candidates inside that window with a trigger_id greater than the
    identity trigger's own (the same chronological-impossibility guard
    grouping_repair already uses for its own pairings) are considered. A
    window with no other trigger in it - or where the entry itself has no
    description yet - is skipped entirely, nothing to compare against.
    """
    sorted_inputs = sorted(
        trigger_inputs, key=lambda item: _coerce_datetime_value(item.get("trigger_time")) or datetime.min
    )
    by_id = {int(item["trigger_id"]): item for item in sorted_inputs}
    identity_trigger_ids = [
        int(item["trigger_id"])
        for item in sorted_inputs
        if item.get("phone_entry_id") is not None or item.get("credit_card_entry_id") is not None
    ]
    if not identity_trigger_ids:
        return trigger_inputs, [], [], [], None

    appearance_by_trigger = repositories.get_trigger_appearances(
        db, [int(item["trigger_id"]) for item in sorted_inputs]
    )

    window = timedelta(minutes=_GROUPING_TEXT_WINDOW_MINUTES)
    consumed: set[int] = set()
    groups: list[dict[str, Any]] = []
    notes: list[str] = []
    metas: list[dict[str, Any]] = []
    next_group_id = 1
    text_script_run_id: int | None = None

    for entry_id in identity_trigger_ids:
        if entry_id in consumed:
            continue
        entry_trigger = by_id[entry_id]
        entry_time = _coerce_datetime_value(entry_trigger.get("trigger_time"))
        entry_description = (appearance_by_trigger.get(entry_id) or {}).get("appearance_description")
        if entry_time is None or not entry_description:
            continue
        candidates = [
            item
            for item in sorted_inputs
            if int(item["trigger_id"]) > entry_id
            and int(item["trigger_id"]) not in consumed
            and item.get("phone_entry_id") is None
            and item.get("credit_card_entry_id") is None
            and (appearance_by_trigger.get(int(item["trigger_id"])) or {}).get("appearance_description")
            and entry_time <= (_coerce_datetime_value(item.get("trigger_time")) or entry_time) < entry_time + window
        ]
        if not candidates:
            continue

        # Cheap, free pre-filter before spending any API call: a candidate
        # whose structured attributes clearly disagree with the entry's on
        # MULTIPLE fields at once is implausible enough to skip outright.
        # Requires multiple simultaneous mismatches, not just one, guarding
        # against a single misjudged attribute wrongly eliminating a real
        # candidate - the same risk that already ruled out gender for this.
        entry_attributes = (appearance_by_trigger.get(entry_id) or {}).get("appearance_attributes")
        plausible_candidates = [
            candidate
            for candidate in candidates
            if _count_clear_attribute_mismatches(
                entry_attributes,
                (appearance_by_trigger.get(int(candidate["trigger_id"])) or {}).get("appearance_attributes"),
            )
            < _APPEARANCE_ATTRIBUTE_MISMATCH_THRESHOLD
        ]
        if not plausible_candidates:
            notes.append(
                f"grouping_text: entry {entry_id} had {len(candidates)} candidate(s) in its window, all "
                "eliminated by structured attribute mismatch before any API call was made."
            )
            continue
        candidates = plausible_candidates

        if text_script_run_id is None:
            text_script_run_id = _create_gemini_script_run(
                db,
                session_id=None,
                trigger_id=None,
                script_name="grouping",
                model_name=_grouping_stage_label(db, "text"),
                runner_payload={
                    "batch_id": batch_id,
                    "location_id": location_id,
                    "identity_entry_count": len(identity_trigger_ids),
                },
            )
        else:
            time.sleep(_GROUPING_VISION_CALL_INTERVAL_SECONDS)

        candidate_blocks = [
            {
                "candidate_number": index + 1,
                "trigger_id": int(candidate["trigger_id"]),
                "description": (appearance_by_trigger.get(int(candidate["trigger_id"])) or {}).get(
                    "appearance_description"
                ),
            }
            for index, candidate in enumerate(candidates)
        ]
        prompt = (
            "You are comparing short text descriptions of retail customers to find a possible match - no images, "
            "text only. "
            f"Entry customer's description: {json.dumps(entry_description)}. "
            f"Candidate customers: {json.dumps(candidate_blocks)}. "
            "Decide whether ANY ONE candidate's description plausibly describes the exact same physical person as "
            "the entry description - same clothing, build, hair, and carried items as far as the text says. This "
            "is only a first pass to narrow down who is worth a real image check next, so include a candidate "
            "whenever the description is plausibly consistent, even if not certain - a real image comparison will "
            "confirm or reject it afterward. At most one candidate can be the actual match. If no candidate's "
            "description is even plausibly consistent, return matched_candidate as null. "
            "Return strict JSON only with schema: "
            '{"matched_candidate":integer or null,"confidence":number,"reason":string}. Keep reason under 15 words. '
            "confidence is how similar the descriptions are (0 to 1) - always populate it, even when "
            "matched_candidate is null."
        )
        try:
            text_result, text_meta = _call_grouping_vision(
                db,
                prompt=prompt,
                image_urls=[],
                gemini_model_name=model_name,
                gemini_resize_scale=resize_scale,
                allow_text_only=True,
                script_run_id=text_script_run_id,
            )
        except Exception:
            logger.exception("grouping_text call failed batch_id=%s entry_id=%s", batch_id, entry_id)
            continue
        if text_meta is not None:
            metas.append(text_meta)

        matched_candidate = text_result.get("matched_candidate")
        if matched_candidate is None or not (1 <= int(matched_candidate) <= len(candidates)):
            continue
        candidate_trigger = candidates[int(matched_candidate) - 1]
        exit_id = int(candidate_trigger["trigger_id"])
        if exit_id in consumed:
            continue

        # Text similarity alone is never enough to accept a match - it's
        # purely a candidate filter (see docstring). Confirm with a real,
        # focused image verification call before accepting anything.
        verification, verification_meta = _verify_gemini_grouping_match(
            db,
            text_script_run_id,
            entry_trigger=entry_trigger,
            exit_triggers=[candidate_trigger],
            model_name=model_name,
            resize_scale=resize_scale,
        )
        if verification_meta is not None:
            metas.append(verification_meta)
        verification_confidence = verification.get("confidence")
        # Deliberately fails CLOSED on a missing/failed verification call,
        # unlike direct/repair's own "fail open" convention for the same
        # situation - there, the original proposal already came from a real
        # image-based first look, so a broken follow-up verification is a
        # tooling hiccup on top of existing visual evidence. Here, the
        # proposal came from text alone with no images involved at all, so
        # this verification call is the ONLY visual check in the entire
        # chain - if it's missing or fails, there is no visual evidence for
        # this match whatsoever, not just a second opinion gone missing.
        if verification_confidence is None or verification_confidence < _VERIFICATION_MATCH_CONFIDENCE_THRESHOLD:
            notes.append(
                f"grouping_text: entry {entry_id} textually resembled candidate {exit_id}, but image "
                f"verification did not confirm it (confidence {verification_confidence})."
            )
            continue

        consumed.add(entry_id)
        consumed.add(exit_id)
        groups.append(
            {
                "group_id": next_group_id,
                "entry": [entry_id],
                "exit": [exit_id],
                "score": verification_confidence,
                "reason": str(
                    text_result.get("reason") or "Matched via text pre-grouping, confirmed by verification."
                ),
                "source": "grouping_text",
                "verified": True,
                "verification": verification,
                "total_customer": 1,
                "entry_has_identity": True,
                "entry_carry": None,
                "exit_carry": None,
                "carry_change_summary": "",
            }
        )
        next_group_id += 1
        notes.append(
            f"Trigger {entry_id} matched trigger {exit_id} via text pre-grouping + verification "
            f"(confidence {verification_confidence:.2f})."
        )

    if text_script_run_id is not None:
        remaining_ids = {
            int(item["trigger_id"]) for item in trigger_inputs if int(item["trigger_id"]) not in consumed
        }
        repositories.finish_script_run(
            db,
            text_script_run_id,
            status="success",
            stdout_log=repositories.merge_script_run_stdout_fields(
                db,
                text_script_run_id,
                {
                    "identity_entry_count": len(identity_trigger_ids),
                    "matched_groups": groups,
                    "remaining_trigger_ids": sorted(remaining_ids),
                },
            ),
            stderr_log="",
        )

    remaining = [item for item in trigger_inputs if int(item["trigger_id"]) not in consumed]
    return remaining, groups, notes, metas, text_script_run_id


_GROUPING_PROVIDER_APP_SETTING_KEY = "grouping_provider"
# "gemini" and "gemini-2.5-flash-lite" both use the Gemini call path (see
# _grouping_gemini_model_name) - the alt entry exists so the dashboard can pick
# a second, specific Gemini model for an accuracy comparison without touching
# the .env-configured default. The gpt-* entries are literal OpenAI model
# names, used directly as both the enum value and the API model string.
_GROUPING_PROVIDERS = (
    "gemini",
    "deepseek",
    "glm",
    "gemini-2.5-flash-lite",
    *_OPENAI_GROUPING_MODELS,
    *_OPENROUTER_MODELS.keys(),
)


def _current_grouping_provider(db: Session) -> str:
    # Live-selectable from the dashboard (see routers/workers.py) via
    # app_setting, falling back to the .env default when no override has ever
    # been saved. Applies to grouping, verification, repair, and
    # carry-item-signal alike - all of them read this same value.
    try:
        stored = repositories.get_app_setting(db, _GROUPING_PROVIDER_APP_SETTING_KEY)
    except Exception:
        logger.exception("Could not read grouping_provider app_setting; using .env default")
        stored = None
    provider = str(stored or settings.grouping_provider or "gemini").strip().lower()
    return provider if provider in _GROUPING_PROVIDERS else "gemini"


def _grouping_provider_is_deepseek(db: Session) -> bool:
    return _current_grouping_provider(db) == "deepseek"


def _grouping_provider_is_glm(db: Session) -> bool:
    return _current_grouping_provider(db) == "glm"


def _grouping_provider_is_openai(db: Session) -> bool:
    return _current_grouping_provider(db) in _OPENAI_GROUPING_MODELS


def _grouping_provider_is_gemini_alt(db: Session) -> bool:
    return _current_grouping_provider(db) == "gemini-2.5-flash-lite"


def _grouping_gemini_model_name(db: Session, default_model_name: str | None) -> str | None:
    # default_model_name is whatever the caller already resolved for the
    # regular "gemini" case (usually settings.grouping_gemini_model, but kiosk
    # identity calls etc. may pass their own) - only the alt entry overrides it.
    return "gemini-2.5-flash-lite" if _grouping_provider_is_gemini_alt(db) else default_model_name


def _grouping_openai_model_name(db: Session) -> str:
    provider = _current_grouping_provider(db)
    return provider if provider in _OPENAI_GROUPING_MODELS else "gpt-4o-mini"


def _grouping_provider_is_openrouter(db: Session) -> bool:
    return _current_grouping_provider(db) in _OPENROUTER_MODELS


def _grouping_openrouter_model_name(db: Session) -> str:
    provider = _current_grouping_provider(db)
    return _OPENROUTER_MODELS.get(provider, next(iter(_OPENROUTER_MODELS.values())))


def _current_jev_stage_provider(db: Session, stage: str) -> str:
    if stage not in {"adjacent", "carry", "presence"}:
        raise ValueError("Unknown Jev stage.")
    default = "inherit" if stage == "presence" else "jev"
    value = str(repositories.get_app_setting(db, f"{stage}_provider") or default).strip().lower()
    return value if value in {"jev", "inherit"} else default


def _grouping_stage_label(db: Session, stage: str, *, adjacent_provider: str | None = None) -> str:
    if stage == "adjacent" and (adjacent_provider or _current_jev_stage_provider(db, "adjacent")) == "jev":
        return "openrouter-jev-1.14_grouping_adjacent"
    provider = _current_grouping_provider(db)
    if provider in ("deepseek", "glm", *_OPENAI_GROUPING_MODELS, "gemini-2.5-flash-lite", *_OPENROUTER_MODELS):
        return f"{provider}_grouping_{stage}"
    return f"gemini_grouping_{stage}"


def _grouping_model_name_label(db: Session) -> str:
    return _grouping_stage_label(db, "direct")


# Plain module-level pool (not a context-managed one-off) so a timed-out
# call's abandoned thread doesn't block _run_with_hard_deadline from
# enforcing the *next* call's deadline - Python cannot forcibly cancel a
# thread blocked in a native socket read, so a timed-out call just leaves
# one worker occupied until whatever it was stuck on eventually resolves (or
# the process is restarted). A handful of spare workers means a few
# concurrent hangs don't starve every future call.
_VISION_CALL_DEADLINE_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="vision-call-deadline")


def _run_with_hard_deadline(fn: Callable[[], Any], *, timeout_seconds: float, description: str) -> Any:
    """Runs fn() with a genuine wall-clock deadline, distinct from (and a
    backstop for) whatever socket-idle timeout fn() uses internally.
    urlopen(timeout=N) only fires once the connection goes fully silent for N
    seconds, so a slow/streaming response that keeps trickling bytes can hang
    far longer than N despite the configured timeout - confirmed live: a
    grouping_adjacent Gemini call ran for 1h50m against a nominal 180s socket
    timeout. Raises TimeoutError if fn() doesn't return in time; fn() itself
    keeps running in the background, but the caller gets control back and can
    fail the batch/script_run properly instead of hanging indefinitely.
    """
    future = _VISION_CALL_DEADLINE_EXECUTOR.submit(fn)
    try:
        return future.result(timeout=timeout_seconds)
    except _FutureTimeoutError as exc:
        raise TimeoutError(
            f"{description} exceeded the {timeout_seconds:.0f}s hard deadline "
            "(likely a stuck network read - still running in the background, abandoned)."
        ) from exc


def _call_vision_with_retry(
    dispatch: Callable[[], tuple[dict[str, Any], dict[str, Any] | None]],
    *,
    description: str,
    prompt: str,
    image_urls: list[str],
    db: Session | None = None,
    script_run_id: int | None = None,
    max_attempts: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Wraps a provider dispatch call with the hard wall-clock deadline (see
    _run_with_hard_deadline) and a transient-error retry (a dropped/truncated
    connection, or the hard deadline itself tripping, is often a one-off
    network blip rather than a real failure of the call). Records the full
    request and response/error for EVERY attempt - not just a duration/outcome
    summary.

    When db+script_run_id are given, each attempt is persisted to that
    script_run's own stdout_log IMMEDIATELY (see
    repositories.append_script_run_call), not buffered in memory until the
    whole batch/stage finishes - a manually-stopped or crashed run still
    keeps every already-completed call's real request/response, even though
    it was billed. Confirmed live: script_run 7844 had real OpenRouter cost
    recorded but an empty stdout, because the old code only ever wrote
    stdout_log once at the very end. It also still rides along as
    "retry_attempts" in the returned meta for callers that fold multiple
    calls' metas into their own final summary.

    Only the narrow, genuinely-transient exception set is actually retried
    (dropped connection, our own hard-deadline timeout) - anything else (a
    real HTTP error, a parsing failure) is logged with full detail and
    raised immediately rather than burning 2 more attempts on an error that
    will never resolve itself.
    """
    request_detail = {
        "prompt_chars": len(prompt),
        "prompt_preview": prompt[:2000],
        "image_count": len(image_urls),
        "image_urls": image_urls,
    }

    def _persist(entry: dict[str, Any]) -> int | None:
        if db is None or script_run_id is None:
            return None
        try:
            return repositories.append_script_run_call(db, script_run_id, entry)
        except Exception:
            logger.exception("Could not persist vision call attempt for script_run_id=%s", script_run_id)
            return None

    def _replace(index: int | None, entry: dict[str, Any]) -> None:
        if db is None or script_run_id is None or index is None:
            return
        try:
            repositories.replace_script_run_call(db, script_run_id, index, entry)
        except Exception:
            logger.exception("Could not update vision call attempt for script_run_id=%s", script_run_id)

    attempt_log: list[dict[str, Any]] = []
    last_exc: Exception | None = None
    attempts_limit = max_attempts or _VISION_CALL_TRANSIENT_RETRY_ATTEMPTS
    for attempt in range(1, attempts_limit + 1):
        started = time.monotonic()
        started_at = datetime.now(UTC)
        # Persisted immediately, before the actual network call - without this,
        # a script_run's "calls" only ever shows an attempt AFTER it finishes
        # (or times out), so a currently-in-flight call looks identical to one
        # that hasn't started yet. This placeholder is overwritten in place
        # (see _replace) with the real outcome once the call returns.
        placeholder_index = _persist(
            {
                "attempt": attempt,
                "max_attempts": attempts_limit,
                "started_at": started_at.isoformat(),
                "outcome": "in_progress",
                "request": request_detail,
            }
        )
        try:
            result, meta = _run_with_hard_deadline(
                dispatch,
                timeout_seconds=settings.vision_call_hard_deadline_seconds,
                description=description,
            )
        except Exception as exc:
            duration = round(time.monotonic() - started, 1)
            # ValueError is what _extract_json_object raises for an empty or
            # unparseable model response - previously NOT retried, so a single
            # empty response (a plausible one-off provider hiccup - truncated
            # output, a content-filter false trigger, a rate-limit-related
            # empty return) failed the whole call outright after just one
            # attempt. Confirmed live on grouping_adjacent: "Model response
            # did not contain a JSON object. Got: '(empty response)'" with no
            # retry attempted. Same class of bug as the earlier uncaught
            # RuntimeError-from-HTTPError fix - broadened here because
            # everything raised inside dispatch is either a network issue or
            # a provider response issue, never a deliberate validation gate.
            is_transient = isinstance(
                exc, (http.client.HTTPException, URLError, ConnectionError, TimeoutError, ValueError)
            )
            outcome = (
                "provider_refusal"
                if isinstance(exc, ProviderRefusalError)
                else "timeout"
                if isinstance(exc, TimeoutError)
                else "malformed_response"
                if isinstance(exc, ValueError)
                else "network_error"
                if is_transient
                else "error"
            )
            entry = {
                "attempt": attempt,
                "max_attempts": attempts_limit,
                "started_at": started_at.isoformat(),
                "finished_at": datetime.now(UTC).isoformat(),
                "duration_seconds": duration,
                "outcome": outcome,
                "error": str(exc),
                "request": request_detail,
            }
            if isinstance(exc, ProviderRefusalError) and exc.meta:
                entry["response"] = {"raw_response": exc.meta.get("raw_response"), "raw_usage": exc.meta.get("raw_usage")}
                if db is not None and script_run_id is not None:
                    _record_grouping_cost(db, script_run_id, exc.meta)
            attempt_log.append(entry)
            _replace(placeholder_index, entry)
            last_exc = exc
            if not is_transient or attempt >= attempts_limit:
                break
            logger.warning(
                "%s hit a transient error, retrying attempt=%s/%s error=%s",
                description,
                attempt,
                _VISION_CALL_TRANSIENT_RETRY_ATTEMPTS,
                exc,
            )
            time.sleep(_VISION_CALL_TRANSIENT_RETRY_DELAY_SECONDS)
            continue
        entry = {
            "attempt": attempt,
            "max_attempts": attempts_limit,
            "started_at": started_at.isoformat(),
            "finished_at": datetime.now(UTC).isoformat(),
            "duration_seconds": round(time.monotonic() - started, 1),
            "outcome": "success",
            "request": request_detail,
            "response": {
                "raw_response": (meta or {}).get("raw_response"),
                "raw_usage": (meta or {}).get("raw_usage"),
            },
        }
        attempt_log.append(entry)
        _replace(placeholder_index, entry)
        if meta is not None:
            meta = {**meta, "retry_attempts": attempt_log}
        return result, meta
    assert last_exc is not None
    if isinstance(last_exc, ProviderRefusalError):
        raise last_exc
    raise RuntimeError(
        json.dumps({"description": description, "attempts": attempt_log}, default=str, indent=2)
    ) from last_exc


def _call_grouping_vision(
    db: Session,
    *,
    prompt: str,
    image_urls: list[str],
    gemini_model_name: str | None,
    gemini_resize_scale: float | None,
    allow_text_only: bool = False,
    script_run_id: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Single dispatch point for every grouping-related vision call (chunk
    scan, adjacent, verification, repair, carry-item-signal) - picks whichever
    provider/model is currently selected (see _current_grouping_provider) and
    records its cost against script_run_id. Replaces the old copy-pasted
    if-deepseek/elif-glm/else-gemini block that used to live at each call site,
    so adding a new provider (like the gpt-*/gemini-2.5-flash-lite entries)
    only has to happen here, not at every caller. script_run_id may be None
    when a caller doesn't yet have one (matches the old per-caller behavior of
    skipping cost recording in that case).
    """
    def _dispatch() -> tuple[dict[str, Any], dict[str, Any] | None]:
        if _grouping_provider_is_deepseek(db):
            return _call_deepseek_vision_summary(
                prompt=prompt,
                image_urls=image_urls,
                model_name=settings.deepseek_vision_model,
                allow_text_only=allow_text_only,
                image_resize_scale=_grouping_deepseek_resize_scale(),
                temperature=settings.grouping_temperature,
            )
        if _grouping_provider_is_glm(db):
            return _call_glm_vision_summary(
                prompt=prompt,
                image_urls=image_urls,
                model_name=settings.glm_vision_model,
                allow_text_only=allow_text_only,
                image_resize_scale=_grouping_glm_resize_scale(),
                temperature=settings.grouping_temperature,
            )
        if _grouping_provider_is_openai(db):
            return _call_openai_vision_summary(
                prompt=prompt,
                image_urls=image_urls,
                model_name=_grouping_openai_model_name(db),
                allow_text_only=allow_text_only,
                image_resize_scale=_grouping_openai_resize_scale(),
                temperature=settings.grouping_temperature,
            )
        if _grouping_provider_is_openrouter(db):
            return _call_openrouter_vision_summary(
                prompt=prompt,
                image_urls=image_urls,
                model_name=_grouping_openrouter_model_name(db),
                allow_text_only=allow_text_only,
                image_resize_scale=_grouping_openrouter_resize_scale(),
                temperature=settings.grouping_temperature,
            )
        return _call_kiosk_gemini_summary(
            prompt=prompt,
            image_urls=image_urls,
            model_name=_grouping_gemini_model_name(db, gemini_model_name),
            image_resize_scale=gemini_resize_scale,
            temperature=settings.grouping_temperature,
        )

    return _call_vision_with_retry(
        _dispatch,
        description="Grouping vision call",
        prompt=prompt,
        image_urls=image_urls,
        db=db,
        script_run_id=script_run_id,
    )


def _record_grouping_cost(db: Session, script_run_id: int, call_meta: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if call_meta is None:
        return None
    provider = str(call_meta.get("provider") or "")
    if provider == "tds_api_deepseek":
        return _record_deepseek_cost(db, script_run_id, call_meta)
    if provider == "tds_api_glm":
        return _record_glm_cost(db, script_run_id, call_meta)
    if provider == "tds_api_openai":
        return _record_openai_cost(db, script_run_id, call_meta)
    if provider == "tds_api_openrouter":
        return _record_openrouter_cost(db, script_run_id, call_meta)
    return _record_gemini_cost(db, script_run_id, call_meta)


def _current_grouping_model_name(db: Session, default_gemini_model: str) -> str:
    # Descriptive-only resolver (no API call) for diagnostics/meta payloads -
    # mirrors exactly what _call_grouping_vision would actually call.
    if _grouping_provider_is_deepseek(db):
        return settings.deepseek_vision_model
    if _grouping_provider_is_glm(db):
        return settings.glm_vision_model
    if _grouping_provider_is_openai(db):
        return _grouping_openai_model_name(db)
    if _grouping_provider_is_openrouter(db):
        return _grouping_openrouter_model_name(db)
    return _grouping_gemini_model_name(db, default_gemini_model) or default_gemini_model


def _current_grouping_provider_tag(db: Session) -> str:
    if _grouping_provider_is_deepseek(db):
        return "tds_api_deepseek"
    if _grouping_provider_is_glm(db):
        return "tds_api_glm"
    if _grouping_provider_is_openai(db):
        return "tds_api_openai"
    if _grouping_provider_is_openrouter(db):
        return "tds_api_openrouter"
    return "tds_api_gemini"


_KIOSK_PROVIDER_APP_SETTING_KEY = "kiosk_provider"
# Independent of grouping's own selector - kiosk identity+item-counting calls
# read this one instead, so testing a model for kiosk never affects grouping
# and vice versa. Same candidate list as grouping since they're all the same
# kind of vision call, just applied to a different task.
_KIOSK_PROVIDERS = _GROUPING_PROVIDERS


def _current_kiosk_provider(db: Session) -> str:
    try:
        stored = repositories.get_app_setting(db, _KIOSK_PROVIDER_APP_SETTING_KEY)
    except Exception:
        logger.exception("Could not read kiosk_provider app_setting; using .env default")
        stored = None
    provider = str(stored or settings.kiosk_provider or "gemini").strip().lower()
    return provider if provider in _KIOSK_PROVIDERS else "gemini"


def _kiosk_provider_is_deepseek(db: Session) -> bool:
    return _current_kiosk_provider(db) == "deepseek"


def _kiosk_provider_is_glm(db: Session) -> bool:
    return _current_kiosk_provider(db) == "glm"


def _kiosk_provider_is_openai(db: Session) -> bool:
    return _current_kiosk_provider(db) in _OPENAI_GROUPING_MODELS


_KIOSK_ANALYSIS_DISABLED_APP_SETTING_KEY = "kiosk_analysis_disabled"


def _is_kiosk_analysis_disabled(db: Session) -> bool:
    try:
        stored = repositories.get_app_setting(db, _KIOSK_ANALYSIS_DISABLED_APP_SETTING_KEY)
    except Exception:
        logger.exception("Could not read kiosk_analysis_disabled app_setting; defaulting to enabled")
        return False
    return str(stored or "").strip().lower() in {"1", "true", "yes"}


def _kiosk_provider_is_openrouter(db: Session) -> bool:
    return _current_kiosk_provider(db) in _OPENROUTER_MODELS


def _kiosk_provider_is_gemini_alt(db: Session) -> bool:
    return _current_kiosk_provider(db) == "gemini-2.5-flash-lite"


def _kiosk_gemini_model_name(db: Session, default_model_name: str | None) -> str | None:
    return "gemini-2.5-flash-lite" if _kiosk_provider_is_gemini_alt(db) else default_model_name


def _kiosk_openai_model_name(db: Session) -> str:
    provider = _current_kiosk_provider(db)
    return provider if provider in _OPENAI_GROUPING_MODELS else "gpt-4o-mini"


def _kiosk_openrouter_model_name(db: Session) -> str:
    provider = _current_kiosk_provider(db)
    return _OPENROUTER_MODELS.get(provider, next(iter(_OPENROUTER_MODELS.values())))


_VISION_CALL_TRANSIENT_RETRY_ATTEMPTS = 3
_VISION_CALL_TRANSIENT_RETRY_DELAY_SECONDS = 10.0


def _call_kiosk_vision(
    db: Session,
    *,
    prompt: str,
    image_urls: list[str],
    gemini_model_name: str | None = None,
    gemini_resize_scale: float | None = None,
    allow_text_only: bool = False,
    script_run_id: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Single dispatch point for kiosk identity+item-counting calls - mirrors
    _call_grouping_vision exactly but reads _current_kiosk_provider, so kiosk
    and grouping can each be pointed at a different model independently.
    """

    def _dispatch() -> tuple[dict[str, Any], dict[str, Any] | None]:
        if _kiosk_provider_is_deepseek(db):
            return _call_deepseek_vision_summary(
                prompt=prompt,
                image_urls=image_urls,
                model_name=settings.deepseek_vision_model,
                allow_text_only=allow_text_only,
                image_resize_scale=_grouping_deepseek_resize_scale(),
                temperature=settings.grouping_temperature,
            )
        if _kiosk_provider_is_glm(db):
            return _call_glm_vision_summary(
                prompt=prompt,
                image_urls=image_urls,
                model_name=settings.glm_vision_model,
                allow_text_only=allow_text_only,
                image_resize_scale=_grouping_glm_resize_scale(),
                temperature=settings.grouping_temperature,
            )
        if _kiosk_provider_is_openai(db):
            return _call_openai_vision_summary(
                prompt=prompt,
                image_urls=image_urls,
                model_name=_kiosk_openai_model_name(db),
                allow_text_only=allow_text_only,
                image_resize_scale=_grouping_openai_resize_scale(),
                temperature=settings.grouping_temperature,
            )
        if _kiosk_provider_is_openrouter(db):
            return _call_openrouter_vision_summary(
                prompt=prompt,
                image_urls=image_urls,
                model_name=_kiosk_openrouter_model_name(db),
                allow_text_only=allow_text_only,
                image_resize_scale=_grouping_openrouter_resize_scale(),
                temperature=settings.grouping_temperature,
            )
        return _call_kiosk_gemini_summary(
            prompt=prompt,
            image_urls=image_urls,
            model_name=_kiosk_gemini_model_name(db, gemini_model_name or settings.kiosk_gemini_model),
            image_resize_scale=gemini_resize_scale,
            allow_text_only=allow_text_only,
            temperature=settings.grouping_temperature,
        )

    return _call_vision_with_retry(
        _dispatch,
        description="Kiosk vision call",
        prompt=prompt,
        image_urls=image_urls,
        db=db,
        script_run_id=script_run_id,
    )


def _current_kiosk_model_name(db: Session) -> str:
    if _kiosk_provider_is_deepseek(db):
        return settings.deepseek_vision_model
    if _kiosk_provider_is_glm(db):
        return settings.glm_vision_model
    if _kiosk_provider_is_openai(db):
        return _kiosk_openai_model_name(db)
    if _kiosk_provider_is_openrouter(db):
        return _kiosk_openrouter_model_name(db)
    return _kiosk_gemini_model_name(db, settings.kiosk_gemini_model) or settings.kiosk_gemini_model


_GROUPING_CHUNK_RETRY_MAX_ATTEMPTS = 3
_GROUPING_CHUNK_RETRY_INTERVAL_SECONDS = 5.0
_GROUPING_VISION_CALL_INTERVAL_SECONDS = 2.5


def _grouping_chunk_response_is_visual_failure(gemini_result: dict[str, Any], *, chunk_trigger_count: int) -> bool:
    # Seen repeatedly in production: the model claims it received no images even
    # though a well-formed request with valid image data was sent, and dumps
    # every trigger in the chunk straight into "unknown" with zero groups. This
    # is a provider-side fetch/processing failure, not a real "couldn't match"
    # verdict, so it's worth retrying before accepting it. Originally this also
    # required the notes text to match a fixed set of phrases, but the model
    # phrases "I got no images" a different way nearly every time ("image data
    # was not provided", "visual data is not available", "visual evidence not
    # provided", etc.) - chasing every wording is a losing game, so this now
    # relies purely on the structural signature: nothing at all was resolved.
    groups = gemini_result.get("groups")
    if isinstance(groups, list) and groups:
        return False
    open_entries = gemini_result.get("open_entries")
    if isinstance(open_entries, list) and open_entries:
        return False
    unknown = gemini_result.get("unknown")
    unknown_count = len(unknown) if isinstance(unknown, list) else 0
    return unknown_count >= chunk_trigger_count


def _confirm_trigger_frame_retrieval_terminal(db: Session, trigger_id: int) -> tuple[bool, int]:
    """Live-check this trigger's actual frame retrieval state directly from
    trigger_frame_asset/trigger_frame - not the possibly-stale frame_payload
    snapshot stored on the grouping item - so a trigger is only ever excluded as
    genuinely frame-less after retrieval was truly attempted and concluded, not
    just because it's still queued or in flight. Mirrors the terminal-status
    definition used by has_pending_trigger_frame_retrieval_in_window ('retrieved',
    'processed', or 'issue'). Returns (is_terminal, ok_frame_count).
    """
    assets = repositories.list_trigger_frame_assets(db, limit=1, trigger_id=trigger_id)
    if not assets:
        return False, 0
    asset = assets[0]
    status = str(asset.get("status") or "").strip().lower()
    ok_frame_count = sum(
        1 for frame in asset.get("frames") or [] if str(frame.get("status") or "").strip().lower() == "ok"
    )
    return status in {"retrieved", "processed", "issue"}, ok_frame_count


def _mark_open_entry_or_unknown(
    trigger_id: int,
    *,
    trigger_has_identity: Mapping[int, bool],
    normalized_open_entries: set[int],
    normalized_unknown: set[int],
) -> None:
    # "Open entries" is meant to read as CONFIRMED entry, just missing an
    # exit - true for an identity-bearing trigger (phone/credit card id is
    # authoritative, per the grouping prompt's own identity rule), but not
    # for one the model only inferred was an entry from walking direction or
    # framing. That inference can be wrong about the entry call itself, not
    # just about whether an exit exists yet - conflating the two overstates
    # confidence on the dashboard's "Open Entries" panel. Route a
    # non-identity trigger to "unknown" instead, which already means exactly
    # this: unclear/unconfirmed, not a rejected match.
    if trigger_has_identity.get(trigger_id):
        normalized_open_entries.add(trigger_id)
    else:
        normalized_unknown.add(trigger_id)


def _run_gemini_grouping_for_batch(db: Session, *, batch_id: int) -> tuple[dict[str, Any], dict[str, Any], int]:
    from . import grouping_matching_settings, grouping_sliding
    if grouping_matching_settings.load(db).architecture == "sliding":
        return grouping_sliding.run(db, batch_id=batch_id)
    from . import grouping_rerun

    batch = repositories.get_grouping_batch(db, batch_id)
    # A deliberate manual Retry (see _retry_grouping_batch_now_locked) stashes
    # this flag in result_payload right before requeueing, specifically to
    # force a fresh adjacent run instead of silently reusing a prior success -
    # read it up front, before anything below overwrites result_payload with
    # this run's own real output.
    batch_result_payload = batch.get("result_payload")
    allow_adjacent_resume = not (
        isinstance(batch_result_payload, Mapping) and batch_result_payload.get("resume_allowed") is False
    )
    # A trigger's stored frame_payload snapshot can predate retrieval finishing -
    # refresh it from live data first so "this trigger has no frames" reflects
    # retrieval's actual current outcome, not a stale snapshot taken too early.
    _refresh_grouping_item_frame_payloads(db, batch=batch)
    items = repositories.list_grouping_items(db, batch_id)
    items = list({int(item["trigger_id"]): item for item in items}.values())
    batch_result_payload = grouping_rerun.object_payload(batch_result_payload)
    start_stage = batch_result_payload.get("rerun_start_stage")
    checkpoints = dict(batch_result_payload.get("stage_checkpoints") or {})
    input_trigger_ids = sorted(int(item["trigger_id"]) for item in items)
    seed = None
    if start_stage in {"direct", "expand"}:
        seed = grouping_rerun.validate_checkpoint(batch_result_payload.get("rerun_seed"), input_trigger_ids)

    def checkpoint(stage, **state):
        # Detach mutable groups before Expand appends to the final result.
        checkpoints[stage] = json.loads(json.dumps({"version": 1, "input_trigger_ids": input_trigger_ids, **state}, default=str))
        repositories.update_grouping_batch(db, batch_id, {"result_payload": {
            **batch_result_payload, "stage_checkpoints": checkpoints,
        }})
    trigger_inputs: list[dict[str, Any]] = []
    for item in items:
        trigger = repositories.get_trigger(db, int(item["trigger_id"]))
        frame_payload = item.get("frame_payload") if isinstance(item.get("frame_payload"), Mapping) else {}
        frames = _first_trigger_frame_payload(list(frame_payload.get("frames") or []))
        trigger_inputs.append(
            {
                "trigger_id": int(item["trigger_id"]),
                "trigger_time": trigger.get("trigger_time").isoformat() if hasattr(trigger.get("trigger_time"), "isoformat") else trigger.get("trigger_time"),
                "phone_entry_id": trigger.get("phone_entry_id"),
                "credit_card_entry_id": trigger.get("credit_card_entry_id"),
                "entry_source_type": trigger.get("entry_source_type"),
                "motion_person_present": trigger.get("motion_person_present"),
                "frames": frames,
            }
        )

    notes: list[str] = []
    issue_trigger_ids: set[int] = set()

    # A trigger with zero frames in the refreshed payload still gets one last,
    # live, per-trigger check against trigger_frame_asset/trigger_frame before
    # being excluded - only a CONFIRMED, concluded retrieval attempt with zero
    # ok frames is treated as genuinely frame-less (an "issue", excluded from
    # adjacent/direct/repair like the no-visible-person case below). One whose
    # retrieval hasn't actually concluded yet is left out of this run without
    # being marked an issue - the scheduler should already prevent this by
    # gating batch creation on retrieval completeness, so it should be rare;
    # it falls through to "unknown" as a safety net rather than blocking or
    # mislabeling the whole batch.
    frameless_trigger_ids = [int(trigger["trigger_id"]) for trigger in trigger_inputs if not trigger.get("frames")]
    still_pending_trigger_ids: list[int] = []
    for trigger_id in frameless_trigger_ids:
        is_terminal, ok_frame_count = _confirm_trigger_frame_retrieval_terminal(db, trigger_id)
        if is_terminal and ok_frame_count == 0:
            issue_trigger_ids.add(trigger_id)
        else:
            still_pending_trigger_ids.append(trigger_id)
    if issue_trigger_ids:
        notes.extend(
            f"Trigger {trigger_id} had no successfully retrieved frames after retrieval concluded; "
            "marked as an issue, not usable by grouping_direct or grouping_repair."
            for trigger_id in sorted(issue_trigger_ids)
        )
    if still_pending_trigger_ids:
        notes.append(
            "Frame retrieval had not actually concluded yet for triggers "
            f"{sorted(still_pending_trigger_ids)} despite reaching a grouping batch; left out of this run."
        )
    excluded_trigger_ids = issue_trigger_ids | set(still_pending_trigger_ids)
    if excluded_trigger_ids:
        trigger_inputs = [item for item in trigger_inputs if int(item["trigger_id"]) not in excluded_trigger_ids]
    # Recorded separately so persistence can give these a distinct reason
    # ("no_frames_retrieved") from the no-visible-person issues found later.
    frame_retrieval_issue_trigger_ids = set(issue_trigger_ids)

    if not trigger_inputs:
        # No script_run for this batch exists yet at this point (the direct-stage
        # script_run is only created after Stage 1 adjacent checking finishes, so
        # the two stay in real execution order in the script_run table) - but this
        # failure still needs to be visible, so record one now instead of leaving
        # this batch failing with no script_run row at all.
        early_failure_script_run_id = repositories.create_script_run_started(
            db,
            session_id=None,
            trigger_id=None,
            script_name="grouping",
            model_name=_grouping_model_name_label(db),
            status="running",
            command=SCRIPT_RUN_COMMAND_REDACTED,
        )
        repositories.update_grouping_batch(db, batch_id, {"script_run_id": early_failure_script_run_id})
        repositories.finish_script_run(
            db,
            early_failure_script_run_id,
            status="failed",
            stdout_log="",
            stderr_log="No trigger frame images are available for Gemini grouping.",
        )
        raise RuntimeError("No trigger frame images are available for Gemini grouping.")

    # Adjacent consumes triggers from its output; Expand needs the original
    # evidence pool, including identity-bearing and already-matched triggers.
    expand_trigger_inputs = [dict(row) for row in trigger_inputs]
    model_name = str(settings.grouping_gemini_model or "gemini-3.5-flash-lite").strip()
    resize_scale = _grouping_gemini_resize_scale()
    normalized_groups: list[dict[str, Any]] = []
    grouped_trigger_ids: set[int] = set()
    normalized_unknown: set[int] = set()
    normalized_open_entries: set[int] = set()
    raw_metas: list[dict[str, Any]] = []
    # Separate from raw_metas (adjacent's calls + direct's own chunk calls) so
    # the per-match verification calls' real, already-charged cost is visible
    # in diagnostics instead of silently missing from every cost breakdown.
    verification_metas: list[dict[str, Any]] = []

    # Stage 1 (Adjacent Checking): try to close out confirmed (identity-bearing)
    # entries against just the next few chronologically-following triggers
    # before falling back to the full chunk scan - see
    # _run_grouping_adjacent_pass docstring. As a byproduct of these same
    # calls, also learn - per frame, not just per trigger - which images
    # actually show a person at all.
    if seed:
        used_ids = {value for group in seed["groups"] for value in group["entry"] + group["exit"]}
        missing_ids = used_ids - {int(row["trigger_id"]) for row in trigger_inputs}
        if missing_ids:
            raise ValueError("Retained groups no longer have usable frames. Rerun from Adjacent first.")
        trigger_inputs = [row for row in trigger_inputs if int(row["trigger_id"]) in seed["remaining_trigger_ids"]]
        adjacent_groups = seed["groups"]
        adjacent_notes = [*seed.get("notes", []), f"Rerun from {start_stage}; earlier grouping stages retained."]
        adjacent_metas = []
        adjacent_frame_presence_by_trigger = {int(key): value for key, value in seed.get("frame_presence", {}).items()}
        adjacent_best_frames_by_trigger = {int(key): value for key, value in seed.get("best_frames", {}).items()}
        adjacent_script_run_id = seed.get("adjacent_script_run_id")
        issue_trigger_ids.update(seed.get("issues") or [])
        normalized_open_entries.update(seed.get("open_entries") or [])
        normalized_unknown.update(seed.get("unknown") or [])
    else:
        (
            trigger_inputs,
            adjacent_groups,
            adjacent_notes,
            adjacent_metas,
            adjacent_frame_presence_by_trigger,
            adjacent_best_frames_by_trigger,
            adjacent_script_run_id,
        ) = _run_grouping_adjacent_pass(
            db,
            batch_id=batch_id,
            location_id=batch.get("location_id"),
            trigger_inputs=trigger_inputs,
            model_name=model_name,
            resize_scale=resize_scale,
            allow_resume=allow_adjacent_resume,
        )
        checkpoint("adjacent", groups=adjacent_groups,
                   remaining_trigger_ids=[int(row["trigger_id"]) for row in trigger_inputs],
                   notes=adjacent_notes, issues=sorted(issue_trigger_ids),
                   frame_presence=adjacent_frame_presence_by_trigger, best_frames=adjacent_best_frames_by_trigger,
                   adjacent_script_run_id=adjacent_script_run_id)
    normalized_groups.extend(adjacent_groups)
    for adjacent_group in adjacent_groups:
        grouped_trigger_ids.update(adjacent_group["entry"])
        grouped_trigger_ids.update(adjacent_group["exit"])
    notes.extend(adjacent_notes)
    if adjacent_script_run_id is not None:
        # Same reasoning as the spacing within each stage's own calls - give
        # the provider a moment between adjacent's last call and direct's
        # first rather than firing them back-to-back.
        time.sleep(_GROUPING_VISION_CALL_INTERVAL_SECONDS)
    # adjacent_metas is intentionally NOT folded into raw_metas here - adjacent
    # now has its own independent script_run (adjacent_script_run_id) with its
    # own "calls" log, so mixing its calls into direct's "chunks"/cost_details
    # would just duplicate them under the wrong stage's diagnostics, making
    # direct's raw responses look identical to adjacent's.

    # Stage 2 (Text Pre-Grouping): before the full, expensive chunk scan,
    # cheaply propose candidates for whatever adjacent couldn't resolve using
    # the text appearance descriptions adjacent already wrote, then confirm
    # any proposal with a real focused image verification call - see
    # _run_grouping_text_pass docstring. Off by default (grouping_text_enabled)
    # until the structured-attribute pre-filter's multi-person gap is closed -
    # see that setting's own comment in config.py.
    if settings.grouping_text_enabled and start_stage != "expand":
        (
            trigger_inputs,
            text_groups,
            text_notes,
            text_metas,
            text_script_run_id,
        ) = _run_grouping_text_pass(
            db,
            batch_id=batch_id,
            location_id=batch.get("location_id"),
            trigger_inputs=trigger_inputs,
            model_name=model_name,
            resize_scale=resize_scale,
        )
        normalized_groups.extend(text_groups)
        for text_group in text_groups:
            grouped_trigger_ids.update(text_group["entry"])
            grouped_trigger_ids.update(text_group["exit"])
        notes.extend(text_notes)
        if text_script_run_id is not None:
            time.sleep(_GROUPING_VISION_CALL_INTERVAL_SECONDS)
        # text_metas intentionally NOT folded into raw_metas either, same
        # reasoning as adjacent_metas above - grouping_text has its own
        # independent script_run.
    else:
        text_script_run_id = None

    # A trigger with a person in NONE of its checked frames has nothing usable
    # at all - pull it out entirely as an issue, off-limits to both
    # grouping_direct and grouping_repair, distinct from "unknown" (which means
    # a person WAS seen but couldn't be matched/classified). One with a person
    # in SOME but not all frames keeps only the person frames going forward.
    # issue_trigger_ids may already contain confirmed frame-less triggers found
    # before Stage 1 even ran - this only adds to that set, never replaces it.
    for trigger_id, presence_list in adjacent_frame_presence_by_trigger.items():
        if trigger_id in grouped_trigger_ids or not presence_list:
            continue
        if not any(presence_list):
            issue_trigger_ids.add(trigger_id)
            continue
        trigger_input = next((item for item in trigger_inputs if int(item["trigger_id"]) == trigger_id), None)
        if trigger_input is None:
            continue
        frames = trigger_input.get("frames") or []
        if len(frames) != len(presence_list):
            continue
        # Stamp each surviving frame with whether adjacent flagged it as one of
        # the trigger's 1-2 clearest, so a later verification re-check (see
        # _verify_gemini_grouping_match) can send just those instead of every
        # frame - falls back to "use all of them" when nothing was flagged
        # (e.g. this trigger never went through adjacent at all).
        best_list = adjacent_best_frames_by_trigger.get(trigger_id) or []
        if len(best_list) != len(presence_list):
            best_list = [False] * len(presence_list)
        kept_frames = []
        best_frame_indices: list[int] = []
        for frame, has_person, is_best in zip(frames, presence_list, best_list):
            if not has_person:
                continue
            frame = dict(frame)
            frame["verification_selected"] = bool(is_best)
            kept_frames.append(frame)
            if is_best and frame.get("index") is not None:
                try:
                    best_frame_indices.append(int(frame["index"]))
                except (TypeError, ValueError):
                    pass
        trigger_input["frames"] = kept_frames
        # Persisted (not just kept in memory) so grouping_repair - a separate
        # process with no access to this run's in-memory results - can still
        # send a curated 1-2 frame subset to its own verification re-check
        # instead of every frame for this trigger.
        try:
            repositories.set_trigger_best_verification_frames(db, trigger_id, best_frame_indices)
        except Exception:
            logger.exception("Could not persist best-verification-frame selection for trigger_id=%s", trigger_id)
        if not all(presence_list):
            notes.append(
                f"Trigger {trigger_id}: kept {len(kept_frames)}/{len(frames)} frames that showed a "
                "person, dropped the rest before the chunk scan."
            )

    if issue_trigger_ids:
        trigger_inputs = [item for item in trigger_inputs if int(item["trigger_id"]) not in issue_trigger_ids]
        notes.extend(
            f"Trigger {trigger_id} showed no visible person in any image checked during adjacency matching; "
            "marked as an issue, not usable by grouping_direct or grouping_repair."
            for trigger_id in sorted(issue_trigger_ids)
        )

    # Created only now, after Stage 1 (adjacent checking) has already run and
    # created its own script_run - this keeps the two rows in real execution
    # order in the script_run table (adjacent, then direct) instead of this one
    # always appearing first just because it used to be created at job start.
    script_run_id = repositories.create_script_run_started(
        db,
        session_id=None,
        trigger_id=None,
        script_name="grouping",
        model_name=_grouping_stage_label(db, "summary") if start_stage == "expand" else _grouping_model_name_label(db),
        status="running",
        command=SCRIPT_RUN_COMMAND_REDACTED,
        runner_payload={
            "batch_id": batch_id,
            "location_id": batch.get("location_id"),
            "adjacent_script_run_id": adjacent_script_run_id,
            "text_script_run_id": text_script_run_id,
            "rerun_start_stage": start_stage,
            "retained_direct_script_run_id": seed.get("direct_script_run_id") if seed else None,
        },
    )
    repositories.update_grouping_batch(db, batch_id, {"script_run_id": script_run_id})

    try:
        trigger_input_by_id: dict[int, dict[str, Any]] = {
            int(trigger_input["trigger_id"]): trigger_input for trigger_input in trigger_inputs
        }

        max_images = _grouping_gemini_max_images_per_request()
        pending_triggers: list[dict[str, Any]] = list(trigger_inputs)
        carry_forward_entries: dict[int, dict[str, Any]] = {}
        # How long (in trigger-clock time, not chunk count) an unresolved open entry
        # keeps getting re-sent before we give up and leave it for the next scheduled
        # batch to pick up via cross-batch carryover. A chunk-count cap is unfair
        # during a burst of foot traffic - each chunk fills up on images fast, so a
        # fixed number of chunks covers only a few real minutes - while during a
        # quiet stretch the same cap would cover hours. Anchoring to real elapsed
        # time instead gives every entry the same real-world window regardless of
        # how busy the store is. Based on actual matched entry->exit gaps (median
        # ~2min, p90 ~5min, p95 ~12min), 20 minutes covers the vast majority of
        # genuine matches without chasing rare multi-hour stragglers live.
        open_entry_max_wait = timedelta(minutes=max(1, int(settings.grouping_open_entry_max_wait_minutes)))
        chunks: list[list[dict[str, Any]]] = []

        trigger_has_identity: dict[int, bool] = {
            int(trigger["trigger_id"]): trigger.get("phone_entry_id") is not None or trigger.get("credit_card_entry_id") is not None
            for trigger in trigger_inputs
        }
        chunk_results: list[dict[str, Any]] = []
        next_group_id = len(adjacent_groups) + 1
        # Tracks which group currently "owns" a given exit trigger, so two different
        # entries can never both close against the same physical exit event.
        exit_claims: dict[int, dict[str, Any]] = {}
        # Once an exit has been fought over, it's permanently off-limits rather than
        # being re-litigated on every later candidate that also wants it.
        disputed_exit_ids: set[int] = set()

        def _release_group(group_id: int) -> None:
            for idx, existing in enumerate(normalized_groups):
                if existing["group_id"] == group_id:
                    released = normalized_groups.pop(idx)
                    break
            else:
                return
            for trigger_id in released["entry"]:
                grouped_trigger_ids.discard(trigger_id)
                _mark_open_entry_or_unknown(
                    trigger_id,
                    trigger_has_identity=trigger_has_identity,
                    normalized_open_entries=normalized_open_entries,
                    normalized_unknown=normalized_unknown,
                )
                trigger_input = trigger_input_by_id.get(trigger_id)
                if trigger_input is not None:
                    carry_forward_entries[trigger_id] = trigger_input
            for trigger_id in released["exit"]:
                grouped_trigger_ids.discard(trigger_id)
                normalized_unknown.add(trigger_id)
                disputed_exit_ids.add(trigger_id)
                exit_claims.pop(trigger_id, None)

        chunk_index = 0
        if start_stage != "expand" and (settings.grouping_direct_enabled or start_stage in {"adjacent", "direct"}):
            while pending_triggers:
                chunk_index += 1
                # Reserve enough budget for at least one unseen trigger so a pile-up of
                # carried-forward open entries can never starve the loop of new triggers
                # to compare against (which would otherwise never terminate).
                next_frame_count = len(pending_triggers[0].get("frames") or [])
                carry_budget = max(max_images - next_frame_count, 0)
                chunk: list[dict[str, Any]] = []
                carry_image_count = 0
                for trigger_id in sorted(carry_forward_entries):
                    trigger_input = carry_forward_entries[trigger_id]
                    frame_count = len(trigger_input.get("frames") or [])
                    if chunk and carry_image_count + frame_count > carry_budget:
                        continue
                    chunk.append(trigger_input)
                    carry_image_count += frame_count
                current_image_count = carry_image_count
                while pending_triggers:
                    frame_count = len(pending_triggers[0].get("frames") or [])
                    if chunk and current_image_count + frame_count > max_images:
                        break
                    chunk.append(pending_triggers.pop(0))
                    current_image_count += frame_count
                chunks.append(chunk)

                trigger_notes: list[dict[str, Any]] = []
                image_urls: list[str] = []
                image_mapping: list[dict[str, Any]] = []
                for trigger_input in chunk:
                    note = {
                        "trigger_id": trigger_input["trigger_id"],
                        "trigger_time": trigger_input.get("trigger_time"),
                        "phone_entry_id": trigger_input.get("phone_entry_id"),
                        "credit_card_entry_id": trigger_input.get("credit_card_entry_id"),
                        "entry_source_type": trigger_input.get("entry_source_type"),
                        "image_numbers": [],
                    }
                    for frame in trigger_input.get("frames") or []:
                        if not isinstance(frame, Mapping):
                            continue
                        image_url = str(frame.get("image_url") or "").strip()
                        if not image_url or image_url in image_urls:
                            continue
                        image_urls.append(image_url)
                        image_number = len(image_urls)
                        note["image_numbers"].append(image_number)
                        image_mapping.append(
                            {
                                "image_number": image_number,
                                "trigger_id": int(trigger_input["trigger_id"]),
                                "frame_index": frame.get("index"),
                                "sample_time": frame.get("sample_time"),
                            }
                        )
                    trigger_notes.append(note)
                if not image_urls:
                    continue
                prompt = (
                    "You are grouping retail door trigger events into customer sessions. "
                    "The trigger list is in chronological order from earliest to latest. "
                    "Each trigger is a door-opening event. A trigger may be an entry or an exit. Do not assume every door-opening trigger is an entry. "
                    "Primary actor rule: a trigger's images can contain more than one person, for example a bystander walking past on the sidewalk, or a different "
                    "customer from another trigger crossing through the background. For each trigger, identify the primary actor: the person who is directly interacting "
                    "with the door, card reader, or QR scanner, or who is clearly the one passing through the doorway during that trigger's own frame sequence. Only the "
                    "primary actor determines this trigger's entry/exit label and identity. A person who merely appears somewhere in the background of this trigger's "
                    "images, without interacting with the door themselves, is not this trigger's subject even if you recognize them from another trigger; if you recognize "
                    "a background person as the subject of a different trigger, use that observation only to help label that other trigger, not this one. "
                    "Scene-consistency guard: before closing an entry with a candidate exit, check that the exit trigger's scene is actually consistent with the same "
                    "single customer, matching clothing, build, and carried items, and not a visibly different number of people or a different group entirely. "
                    "If the candidate exit shows a different number of people, unrelated new people, or no visible match to the entry customer's specific clothing, do not "
                    "force the pairing. Leave the entry in open_entries and the exit trigger in unknown instead of guessing. Never invent or assume clothing, color, or "
                    "item details that are not clearly visible in the specific images for that trigger. "
                    "Identity matching is the gate for grouping: two triggers may only be placed in the same group if you can visually confirm they show the same physical "
                    "person. Compare clothing color and pattern, pants/skirt color, shoes, bags or carried items, body shape and height, hair, and any other distinguishing "
                    "visual detail across the trigger images before deciding two triggers belong together. "
                    "Do not group two triggers together just because their timestamps or order look like a plausible entry-then-exit pair. Timing and order are supporting "
                    "evidence only, never a substitute for a visual identity match. If you cannot visually confirm the same person, do not form a group even if the timeline fits. "
                    "Direction rule: once you have visually confirmed a candidate match, use customer movement relative to the store entrance to label each trigger. "
                    "This camera has a fixed orientation: a customer facing right and walking to the right is an entry. A customer facing left and "
                    "walking to the left is an exit. A customer entering also faces toward the camera (front of their body/face visible); a customer "
                    "exiting has their back to the camera (only the back of their head and body visible). Use whichever of these two cues - left/right "
                    "movement or front/back facing - is clearer in the frames; they should agree. Judge this from the sequence of frames for that trigger, "
                    "not a single still frame - compare the person's position and facing direction across the frames to determine which way they are actually moving. "
                    "If clear walking direction conflicts with simple timestamp assumptions, prioritize the walking direction. "
                    "Identity rule: a trigger with phone_entry_id or credit_card_entry_id is a CONFIRMED entry. This is "
                    "authoritative - do not use walking direction to override it, question it, or reclassify it as exit. "
                    "Only use the walking-direction rule above to decide entry versus exit for a trigger that has neither "
                    "phone_entry_id nor credit_card_entry_id. "
                    "Do not route a trigger to unknown merely because it lacks phone_entry_id and credit_card_entry_id. A "
                    "trigger with no identity id is a completely normal, expected kind of entry and must be judged by the "
                    "exact same walking-direction and visual-matching standard as any other trigger. If its walking direction "
                    "clearly shows it entering and you can visually confirm the same person in a later exit trigger, return "
                    "it as a complete entry+exit group exactly as you would for an identity-bearing trigger - never default it "
                    "to unknown or open_entries just because the identity fields are empty. "
                    "Grouping rule: A complete session group must contain exactly one entry trigger and one or more later exit triggers, and every trigger in the group must "
                    "be a confirmed visual match of the same person. A trigger must never be both entry and exit in the same group. "
                    "Return confident complete entry+exit groups first even when other customers still have no visible exit yet. "
                    "If an entry customer has not exited yet, put that entry trigger in open_entries instead of creating an entry-only group. "
                    "Put exit-only and uncertain triggers into unknown. "
                    "If a customer has been inside for more than 1 hour with no matching exit, keep it in open_entries and mention the issue in notes. "
                    "If two triggers are visually confirmed as the same customer, the earlier trigger should normally be entry and the later trigger should normally be exit, "
                    "with walking direction used to break ties. "
                    "If door direction is visually ambiguous but the visual identity match is confirmed, prefer the chronological session pattern: earlier identity trigger "
                    "opens the session, later same-person trigger closes it. "
                    "Adjacency rule: most visits are short. When looking for an entry's exit, check the next one or two triggers immediately after it first, not just "
                    "distant ones later in the batch - a customer entering and leaving again within a couple of minutes is common and expected, not unusual. Do not "
                    "assume a nearby trigger must belong to a different customer just because it is close in time; visually compare it before ruling it out. "
                    "Full-sequence rule: a trigger's outcome must be judged from its whole image sequence, especially the last frame, not just the first frame or the "
                    "clearest one. If the person is near the door early in the sequence but is no longer visible by the last frame, they went through the door - use "
                    "the direction rule to decide whether that means they entered or exited. Do not conclude a trigger from a single frame in isolation. "
                    "Background-person rule: a trigger's frames can contain more than one person - a bystander, or a different customer passing through in the "
                    "background who is not this trigger's primary actor. If you recognize a customer from a different trigger in this batch appearing in the "
                    "background (for example, someone whose entry you already identified, now shown walking away), mention this in notes even though they remain "
                    "that other trigger's customer, not this trigger's - this can explain why an open entry has no exit trigger of its own. "
                    "Carry observation rule: for every grouped customer, describe what they visibly carry at entry and at exit. "
                    "Count bags, plastic bags, woven/reusable bags, backpacks, boxes, cartons, bottles, and loose items only when visibly held, worn, or moving with the person. "
                    "Record color, type, approximate size, count, and confidence. Use 0 count when the customer appears empty-handed. "
                    "Important: Do not create a separate group for every trigger, and do not create a group from two triggers that merely fit a plausible timeline. Only group "
                    "triggers when you have visually confirmed they show the same customer across time. "
                    "If the same customer appears in trigger 73 and later trigger 74, return entry [73], exit [74]. "
                    "If trigger 76 is an entry and trigger 77 is another entry before trigger 78 exits, return the complete matched pair and put still-waiting entries in open_entries. "
                    "If a trigger cannot be confidently and visually matched into a complete entry+exit pair and is not a likely open entry, put it in unknown. "
                    "Notes field rule: each string in notes must be a single finished conclusion about a specific trigger or group, written after you have already "
                    "decided - never your live reasoning process. Do not include self-corrections, hedging, or thinking-out-loud phrases such as 'wait', 'let me "
                    "check', 'hold on', 'actually', or 'let's re-verify'. If you are unsure, resolve the uncertainty internally first, then write only the final "
                    "answer you settled on. A note should read as a plain factual statement, not a narration of how you arrived at it. "
                    "Appearance field rule: for every trigger in this batch (grouped or not), give a SHORT, reusable description of its primary actor's "
                    "appearance - clothing top, clothing bottom, footwear, and any carried item, in one short phrase under 15 words. This description will be "
                    "reused later by a separate pass that will NOT have these images, so it must stand on its own: include only concrete, distinguishing "
                    "visual details (color, garment type, pattern) and never vague filler like 'a person' or 'normal clothes'. Also state your best judgment "
                    "of that trigger's own direction - entry, exit, or unclear if genuinely ambiguous - even when it has no phone_entry_id or "
                    "credit_card_entry_id and even if the trigger ends up in unknown. State this as a plain conclusion, not a hedge. "
                    "Return strict JSON only with schema: "
                    '{"groups":[{"entry":[integer],"exit":[integer],"confidence":number,"reason":string,'
                    '"entry_carry":{"bag_count":integer,"item_count":integer,"items":[{"type":string,"color":string,"size":string,"count":integer,"confidence":number}],"summary":string},'
                    '"exit_carry":{"bag_count":integer,"item_count":integer,"items":[{"type":string,"color":string,"size":string,"count":integer,"confidence":number}],"summary":string},'
                    '"carry_change_summary":string,"total_customer":integer}],'
                    '"open_entries":[integer],"unknown":[integer],"notes":[string],'
                    '"trigger_appearances":[{"trigger_id":integer,"direction":"entry"|"exit"|"unclear","description":string}]}. '
                    "Include one trigger_appearances entry per trigger in this batch, grouped or not. "
                    f"Batch: {json.dumps({'batch_id': batch_id, 'location_id': batch.get('location_id'), 'period_code': batch.get('period_code'), 'window_start': batch.get('window_start'), 'window_end': batch.get('window_end'), 'chunk': chunk_index}, default=str)}. "
                    f"Triggers: {json.dumps(trigger_notes, default=str)}. "
                    f"Image mapping: {json.dumps(image_mapping, default=str)}."
                )
                def _call_chunk_vision() -> tuple[dict[str, Any], dict[str, Any]] | None:
                    try:
                        result, meta = _call_grouping_vision(
                            db,
                            prompt=prompt,
                            image_urls=image_urls,
                            gemini_model_name=model_name,
                            gemini_resize_scale=resize_scale,
                            script_run_id=script_run_id,
                        )
                    except ProviderRefusalError:
                        # A rejection is not an unknown-customer result or a transient chunk failure.
                        raise
                    except Exception as exc:
                        # A truly empty/unparseable response (e.g. _extract_json_object's
                        # "did not contain a JSON object" on an empty completion) is provider
                        # flakiness, same in kind as the "everything dumped into unknown" case
                        # _grouping_chunk_response_is_visual_failure already retries for - but
                        # it raises instead of returning a result, so without this it never
                        # reached that retry loop at all and crashed the whole batch over one
                        # bad chunk response.
                        logger.warning(
                            "Grouping direct chunk vision call failed batch_id=%s chunk=%s: %s",
                            batch_id,
                            chunk_index,
                            exc,
                        )
                        return None
                    _record_grouping_cost(db, script_run_id, meta)
                    _persist_trigger_appearances(db, result, source="direct")
                    # Recorded here, not once after the retry loop below - a retried
                    # attempt is charged for real the moment it's made, so its meta
                    # must be captured immediately or that real cost goes missing
                    # from cost_details/gemini_meta.chunks (only the final attempt's
                    # meta would otherwise ever be appended).
                    raw_metas.append(meta)
                    return result, meta

                if chunk_index > 1:
                    # Spread chunk calls out a bit rather than firing them back-to-back -
                    # a suspected soft rate limit/throttle on the provider side seems to
                    # correlate with how many vision calls land in a short window.
                    time.sleep(_GROUPING_VISION_CALL_INTERVAL_SECONDS)

                call_result = _call_chunk_vision()
                retry_attempts = 0
                while (
                    (
                        call_result is None
                        or _grouping_chunk_response_is_visual_failure(call_result[0], chunk_trigger_count=len(chunk))
                    )
                    and retry_attempts < _GROUPING_CHUNK_RETRY_MAX_ATTEMPTS
                ):
                    retry_attempts += 1
                    time.sleep(_GROUPING_CHUNK_RETRY_INTERVAL_SECONDS)
                    call_result = _call_chunk_vision()
                if call_result is None:
                    # Every attempt failed outright (not just a bad-shaped answer) -
                    # fall through exactly like a persistent visual failure would:
                    # nothing resolved, everything in this chunk goes to unknown
                    # rather than crashing the batch over a provider that never
                    # managed a real response.
                    gemini_result = {
                        "groups": [],
                        "open_entries": [],
                        "unknown": [int(trigger_input["trigger_id"]) for trigger_input in chunk],
                        "notes": [
                            f"Vision call failed for all {retry_attempts + 1} attempt(s) on this chunk; nothing resolved."
                        ],
                    }
                    gemini_meta = {}
                else:
                    gemini_result, gemini_meta = call_result
                chunk_groups = gemini_result.get("groups") if isinstance(gemini_result.get("groups"), list) else []
                chunk_open_entries = gemini_result.get("open_entries") if isinstance(gemini_result.get("open_entries"), list) else []
                chunk_unknown = gemini_result.get("unknown") if isinstance(gemini_result.get("unknown"), list) else []
                chunk_grouped_trigger_ids: set[int] = set()
                # Pass 1: pure, order-independent filtering (no exit_claims/disputed_exit_ids
                # side effects yet) - just narrows chunk_groups down to structurally-plausible
                # candidates and looks up their trigger inputs.
                filtered_candidates: list[dict[str, Any]] = []
                for group in chunk_groups:
                    if not isinstance(group, Mapping):
                        continue
                    entry_ids = _group_trigger_id_list(group.get("entry"))
                    exit_ids = [trigger_id for trigger_id in _group_trigger_id_list(group.get("exit")) if trigger_id not in entry_ids]
                    if not entry_ids:
                        continue
                    entry_ids = entry_ids[:1]
                    if not exit_ids:
                        normalized_unknown.update(entry_ids)
                        continue

                    entry_trigger_id = entry_ids[0]

                    # trigger_id is assigned in the same chronological order as trigger_time,
                    # so a real exit can never have a smaller id than its own entry. This
                    # catches cases like the exit-precedes-entry mixup Gemini sometimes makes
                    # (e.g. matching an exit against a superficially similar person from an
                    # earlier, unrelated visit) without spending a verification call on it.
                    exit_ids = [exit_id for exit_id in exit_ids if exit_id > entry_trigger_id]
                    if not exit_ids:
                        _mark_open_entry_or_unknown(
                            entry_trigger_id,
                            trigger_has_identity=trigger_has_identity,
                            normalized_open_entries=normalized_open_entries,
                            normalized_unknown=normalized_unknown,
                        )
                        continue

                    # A visually confirmed entry without a phone/credit card id is still a
                    # real session - it just has no confirmed identity anchor. Rather than
                    # discarding it, form the group and carry that fact through to the
                    # confidence result and session so a reviewer can see it plainly.
                    entry_has_identity = trigger_has_identity.get(entry_trigger_id, False)

                    filtered_candidates.append(
                        {
                            "group": group,
                            "entry_ids": entry_ids,
                            "exit_ids": exit_ids,
                            "entry_trigger_id": entry_trigger_id,
                            "entry_has_identity": entry_has_identity,
                            "entry_trigger_input": trigger_input_by_id.get(entry_trigger_id),
                            "exit_trigger_inputs": [
                                trigger_input_by_id[e] for e in exit_ids if e in trigger_input_by_id
                            ],
                        }
                    )

                # Pass 2: every structurally-plausible match this chunk found gets
                # independently re-checked in ONE batched call instead of one call per
                # match - same evidence, same independent re-check as
                # _verify_gemini_grouping_match, just far fewer calls (see
                # _verify_gemini_grouping_matches_batch). A candidate pass 3 later throws
                # out for a dispute/conflict reason still gets verified here since that's
                # cheaper than a second round-trip just to avoid it.
                match_candidates = [
                    {
                        "match_number": index,
                        "entry": candidate["entry_trigger_input"],
                        "exit_triggers": candidate["exit_trigger_inputs"],
                    }
                    for index, candidate in enumerate(filtered_candidates)
                    if candidate["entry_trigger_input"] is not None and candidate["exit_trigger_inputs"]
                ]
                batch_verifications: dict[int, dict[str, Any]] = {}
                if match_candidates:
                    batch_verifications, batch_verification_meta = _verify_jev_direct_grouping_matches_batch(
                        db,
                        script_run_id,
                        match_candidates=match_candidates,
                        batch_id=batch_id,
                        location_id=int(batch["location_id"]),
                    )
                    if batch_verification_meta is not None:
                        verification_metas.append(batch_verification_meta)

                # Pass 3: sequential and stateful, in original chunk_groups order - this is
                # exactly the original single-pass logic's disputed/conflict/accept decisions,
                # just consuming a pre-fetched verification result instead of calling live.
                # Order matters here: an earlier candidate's acceptance (exit_claims) or
                # rejection (disputed_exit_ids) must be visible to a later one in this same
                # chunk, same as before.
                for index, candidate in enumerate(filtered_candidates):
                    group = candidate["group"]
                    entry_ids = candidate["entry_ids"]
                    exit_ids = candidate["exit_ids"]
                    entry_trigger_id = candidate["entry_trigger_id"]
                    entry_has_identity = candidate["entry_has_identity"]

                    # An exit that's already been fought over is permanently contested;
                    # don't spend another verification call re-litigating it.
                    if any(exit_id in disputed_exit_ids for exit_id in exit_ids):
                        normalized_unknown.update(exit_ids)
                        _mark_open_entry_or_unknown(
                            entry_trigger_id,
                            trigger_has_identity=trigger_has_identity,
                            normalized_open_entries=normalized_open_entries,
                            normalized_unknown=normalized_unknown,
                        )
                        notes.append(
                            f"Entry {entry_trigger_id} matched exit(s) {sorted(exit_ids)}, but that exit is already "
                            "disputed by another entry; held for review instead of guessing."
                        )
                        continue

                    # A brand-new conflict: some other entry already holds one of these exits.
                    # One exit trigger is one physical event, so it can only belong to one
                    # customer - pull the earlier group apart too rather than trust either.
                    conflicting_group_ids = {
                        exit_claims[exit_id]["group_id"] for exit_id in exit_ids if exit_id in exit_claims
                    }
                    if conflicting_group_ids:
                        conflicting_entries: list[int] = []
                        for conflicting_group_id in conflicting_group_ids:
                            conflicting_group = next(
                                (existing for existing in normalized_groups if existing["group_id"] == conflicting_group_id),
                                None,
                            )
                            if conflicting_group:
                                conflicting_entries.extend(conflicting_group["entry"])
                            _release_group(conflicting_group_id)
                        normalized_unknown.update(exit_ids)
                        disputed_exit_ids.update(exit_ids)
                        _mark_open_entry_or_unknown(
                            entry_trigger_id,
                            trigger_has_identity=trigger_has_identity,
                            normalized_open_entries=normalized_open_entries,
                            normalized_unknown=normalized_unknown,
                        )
                        notes.append(
                            f"Conflicting exit claim: entries {sorted(set(conflicting_entries + [entry_trigger_id]))} all "
                            f"matched exit(s) {sorted(exit_ids)}; held for review instead of guessing which is correct."
                        )
                        continue

                    if candidate["entry_trigger_input"] is None or not candidate["exit_trigger_inputs"]:
                        verification: dict[str, Any] = {
                            "confidence": None,
                            "error": "Entry or exit trigger data was not available for verification.",
                        }
                    else:
                        verification = batch_verifications.get(index) or {
                            "confidence": None,
                            "error": "Verification call failed or returned no result for this match.",
                        }

                    # Do not accept an unverified direct proposal when Jev is unavailable.
                    verification_confidence = verification["confidence"]
                    if (
                        verification_confidence is None
                        or verification_confidence < _VERIFICATION_MATCH_CONFIDENCE_THRESHOLD
                    ):
                        normalized_unknown.update(exit_ids)
                        _mark_open_entry_or_unknown(
                            entry_trigger_id,
                            trigger_has_identity=trigger_has_identity,
                            normalized_open_entries=normalized_open_entries,
                            normalized_unknown=normalized_unknown,
                        )
                        verification_label = "unavailable" if verification_confidence is None else f"{verification_confidence:.2f}"
                        notes.append(
                            f"Verification rejected match between entry {entry_trigger_id} and exit(s) {sorted(exit_ids)}: "
                            f"match probability was {verification_label}; requires the "
                            f"{_VERIFICATION_MATCH_CONFIDENCE_THRESHOLD:.2f} bar."
                        )
                        continue

                    chunk_grouped_trigger_ids.update(entry_ids)
                    chunk_grouped_trigger_ids.update(exit_ids)
                    grouped_trigger_ids.update(entry_ids)
                    grouped_trigger_ids.update(exit_ids)
                    # An entry carried forward from an earlier chunk may only now be closing;
                    # drop it from open/unknown so it doesn't also linger in those buckets.
                    normalized_open_entries.difference_update(entry_ids)
                    normalized_open_entries.difference_update(exit_ids)
                    normalized_unknown.difference_update(entry_ids)
                    normalized_unknown.difference_update(exit_ids)
                    this_group_id = next_group_id
                    next_group_id += 1
                    normalized_groups.append(
                        {
                            "group_id": this_group_id,
                            "entry": entry_ids,
                            "exit": exit_ids,
                            "score": _coerce_number(group.get("confidence"), 0.0),
                            "reason": str(group.get("reason") or "gemini_grouping_direct"),
                            "entry_carry": group.get("entry_carry") if isinstance(group.get("entry_carry"), Mapping) else None,
                            "exit_carry": group.get("exit_carry") if isinstance(group.get("exit_carry"), Mapping) else None,
                            "carry_change_summary": str(group.get("carry_change_summary") or ""),
                            "total_customer": _coerce_int(group.get("total_customer"), 0),
                            "source": "gemini_grouping_direct",
                            "chunk": chunk_index,
                            "verified": (
                                verification_confidence is not None
                                and verification_confidence >= _VERIFICATION_MATCH_CONFIDENCE_THRESHOLD
                            ),
                            "verification": verification,
                            "entry_has_identity": entry_has_identity,
                        }
                    )
                    for exit_id in exit_ids:
                        exit_claims[exit_id] = {"group_id": this_group_id}
                for trigger_id in _group_trigger_id_list(chunk_open_entries):
                    if trigger_id in grouped_trigger_ids:
                        continue
                    _mark_open_entry_or_unknown(
                        trigger_id,
                        trigger_has_identity=trigger_has_identity,
                        normalized_open_entries=normalized_open_entries,
                        normalized_unknown=normalized_unknown,
                    )
                normalized_unknown.update(_group_trigger_id_list(chunk_unknown))
                if isinstance(gemini_result.get("notes"), list):
                    notes.extend(str(note) for note in gemini_result.get("notes") or [])
                chunk_results.append(
                    {
                        "chunk": chunk_index,
                        "trigger_ids": [int(trigger["trigger_id"]) for trigger in chunk],
                        "image_count": len(image_urls),
                        "image_mapping": image_mapping,
                        "raw_result": gemini_result,
                        "grouped_trigger_ids": sorted(chunk_grouped_trigger_ids),
                    }
                )

                # Only triggers the model just reconfirmed as open_entries get another look in
                # a later chunk; anything grouped or marked unknown this round is final and is
                # dropped from the carry-forward set (an "all unknown" chunk simply stops there
                # instead of being retried). A customer who genuinely hasn't exited yet would
                # otherwise get re-sent at full image cost into every remaining chunk of the
                # batch - cutting it off once real trigger-clock time has moved more than
                # open_entry_max_wait past its own entry time lets prepare_due_grouping_batches'
                # cross-batch carryover pick it back up in a later scheduled batch instead.
                next_trigger_time = _coerce_datetime_value(pending_triggers[0].get("trigger_time")) if pending_triggers else None
                chunk_ids = {int(trigger_input["trigger_id"]) for trigger_input in chunk}
                for trigger_id in chunk_ids:
                    if trigger_id in normalized_open_entries:
                        keep_carrying = True
                        if next_trigger_time is not None:
                            entry_trigger_time = _coerce_datetime_value(trigger_input_by_id[trigger_id].get("trigger_time"))
                            if entry_trigger_time is not None and next_trigger_time - entry_trigger_time > open_entry_max_wait:
                                keep_carrying = False
                        if keep_carrying:
                            carry_forward_entries[trigger_id] = trigger_input_by_id[trigger_id]
                        else:
                            carry_forward_entries.pop(trigger_id, None)
                    else:
                        carry_forward_entries.pop(trigger_id, None)
        elif start_stage != "expand":
            # Temporary diagnostic bypass (grouping_direct_enabled=False) - skip
            # the chunk-scan stage entirely; everything adjacent didn't resolve
            # falls straight through to repair instead. Identity-bearing pending
            # entries go to open_entries (a confirmed entry with no exit found
            # yet); everything else falls into the existing unknown fallback
            # below, same as any trigger direct itself never resolved.
            for pending_trigger in pending_triggers:
                pending_trigger_id = int(pending_trigger["trigger_id"])
                if trigger_has_identity.get(pending_trigger_id):
                    normalized_open_entries.add(pending_trigger_id)
            notes.append(
                "grouping_direct was temporarily disabled for this batch; "
                f"{len(pending_triggers)} trigger(s) left by adjacent were passed straight to repair."
            )

        checkpoint("direct", groups=normalized_groups,
                   remaining_trigger_ids=[int(row["trigger_id"]) for row in expand_trigger_inputs
                                          if int(row["trigger_id"]) not in grouped_trigger_ids],
                   notes=notes, issues=sorted(issue_trigger_ids), open_entries=sorted(normalized_open_entries),
                   unknown=sorted(normalized_unknown), adjacent_script_run_id=adjacent_script_run_id,
                   direct_script_run_id=seed.get("direct_script_run_id") if start_stage == "expand" and seed else script_run_id)
        from . import grouping_expand
        expand_groups, expand_diagnostics, expand_notes = grouping_expand.run(
            db, batch_id=batch_id, location_id=int(batch["location_id"]),
            triggers=expand_trigger_inputs, groups=normalized_groups,
            window_end=batch["window_end"], excluded_ids=issue_trigger_ids)
        normalized_groups.extend(expand_groups)
        notes.extend(expand_notes)
        for expanded in expand_groups:
            matched_ids = set(expanded["entry"] + expanded["exit"])
            grouped_trigger_ids.update(matched_ids)
            normalized_open_entries.difference_update(matched_ids)
            normalized_unknown.difference_update(matched_ids)

        all_trigger_ids = [int(item["trigger_id"]) for item in items if item.get("trigger_id") is not None]
        non_customer_trigger_ids = repositories.list_confirmed_non_customer_trigger_ids(db, all_trigger_ids)
        all_trigger_ids = [value for value in all_trigger_ids if value not in non_customer_trigger_ids]
        normalized_open_entries.difference_update(non_customer_trigger_ids)
        normalized_unknown = {
            trigger_id
            for trigger_id in (list(normalized_unknown) + all_trigger_ids)
            if trigger_id not in grouped_trigger_ids
            and trigger_id not in non_customer_trigger_ids
            and trigger_id not in normalized_open_entries
            and trigger_id not in issue_trigger_ids
        }
        total_image_count = sum(len(trigger.get("frames") or []) for trigger in trigger_inputs)
        cost_details = [_usage_cost_for_call_meta(meta)[1] for meta in raw_metas]
        verification_cost_details = [_usage_cost_for_call_meta(meta)[1] for meta in verification_metas]
        grouping_summary = {
            "batch_id": batch_id,
            "location_id": int(batch["location_id"]),
            "period_code": batch.get("period_code"),
            "window_start": batch.get("window_start").isoformat() if hasattr(batch.get("window_start"), "isoformat") else batch.get("window_start"),
            "window_end": batch.get("window_end").isoformat() if hasattr(batch.get("window_end"), "isoformat") else batch.get("window_end"),
            "groups": normalized_groups,
            "open_entries": sorted(normalized_open_entries),
            "unknown": sorted(normalized_unknown),
            "excluded_non_customer_trigger_ids": sorted(non_customer_trigger_ids),
            "issues": sorted(issue_trigger_ids),
            "frame_retrieval_issue_trigger_ids": sorted(frame_retrieval_issue_trigger_ids),
            "notes": notes,
            "stage_checkpoints": checkpoints,
            "rerun_start_stage": start_stage,
            "diagnostics": {
                "mode": _grouping_model_name_label(db),
                "temporary_runpod_grouping_disabled": True,
                "model": _current_grouping_model_name(db, model_name),
                "image_resize_scale": resize_scale,
                "max_frames_per_trigger": _grouping_frames_per_trigger(db),
                "max_images_per_request": max_images,
                "chunk_count": len(chunks),
                "trigger_count": len(all_trigger_ids),
                "image_count": total_image_count,
                "chunks": chunk_results,
                "cost_details": cost_details,
                "verification_cost_details": verification_cost_details,
                "issue_trigger_ids": sorted(issue_trigger_ids),
                "adjacent_matched_groups": len(adjacent_groups),
                "expand": expand_diagnostics,
            },
        }
        return grouping_summary, {
            "provider": _current_grouping_provider_tag(db),
            "model": _current_grouping_model_name(db, model_name),
            "image_resize_scale": resize_scale,
            "chunk_count": len(chunks),
            "image_count": total_image_count,
            "chunks": raw_metas,
        }, script_run_id
    except Exception as exc:
        repositories.finish_script_run(
            db,
            script_run_id,
            status="failed",
            # Preserves whatever _call_vision_with_retry already
            # incrementally persisted for earlier chunks in this same loop,
            # instead of hardcoding "" and losing every already-completed
            # (and billed) call the moment a later chunk fails.
            stdout_log=repositories.merge_script_run_stdout_fields(db, script_run_id, {}),
            stderr_log=str(exc),
        )
        raise


def _run_confidence_after_grouping_success(db: Session, *, batch_id: int) -> dict[str, Any]:
    deleted_count = repositories.delete_filter_confidence_results_for_batch(db, batch_id)
    try:
        result = run_theft_confidence_for_grouping_batch(db, batch_id=batch_id)
        return {
            "status": "success",
            "deleted_previous_confidence_result_count": deleted_count,
            **result,
        }
    except Exception as exc:
        logger.exception("Theft confidence failed immediately after grouping batch_id=%s", batch_id)
        try:
            batch = repositories.get_grouping_batch(db, batch_id)
            repositories.upsert_filter_confidence_result(
                db,
                batch_id=batch_id,
                group_key="__error__",
                location_id=int(batch.get("location_id") or 0),
                score=0,
                need_deep_analysis=False,
                reason="confidence_error",
                factor_payload={"error": str(exc), "source": "grouping_completion"},
            )
        except Exception:
            logger.exception("Could not persist immediate confidence error for batch_id=%s", batch_id)
        return {
            "status": "failed",
            "batch_id": batch_id,
            "deleted_previous_confidence_result_count": deleted_count,
            "error": str(exc),
        }


def start_grouping_analysis_job(job: GroupingAnalysisQueued) -> ScriptExecutionResult:
    db = TransactionalSessionLocal()
    try:
        repositories.update_grouping_batch(
            db,
            job.batch_id,
            {
                "status": "running",
                "started_at": datetime.now(UTC),
                "manifest_url": job.manifest_url,
                "manifest_object_key": job.manifest_object_key,
            },
        )
        processing_count = repositories.mark_grouping_batch_frame_assets_processing(db, job.batch_id)
        logger.info("Marked grouping frame assets processing batch_id=%s count=%s", job.batch_id, processing_count)
        # script_run_id (for the direct stage) is created inside this call, only after
        # Stage 1 adjacent checking has already run and created its own script_run -
        # see _run_gemini_grouping_for_batch.
        grouping_summary, gemini_meta, script_run_id = _run_gemini_grouping_for_batch(db, batch_id=job.batch_id)
        redesigned = grouping_summary.get("architecture") == "jev-sliding-v1"
        _persist_grouping_items_from_summary(db, batch_id=job.batch_id, grouping_summary=grouping_summary)
        processed_count = repositories.mark_grouping_batch_frame_assets_processed(db, job.batch_id)
        logger.info("Marked grouping frame assets processed batch_id=%s count=%s", job.batch_id, processed_count)
        open_count = repositories.mark_grouping_batch_frame_assets_retrieved(
            db,
            job.batch_id,
            error=None,
        )
        logger.info("Kept unresolved grouping frame assets reusable batch_id=%s count=%s", job.batch_id, open_count)
        repositories.update_grouping_batch(
            db,
            job.batch_id,
            {
                "status": "success",
                "result_payload": grouping_summary,
                "issue_reason": None,
                "finished_at": datetime.now(UTC),
            },
        )
        repositories.assign_script_run_runner_job(
            db,
            script_run_id,
            runner_job_id=None,
            runner_payload={
                "batch_id": job.batch_id,
                "location_id": job.location_id,
                "period_code": job.period_code,
                "window_start": job.window_start.isoformat(),
                "window_end": job.window_end.isoformat(),
                "manifest_object_key": job.manifest_object_key,
                "manifest_url": job.manifest_url,
                "provider": gemini_meta.get("provider") if redesigned else _current_grouping_provider_tag(db),
                "model": gemini_meta.get("model") if redesigned else _current_grouping_model_name(db, settings.grouping_gemini_model),
                "mode": "jev-sliding-v1" if redesigned else _grouping_model_name_label(db),
            },
        )
        repositories.finish_script_run(
            db,
            script_run_id,
            status="success",
            # Merges into the "calls" already incrementally persisted by
            # _call_vision_with_retry (each chunk's own attempt(s)) as the
            # chunk-scan loop ran, instead of replacing them.
            stdout_log=repositories.merge_script_run_stdout_fields(
                db,
                script_run_id,
                {
                    "grouping_summary": grouping_summary,
                    "gemini_meta": _compact_gemini_meta_for_log(gemini_meta),
                    "confidence_result": {
                        "status": "queued",
                        "message": "Theft confidence worker will process this successful grouping batch.",
                    },
                },
            ),
            stderr_log="",
        )
        return ScriptExecutionResult(
            script_run_id=script_run_id,
            runner_job_id=None,
            script_name="grouping",
            model_name=("openrouter-" + str(gemini_meta["model"]).removeprefix("typesafe/") + "_grouping_summary") if redesigned else _grouping_model_name_label(db),
            status="success",
            command=["tds_api_gemini", "grouping"],
            stdout=json.dumps(grouping_summary, default=str),
            stderr="",
        )
    except Exception as exc:
        try:
            repositories.mark_grouping_batch_frame_assets_retrieved(
                db,
                job.batch_id,
                error=f"Gemini grouping failed: {exc}",
            )
        except Exception:
            logger.exception("Could not restore grouping frame assets after Gemini failure batch_id=%s", job.batch_id)
        if "script_run_id" in locals():
            repositories.finish_script_run(
                db,
                script_run_id,
                status="failed",
                # Preserves whatever _call_vision_with_retry already
                # incrementally persisted into "calls" for this run - this
                # used to hardcode "" here, wiping out every already-completed
                # (and billed) call's request/response the moment the batch
                # failed for any reason, including a manual Stop.
                stdout_log=repositories.merge_script_run_stdout_fields(db, script_run_id, {}),
                stderr_log=str(exc),
            )
        repositories.update_grouping_batch(
            db,
            job.batch_id,
            {
                "status": "issue",
                "issue_reason": str(exc),
                "finished_at": datetime.now(UTC),
            },
        )
        raise
    finally:
        db.close()


def _refresh_grouping_item_frame_payloads(db: Session, *, batch: Mapping[str, Any]) -> int:
    location_id = int(batch["location_id"])
    window_start = batch.get("window_start")
    window_end = batch.get("window_end")
    if window_start is None or window_end is None:
        return 0
    existing_items = repositories.list_grouping_items(db, int(batch["id"]))
    existing_trigger_ids = {
        int(item["trigger_id"])
        for item in existing_items
        if item.get("trigger_id") is not None
    }
    if not existing_trigger_ids:
        return 0
    frame_assets = repositories.list_trigger_frame_assets_for_window(
        db,
        location_id=location_id,
        window_start=window_start,
        window_end=window_end,
    )
    refreshed_count = 0
    for row in frame_assets:
        trigger_id = int(row["trigger_id"])
        # Used to skip any trigger_id not already in existing_trigger_ids,
        # which meant a trigger that only just became 'retrieved' in this
        # window - including one a stale-open-entry reset just made eligible
        # again - could never actually join the batch: it has no
        # filter_grouping_item row yet either, so a retry could never
        # reconsider it. upsert_grouping_item() below creates the row fresh
        # when it doesn't exist, so letting new trigger_ids through here too
        # is safe.
        frames = _first_trigger_frame_payload(_frame_urls_from_trigger_frame_asset(row))
        if not frames:
            continue
        repositories.upsert_grouping_item(
            db,
            batch_id=int(batch["id"]),
            trigger_id=trigger_id,
            video_asset_id=None,
            group_key=None,
            role="unknown",
            status="pending",
            frame_payload={"frames": frames},
            result_payload=None,
        )
        refreshed_count += 1
    return refreshed_count


# A batch stuck in pending/dispatching/running for longer than this is treated
# as orphaned (e.g. a container killed mid-run by a deploy) rather than
# genuinely in progress, so the retry button doesn't stay permanently disabled.
_GROUPING_BATCH_STALE_MINUTES = 45


def _grouping_batch_age_minutes(batch: dict[str, Any]) -> float | None:
    anchor = _coerce_datetime_value(
        batch.get("started_at") or batch.get("updated_at") or batch.get("created_at")
    )
    if anchor is None:
        return None
    if anchor.tzinfo is None:
        anchor = anchor.replace(tzinfo=UTC)
    return max(0.0, (datetime.now(UTC) - anchor).total_seconds() / 60.0)


def _grouping_batch_is_stale(batch: dict[str, Any]) -> bool:
    age_minutes = _grouping_batch_age_minutes(batch)
    return age_minutes is not None and age_minutes >= _GROUPING_BATCH_STALE_MINUTES


def retry_grouping_batch_now(db: Session, *, batch_id: int, start_stage: str = "adjacent") -> dict[str, Any]:
    # Theft-confidence analysis reads this batch's result_payload once into
    # memory, then spends minutes looping over it group-by-group calling AI
    # models. A retry resets result_payload and deletes confidence results
    # instantly - if that happens while a confidence run for this exact batch
    # is still mid-loop, the still-running loop has no idea and keeps writing
    # confidence rows for groups the batch no longer has, minutes after the
    # retry already "cleaned up." Taking the same lock the confidence job
    # holds for its whole run closes that race: either nothing is running
    # (lock free, retry proceeds) or something is (fail fast instead of
    # quietly corrupting its output).
    lock_conn = _try_acquire_theft_confidence_lock(batch_id, wait_seconds=0)
    if lock_conn is None:
        raise ValueError(
            f"Theft-confidence analysis is still running for grouping batch {batch_id} - try retrying again shortly."
        )
    try:
        return _retry_grouping_batch_now_locked(db, batch_id=batch_id, start_stage=start_stage)
    finally:
        _release_theft_confidence_lock(lock_conn, batch_id)


def _retry_grouping_batch_now_locked(db: Session, *, batch_id: int, start_stage: str = "adjacent") -> dict[str, Any]:
    from . import grouping_rerun, grouping_matching_settings

    grouping_rerun.validate_stage(start_stage)
    batch = repositories.get_grouping_batch(db, batch_id)
    rerun_payload = grouping_rerun.prepare(db, batch, start_stage, architecture=grouping_matching_settings.load(db).architecture)
    status = str(batch.get("status") or "").strip().lower()
    # A stage's own script_run row (adjacent/direct/repair) can be left stuck
    # at 'running' forever if its dispatch subprocess was force-killed rather
    # than exiting cleanly (SIGKILL never runs the batch's own except-
    # handling) - clear those out unconditionally before anything else below
    # can mistake one for a genuinely still-in-progress run.
    cleared_script_run_count = repositories.mark_running_grouping_script_runs_as_failed(db, batch_id)
    if cleared_script_run_count:
        logger.warning(
            "Marked %s stuck 'running' script_run row(s) as 'failed' for grouping batch_id=%s before retrying",
            cleared_script_run_count,
            batch_id,
        )
    if status in {"pending", "dispatching", "running"}:
        if not _grouping_batch_is_stale(batch):
            raise ValueError(f"Grouping batch {batch_id} is {status or 'unknown'} and cannot be rerun yet.")
        if repositories.has_active_remote_analysis_script_run(db, script_names=["grouping"]):
            raise ValueError(
                f"Grouping batch {batch_id} looks stale, but a grouping job is still actively running - wait for it to finish."
            )
        logger.warning(
            "Auto-recovering stale grouping batch batch_id=%s status=%s age_minutes=%.1f "
            "(no active grouping job found - likely orphaned by an interrupted deploy)",
            batch_id,
            status,
            _grouping_batch_age_minutes(batch) or -1.0,
        )
        batch = repositories.update_grouping_batch(
            db,
            batch_id,
            {
                "status": "failed",
                "issue_reason": (
                    f"Auto-recovered: batch was stuck in '{status}' for over "
                    f"{_GROUPING_BATCH_STALE_MINUTES} minutes with no active grouping job."
                ),
                "finished_at": datetime.now(UTC),
            },
        )
        status = str(batch.get("status") or "").strip().lower()
    if status not in {"success", "failed", "issue", "missed", "avoid", "cancel", "canceled", "cancelled"}:
        raise ValueError(f"Grouping batch {batch_id} is {status or 'unknown'} and cannot be rerun.")
    if repositories.count_grouping_items(db, batch_id) == 0:
        # A 'missed'/'avoid' placeholder batch (prepare_due_grouping_batches)
        # used to never get any filter_grouping_item rows at all - and a batch
        # that started that way and was already retried once before that was
        # fixed can just as easily be sitting at 'issue' now, its status label
        # no longer showing where the problem came from. Before giving up,
        # try once to link whatever's currently ready for this batch's own
        # window - the same discovery Run By Time Range uses - so an
        # already-existing empty batch like this gets fixed retroactively
        # too, not just ones created after this existed.
        # Scoped by window in SQL, NOT a flat location-wide "oldest N" list
        # filtered client-side afterward - the latter silently drops anything
        # past its cap once the location's overall ready-but-unlinked backlog
        # exceeds it, even when this exact window is nowhere near that cap.
        # Confirmed live: 19 clearly-eligible, fully unlinked triggers inside
        # this batch's own window were invisible until this was fixed.
        window_ready_assets = _filter_motion_sensor_ready_assets(
            db,
            repositories.list_ready_trigger_frame_assets_in_window(
                db,
                location_id=int(batch["location_id"]),
                window_start=batch["window_start"],
                window_end=batch["window_end"],
            ),
        )
        linked_count = _link_ready_triggers_into_batch(
            db,
            batch_id=batch_id,
            window_start=batch["window_start"],
            window_end=batch["window_end"],
            ready_assets=window_ready_assets,
        )
        if linked_count:
            logger.warning(
                "Linked %s previously-missing trigger(s) into grouping batch_id=%s before retrying",
                linked_count,
                batch_id,
            )
    if repositories.count_grouping_items(db, batch_id) == 0:
        raise ValueError(
            f"Grouping batch {batch_id} has no linked triggers (none are currently ready either), so it can't be "
            "retried - retrying would only repeat the same 'No trigger frame images are available' failure."
        )
    # Ignore any OTHER batch that's itself stale rather than genuinely active -
    # otherwise one orphaned batch (e.g. stuck since before this recovery
    # logic existed, and nobody's retried it yet) permanently blocks retrying
    # every other one too, since this check would never see an "all clear".
    active_batches = [
        row
        for row in repositories.list_running_grouping_batches(db)
        if int(row["id"]) != batch_id and not _grouping_batch_is_stale(row)
    ]
    if active_batches or repositories.has_active_remote_analysis_script_run(db, script_names=["grouping"]):
        raise ValueError("Grouping is already dispatching or running.")

    reset_details = _reset_grouping_batch_for_requeue(
        db,
        batch_id=batch_id,
        batch=batch,
        issue_reason_for_frame_assets="Rerun queued for grouping batch.",
        allow_adjacent_resume=False,
        rerun_payload=rerun_payload,
    )
    return {
        "ok": True,
        "batch_id": batch_id,
        "status": "pending",
        "queued": True,
        "message": f"Grouping batch queued: {' -> '.join(grouping_rerun.STAGES[grouping_rerun.STAGES.index(start_stage):])}.",
        "start_stage": start_stage,
        **reset_details,
    }


def _reset_grouping_batch_for_requeue(
    db: Session,
    *,
    batch_id: int,
    batch: dict[str, Any],
    issue_reason_for_frame_assets: str,
    allow_adjacent_resume: bool = True,
    rerun_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Shared tail of both the manual stale-retry path and the grouping
    worker's own force-kill recovery (see force_recover_killed_grouping_batch)
    - requires the batch to already be in a terminal status (reset_grouping_
    batch_for_retry only accepts success/failed/issue/cancel*).

    allow_adjacent_resume=False (only ever passed by the manual Retry path,
    _retry_grouping_batch_now_locked) stashes a marker in the freshly-reset
    batch's own result_payload so _run_gemini_grouping_for_batch knows to
    force a fresh adjacent run instead of transparently resuming a prior
    success (see _find_resumable_adjacent_result) - a deliberate human Retry
    should always mean a real rerun, not a silent reuse of old work. The
    worker's own automatic force-kill recovery leaves this True, since that
    case is exactly what the checkpoint was built for.
    """
    repositories.mark_grouping_batch_frame_assets_retrieved(
        db,
        batch_id,
        error=issue_reason_for_frame_assets,
    )
    reset_issue_count = 0
    batch_location_id = batch.get("location_id")
    if batch_location_id is not None:
        reset_issue_count = repositories.reset_recoverable_issue_frame_assets_for_window(
            db,
            location_id=int(batch_location_id),
            start_time=batch.get("window_start"),
            end_time=batch.get("window_end"),
        )
    deleted_confidence_count = repositories.delete_filter_confidence_results_for_batch(db, batch_id)
    reset_batch = repositories.reset_grouping_batch_for_retry(db, batch_id)
    if not allow_adjacent_resume or rerun_payload:
        reset_batch = repositories.update_grouping_batch(db, batch_id, {"result_payload": rerun_payload or {"resume_allowed": False}})
    refreshed_count = _refresh_grouping_item_frame_payloads(db, batch=batch)
    # reset_grouping_batch_for_retry's own UPDATE only matches a fixed list of
    # statuses - if the batch's actual status isn't in that list (confirmed
    # live: 'missed'/'avoid' were added to filter_grouping_batch.status well
    # after that WHERE clause was written, and never backfilled into it), the
    # UPDATE silently affects 0 rows and the batch is left exactly as it was.
    # Without this check, the caller still reported "queued for background
    # rerun" regardless - a batch stuck at 'missed' looked successfully
    # retried forever while nothing had actually changed.
    if str((reset_batch or {}).get("status") or "").strip().lower() != "pending":
        raise ValueError(
            f"Grouping batch {batch_id} could not be reset to 'pending' from its current status "
            f"{(batch.get('status'))!r} - reset_grouping_batch_for_retry's allowed-status list may need "
            "this status added."
        )
    return {
        "refreshed_frame_payload_count": refreshed_count,
        "deleted_confidence_result_count": deleted_confidence_count,
        "reset_issue_frame_asset_count": reset_issue_count,
    }


def force_recover_killed_grouping_batch(db: Session, *, batch_id: int) -> dict[str, Any]:
    """Called by the grouping worker immediately after it force-kills a
    batch's dispatch subprocess for running past grouping_stale_process_seconds
    (see grouping_worker.py's _kill_stale_jobs). Unlike retry_grouping_batch_now,
    this doesn't wait for the batch to also cross the age-based staleness
    threshold (_GROUPING_BATCH_STALE_MINUTES) - the worker already knows for a
    fact the process just died uncleanly, so there's nothing to wait for.
    Requeues the batch straight back to 'pending' so the very next dispatch
    poll (a few seconds later) picks it up again, instead of it sitting
    invisible at 'running' until someone notices and clicks Retry.
    """
    # A short wait, not 0 - if the lock is orphaned (its holder was just
    # SIGKILLed, never ran its own release_lock() cleanup), MySQL usually
    # detects the dead connection and releases it within a few seconds. This
    # is called every poll now (see grouping_worker.py's
    # _recover_orphaned_batches), so a still-held lock here just means the
    # next poll's attempt gets another few seconds' chance instead of never
    # being retried at all.
    lock_conn = _try_acquire_theft_confidence_lock(batch_id, wait_seconds=5)
    if lock_conn is None:
        logger.warning(
            "Could not force-recover killed grouping batch_id=%s - theft confidence lock is held for it "
            "(will retry next poll)",
            batch_id,
        )
        return {"ok": False, "batch_id": batch_id, "reason": "theft_confidence_lock_held"}
    try:
        batch = repositories.get_grouping_batch(db, batch_id)
        status = str(batch.get("status") or "").strip().lower()
        if status not in {"pending", "dispatching", "running"}:
            return {"ok": False, "batch_id": batch_id, "reason": f"batch status is {status!r}, nothing to recover"}
        issue_reason = (
            f"Auto-recovered: dispatch process was force-killed after running past "
            f"{settings.grouping_stale_process_seconds}s with no progress."
        )
        repositories.mark_running_grouping_script_runs_as_failed(db, batch_id)
        repositories.update_grouping_batch(
            db,
            batch_id,
            {"status": "failed", "issue_reason": issue_reason, "finished_at": datetime.now(UTC)},
        )
        reset_details = _reset_grouping_batch_for_requeue(
            db,
            batch_id=batch_id,
            batch=batch,
            issue_reason_for_frame_assets=issue_reason,
        )
        logger.warning(
            "Force-recovered killed grouping batch_id=%s - requeued to pending %s", batch_id, reset_details
        )
        return {"ok": True, "batch_id": batch_id, "status": "pending", **reset_details}
    finally:
        _release_theft_confidence_lock(lock_conn, batch_id)


def _finalize_remote_grouping_script_run(
    db: Session,
    *,
    script_run: dict[str, Any],
    remote_result: RemoteRunnerResult,
) -> ScriptExecutionResult:
    if (
        str(script_run.get("status") or "").strip().lower() != "running"
        and not _script_run_was_stale_timeout_forced(script_run)
    ):
        return ScriptExecutionResult(
            script_run_id=int(script_run["id"]),
            runner_job_id=str(script_run.get("runner_job_id") or ""),
            script_name="grouping",
            model_name=script_run.get("model_name"),
            status=str(script_run.get("status") or "success"),
            command=["runpod_serverless", "grouping"],
            stdout=str(script_run.get("stdout_log") or ""),
            stderr=str(script_run.get("stderr_log") or ""),
            message="Runpod callback already processed for this script run.",
        )
    script_run_id = int(script_run["id"])
    runner_payload = dict(script_run.get("runner_payload") or {})
    batch_id = int(runner_payload["batch_id"]) if runner_payload.get("batch_id") is not None else None
    remote_status = "success" if remote_result.status == "success" else "failed"
    repositories.finish_script_run(
        db,
        script_run_id,
        status=remote_status,
        stdout_log=remote_result.stdout,
        stderr_log=remote_result.stderr,
    )
    _record_remote_runner_cost(db, script_run_id, remote_result)
    result = ScriptExecutionResult(
        script_run_id=script_run_id,
        runner_job_id=str(script_run.get("runner_job_id") or ""),
        script_name="grouping",
        model_name=script_run.get("model_name"),
        status=remote_status,
        command=["runpod_serverless", "grouping"],
        stdout=remote_result.stdout,
        stderr=remote_result.stderr,
    )
    if batch_id is None:
        return result
    grouping_summary, grouping_summary_fetch_error = _resolve_grouping_summary_from_remote_result(remote_result)
    repositories.update_grouping_batch(
        db,
        batch_id,
        {
            "status": remote_status,
            "result_payload": grouping_summary,
            "issue_reason": remote_result.stderr if remote_status != "success" else grouping_summary_fetch_error,
            "finished_at": datetime.now(UTC),
        },
    )
    if remote_status != "success":
        try:
            restored_count = repositories.mark_grouping_batch_frame_assets_retrieved(
                db,
                batch_id,
                error=remote_result.stderr or "Grouping RunPod job failed.",
            )
            logger.info("Restored grouping frame assets after failure batch_id=%s count=%s", batch_id, restored_count)
        except Exception:
            logger.exception("Could not restore grouping frame assets after failure batch_id=%s", batch_id)
        return result
    _persist_grouping_items_from_summary(db, batch_id=batch_id, grouping_summary=grouping_summary)
    from . import grouping_result_summary
    grouping_result_summary.refresh_completed_batch(db, repositories.get_grouping_batch(db, batch_id))
    try:
        processed_count = repositories.mark_grouping_batch_frame_assets_processed(db, batch_id)
        logger.info("Marked grouping frame assets processed batch_id=%s count=%s", batch_id, processed_count)
        open_count = repositories.mark_grouping_batch_frame_assets_retrieved(
            db,
            batch_id,
            error=None,
        )
        logger.info("Kept unresolved grouping frame assets reusable batch_id=%s count=%s", batch_id, open_count)
    except Exception:
        logger.exception("Could not mark grouping frame assets processed batch_id=%s", batch_id)
    return result


def _load_filter_factor_settings(db: Session, location_id: int) -> dict[str, dict[str, Any]]:
    settings_by_code = {code: dict(value) for code, value in DEFAULT_FILTER_FACTORS.items()}
    rows = repositories.list_filter_factors(db)
    for row in rows:
        row_location_id = row.get("location_id")
        if row_location_id is not None and int(row_location_id) != int(location_id):
            continue
        factor_code = str(row.get("factor_code") or "").strip()
        if not factor_code:
            continue
        settings_by_code[factor_code] = {
            **settings_by_code.get(factor_code, {}),
            "enabled": row.get("enabled") in (True, 1),
            "config": row.get("config"),
            "location_id": row_location_id,
        }
    return settings_by_code


def _apply_filter_factor(
    *,
    reasons: list[str],
    factor_details: dict[str, Any],
    factors: Mapping[str, Mapping[str, Any]],
    factor_code: str,
    hit: bool,
    reason: str,
    evidence: Mapping[str, Any] | None = None,
) -> bool:
    factor = dict(factors.get(factor_code) or DEFAULT_FILTER_FACTORS.get(factor_code) or {})
    enabled = factor.get("enabled") in (True, 1)
    triggered = enabled and hit
    factor_details[factor_code] = {
        "enabled": enabled,
        "hit": bool(hit),
        "triggered": triggered,
        "reason": reason,
        "evidence": dict(evidence or {}),
    }
    if triggered:
        reasons.append(reason)
    return triggered


def _mark_filter_factor_skipped(
    *,
    factor_details: dict[str, Any],
    factors: Mapping[str, Mapping[str, Any]],
    factor_code: str,
    reason: str,
) -> None:
    factor = dict(factors.get(factor_code) or DEFAULT_FILTER_FACTORS.get(factor_code) or {})
    factor_details[factor_code] = {
        "enabled": factor.get("enabled") in (True, 1),
        "hit": False,
        "triggered": False,
        "reason": reason,
        "evidence": {"skipped": True, "reason": reason},
    }


def _filter_factor_enabled(factors: Mapping[str, Mapping[str, Any]], factor_code: str) -> bool:
    config = factors.get(factor_code)
    if not isinstance(config, Mapping):
        return False
    return _as_boolish(config.get("enabled"))


def _read_group_value(group: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in group and group[key] is not None:
            return group[key]
    for container_key in ("gemini", "gemini_result", "result", "group", "summary"):
        container = group.get(container_key)
        if not isinstance(container, Mapping):
            continue
        for key in keys:
            if key in container and container[key] is not None:
                return container[key]
    return None


def _coerce_number(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(str(value).replace("%", "").replace(",", "").strip())
    except (TypeError, ValueError):
        return default


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(str(value).replace(",", "").strip()))
    except (TypeError, ValueError):
        return default


def _as_boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _normalize_phone_prefix(value: Any) -> str:
    return re.sub(r"\D+", "", str(value or ""))


def _normalize_country_token(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]+", "", str(value or "").upper())


def _extract_payment_intent_id(value: Any) -> str | None:
    raw_value = str(value or "").strip()
    if not raw_value:
        return None
    match = re.search(r"(pi_[A-Za-z0-9]+)", raw_value)
    return match.group(1) if match else None


def _extract_stripe_id(value: Any, prefix: str) -> str | None:
    raw_value = str(value or "").strip()
    if not raw_value:
        return None
    match = re.search(rf"({re.escape(prefix)}_[A-Za-z0-9]+)", raw_value)
    return match.group(1) if match else None


def _nested_get(value: Mapping[str, Any] | None, *path: str) -> Any:
    current: Any = value
    for key in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _stripe_get(path: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    secret_key = str(settings.stripe_secret_key or os.environ.get("STRIPE_SECRET_KEY") or "").strip()
    if not secret_key:
        raise RuntimeError("Stripe API key is not configured. Set THEFT_API_STRIPE_SECRET_KEY.")
    base_url = str(settings.stripe_api_base_url or "https://api.stripe.com/v1").rstrip("/")
    query = f"?{urlencode(params, doseq=True)}" if params else ""
    request = Request(
        f"{base_url}/{path.lstrip('/')}{query}",
        headers={"Authorization": f"Bearer {secret_key}"},
        method="GET",
    )
    try:
        with urlopen(request, timeout=settings.stripe_lookup_timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Stripe request failed with HTTP {exc.code}: {error_body}") from exc
    except URLError as exc:
        raise RuntimeError(f"Stripe request failed: {exc}") from exc


def _stripe_post(path: str, body: Mapping[str, Any], *, idempotency_key: str | None = None) -> dict[str, Any]:
    """POST to the Stripe API - form-encoded body, same as _stripe_get's auth
    pattern. idempotency_key should be a stable value tied to the specific
    theft_action row being charged (e.g. f"theft_action_{theft_action_id}"),
    so a network retry after an ambiguous response can never create a
    second, duplicate charge - Stripe deduplicates on this key server-side
    for 24h regardless of how many times the same request is sent.
    """
    secret_key = str(settings.stripe_secret_key or os.environ.get("STRIPE_SECRET_KEY") or "").strip()
    if not secret_key:
        raise RuntimeError("Stripe API key is not configured. Set THEFT_API_STRIPE_SECRET_KEY.")
    base_url = str(settings.stripe_api_base_url or "https://api.stripe.com/v1").rstrip("/")
    headers = {
        "Authorization": f"Bearer {secret_key}",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    request = Request(
        f"{base_url}/{path.lstrip('/')}",
        data=urlencode(body, doseq=True).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=settings.stripe_charge_timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Stripe request failed with HTTP {exc.code}: {error_body}") from exc
    except URLError as exc:
        raise RuntimeError(f"Stripe request failed: {exc}") from exc


def _card_country_from_stripe_payload(payload: Mapping[str, Any]) -> str | None:
    return (
        _nested_get(payload, "card", "country")
        or _nested_get(payload, "card_present", "country")
        or _nested_get(payload, "payment_method_details", "card", "country")
        or _nested_get(payload, "payment_method_details", "card_present", "country")
        or _nested_get(payload, "latest_charge", "payment_method_details", "card", "country")
        or _nested_get(payload, "latest_charge", "payment_method_details", "card_present", "country")
        or _nested_get(payload, "payment_method", "card", "country")
        or _nested_get(payload, "payment_method", "card_present", "country")
    )


def _resolve_stripe_card_country(identity: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(identity, Mapping):
        return {"country": None, "source": "none", "error": "missing_credit_card_identity"}
    payment_method_id = _extract_stripe_id(identity.get("payment_method_id"), "pm")
    charge_id = _extract_stripe_id(identity.get("charge_id"), "ch")
    payment_intent_id = (
        _extract_payment_intent_id(identity.get("payment_intent_id"))
        or _extract_payment_intent_id(identity.get("client_secret"))
    )
    attempts: list[dict[str, Any]] = []

    if payment_method_id:
        try:
            payload = _stripe_get(f"payment_methods/{quote(payment_method_id, safe='')}")
            country = _card_country_from_stripe_payload(payload)
            attempts.append({"source": "payment_method", "id": payment_method_id, "country": country})
            if country:
                return {
                    "country": country,
                    "source": "stripe_payment_method",
                    "stripe_id": payment_method_id,
                    "attempts": attempts,
                }
        except Exception as exc:
            attempts.append({"source": "payment_method", "id": payment_method_id, "error": str(exc)})

    if charge_id:
        try:
            payload = _stripe_get(f"charges/{quote(charge_id, safe='')}")
            country = _card_country_from_stripe_payload(payload)
            attempts.append({"source": "charge", "id": charge_id, "country": country})
            if country:
                return {
                    "country": country,
                    "source": "stripe_charge",
                    "stripe_id": charge_id,
                    "attempts": attempts,
                }
        except Exception as exc:
            attempts.append({"source": "charge", "id": charge_id, "error": str(exc)})

    if payment_intent_id:
        try:
            payload = _stripe_get(
                f"payment_intents/{quote(payment_intent_id, safe='')}",
                params={"expand[]": ["latest_charge", "payment_method"]},
            )
            country = _card_country_from_stripe_payload(payload)
            attempts.append({"source": "payment_intent", "id": payment_intent_id, "country": country})
            if country:
                return {
                    "country": country,
                    "source": "stripe_payment_intent",
                    "stripe_id": payment_intent_id,
                    "attempts": attempts,
                }
        except Exception as exc:
            attempts.append({"source": "payment_intent", "id": payment_intent_id, "error": str(exc)})

    return {
        "country": None,
        "source": "stripe_lookup_failed" if attempts else "stripe_ids_missing",
        "attempts": attempts,
    }


def resolve_stripe_card_country_for_identity(identity: Mapping[str, Any] | None) -> dict[str, Any]:
    return _resolve_stripe_card_country(identity)


# ---------------------------------------------------------------------------
# Theft Action (Beta) - a human explicitly reviews a 'detected' session and
# chooses to either charge the customer's card via Stripe or send them a
# WhatsApp message about the unpaid items. Deliberately NEVER automatic:
# every function below requires the caller (the dashboard, after its own
# confirm dialog) to already have a concrete amount/message decided - there
# is no code path here that decides on its own to charge or message anyone.
# ---------------------------------------------------------------------------


def _whatsapp_send_text_message(*, to_phone_number: str, message_text: str) -> dict[str, Any]:
    """Sends a freeform text message via the WhatsApp Cloud API (Meta),
    direct integration - no BSP, no pre-approved template. Freeform is valid
    here because the customer already messages the store's WhatsApp number
    first as part of the QR entry flow, opening a genuine 24h customer-
    service window this reply falls inside of.
    """
    access_token = str(settings.whatsapp_access_token or os.environ.get("WHATSAPP_ACCESS_TOKEN") or "").strip()
    phone_number_id = str(settings.whatsapp_phone_number_id or os.environ.get("WHATSAPP_PHONE_NUMBER_ID") or "").strip()
    if not access_token or not phone_number_id:
        raise RuntimeError(
            "WhatsApp Cloud API is not configured. Set THEFT_API_WHATSAPP_ACCESS_TOKEN and "
            "THEFT_API_WHATSAPP_PHONE_NUMBER_ID."
        )
    base_url = str(settings.whatsapp_api_base_url or "https://graph.facebook.com/v20.0").rstrip("/")
    body = {
        "messaging_product": "whatsapp",
        "to": to_phone_number,
        "type": "text",
        "text": {"body": message_text},
    }
    request = Request(
        f"{base_url}/{phone_number_id}/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=settings.whatsapp_timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"WhatsApp request failed with HTTP {exc.code}: {error_body}") from exc
    except URLError as exc:
        raise RuntimeError(f"WhatsApp request failed: {exc}") from exc


def _get_session_entry_identity(db: Session, session_id: int) -> tuple[str | None, Any | None]:
    """Returns (identity_type, entry_id) for a session's own entry trigger -
    ("credit_card", credit_card_entry_id), ("phone", phone_entry_id), or
    (None, None) if the entry trigger has neither (no identity captured)."""
    session = repositories.get_session(db, session_id)
    entry_trigger_id = session.get("entry_trigger_id")
    if entry_trigger_id is None:
        return None, None
    trigger = repositories.get_trigger(db, int(entry_trigger_id))
    if trigger.get("credit_card_entry_id") is not None:
        return "credit_card", trigger.get("credit_card_entry_id")
    if trigger.get("phone_entry_id") is not None:
        return "phone", trigger.get("phone_entry_id")
    return None, None


def get_theft_action_access(db: Session, session_id: int) -> dict[str, Any]:
    identity_type, entry_id = _get_session_entry_identity(db, session_id)
    if identity_type == "phone" and entry_id is not None:
        identity = repositories.get_phone_entry_identity(db, entry_id) or {}
        phone_number = identity.get("phone_number")
        if not phone_number:
            return {"entry_id": None, "status": None, "message": "No phone number was recorded for this entry."}
        access = repositories.get_phone_access_status(db, str(phone_number))
        return access or {"entry_id": None, "status": None, "message": "No phone access-control record was found."}
    if identity_type != "credit_card" or entry_id is None:
        return {"entry_id": None, "status": None, "message": "This visit has no entry identity."}
    identity = repositories.get_credit_card_entry_identity(db, entry_id) or {}
    fingerprint = identity.get("fingerprint")
    if not fingerprint:
        return {"entry_id": None, "status": None, "message": "No fingerprint was recorded for this entry."}
    access = repositories.get_card_access_status(db, str(fingerprint))
    if not access:
        return {"entry_id": None, "status": None, "message": "No fingerprint access-control record was found."}
    return access


def get_theft_action_worksheet(db: Session, session_id: int) -> dict[str, Any]:
    """What the dashboard's Theft Action panel needs to render: this
    session's identity type/masked detail, its existing theft_action
    history (for the "already charged" idempotency check to show in the
    UI), and the paid-transaction total as a starting reference for the
    human-editable line-item worksheet - never used to charge anything on
    its own."""
    identity_type, entry_id = _get_session_entry_identity(db, session_id)
    identity_detail: dict[str, Any] = {"identity_type": identity_type, "entry_id": entry_id}
    if identity_type == "credit_card" and entry_id is not None:
        card_identity = repositories.get_credit_card_entry_identity(db, entry_id)
        identity_detail["last4"] = (card_identity or {}).get("last4")
        identity_detail["fingerprint"] = (card_identity or {}).get("fingerprint")
        identity_detail["has_stripe_payment_method"] = bool(
            (card_identity or {}).get("payment_method_id") and (card_identity or {}).get("customer_stripe_id")
        )
    elif identity_type == "phone" and entry_id is not None:
        phone_identity = repositories.get_phone_entry_identity(db, entry_id)
        identity_detail["phone_number"] = (phone_identity or {}).get("phone_number")
    summary = repositories.get_session(db, session_id).get("result_summary") or {}
    if isinstance(summary, str):
        summary = json.loads(summary)
    return {
        "session_id": session_id,
        "identity": identity_detail,
        "actions": repositories.list_theft_actions_for_session(db, session_id),
        "already_charged": repositories.has_successful_theft_action(
            db, session_id=session_id, action_type="stripe_charge"
        ),
        "already_messaged": repositories.has_successful_theft_action(
            db, session_id=session_id, action_type="whatsapp_message"
        ),
        "paid_total_amount": repositories.get_transaction_total_amount(db, session_id) / 100,
        "saved_worksheet": summary.get("theft_worksheet"),
    }


def _line_items_total(line_items: list[Mapping[str, Any]]) -> float:
    total = 0.0
    for item in line_items:
        try:
            price = float(item.get("price") or 0)
            quantity = float(item.get("quantity") or 1)
        except (TypeError, ValueError):
            continue
        total += price * quantity
    return round(total, 2)


def trigger_theft_action_charge(
    db: Session,
    *,
    session_id: int,
    line_items: list[Mapping[str, Any]],
    triggered_by: str | None = None,
) -> dict[str, Any]:
    """Charges the session's credit-card entry via Stripe for a human-
    confirmed amount (the dashboard's own confirm dialog is the only gate -
    this function does not ask again and does not decide the amount itself).
    Refuses outright if this session already has a successful charge -
    the idempotency guard against a double-charge from a second click,
    a page refresh, or two staff members acting at once.
    """
    if repositories.has_successful_theft_action(db, session_id=session_id, action_type="stripe_charge"):
        raise ValueError(f"Session {session_id} has already been successfully charged for this theft.")
    identity_type, entry_id = _get_session_entry_identity(db, session_id)
    if identity_type != "credit_card" or entry_id is None:
        raise ValueError(f"Session {session_id}'s entry was not a credit-card entry - cannot charge via Stripe.")
    card_identity = repositories.get_credit_card_entry_identity(db, entry_id)
    if not card_identity:
        raise ValueError(f"Could not resolve the credit-card identity for session {session_id}.")
    payment_method_id = _extract_stripe_id(card_identity.get("payment_method_id"), "pm")
    customer_stripe_id = str(card_identity.get("customer_stripe_id") or "").strip() or None
    if not payment_method_id or not customer_stripe_id:
        raise ValueError(
            f"Session {session_id}'s credit-card entry has no usable Stripe payment_method_id/customer id on file."
        )
    amount = _line_items_total(line_items)
    if amount <= 0:
        raise ValueError("Theft action amount must be greater than zero - add at least one line item.")

    theft_action = repositories.create_theft_action(
        db,
        {
            "session_id": session_id,
            "action_type": "stripe_charge",
            "status": "pending",
            "identity_type": identity_type,
            "identity_entry_id": str(entry_id),
            "amount": amount,
            "currency": "MYR",
            "line_items": list(line_items),
            "triggered_by": triggered_by,
        },
    )
    theft_action_id = int(theft_action["id"])
    try:
        stripe_response = _stripe_post(
            "payment_intents",
            {
                "amount": int(round(amount * 100)),
                "currency": "myr",
                "customer": customer_stripe_id,
                "payment_method": payment_method_id,
                "off_session": "true",
                "confirm": "true",
                "description": f"Theft recovery charge for session {session_id}",
            },
            idempotency_key=f"tds_theft_action_{theft_action_id}",
        )
    except Exception as exc:
        return repositories.update_theft_action(
            db,
            theft_action_id,
            {"status": "failed", "error_message": str(exc)},
        )

    stripe_status = str(stripe_response.get("status") or "")
    if stripe_status != "succeeded":
        return repositories.update_theft_action(
            db,
            theft_action_id,
            {
                "status": "failed",
                "provider_reference": stripe_response.get("id"),
                "provider_response": stripe_response,
                "error_message": f"Stripe PaymentIntent ended in status={stripe_status!r}, not 'succeeded'.",
            },
        )

    # Recorded as a real session_transaction so it shows up in Transaction
    # Details alongside every other receipt, keeping this session's
    # accounting trail complete instead of the recovered amount only ever
    # existing inside this theft_action's own audit row.
    session_transaction_id = repositories.create_transaction(
        db,
        session_id,
        {
            "receipt_number": f"theft_recovery_{theft_action_id}",
            "transaction_time": datetime.now(UTC),
            "total_items": sum(int(item.get("quantity") or 1) for item in line_items),
            "total_amount": int(round(amount * 100)),
            "raw_payload": {
                "status": "paid",
                "source": "theft_action_stripe_charge",
                "theft_action_id": theft_action_id,
                "line_items": list(line_items),
                "stripe_payment_intent_id": stripe_response.get("id"),
            },
        },
    )
    return repositories.update_theft_action(
        db,
        theft_action_id,
        {
            "status": "success",
            "provider_reference": stripe_response.get("id"),
            "provider_response": stripe_response,
            "session_transaction_id": session_transaction_id,
        },
    )


def trigger_theft_action_whatsapp(
    db: Session,
    *,
    session_id: int,
    message_text: str,
    triggered_by: str | None = None,
) -> dict[str, Any]:
    """Sends a human-confirmed WhatsApp message about a session's unpaid
    items. Works for a phone-entry session directly, or as a fallback for a
    credit-card-entry session whose Stripe charge failed and has a phone
    number linked via entrylink - in either case the caller already knows
    which phone number to use (see get_theft_action_worksheet /
    resolve_theft_action_fallback_phone) before calling this.
    """
    if repositories.has_successful_theft_action(db, session_id=session_id, action_type="whatsapp_message"):
        raise ValueError(f"Session {session_id} has already had a theft-action WhatsApp message sent.")
    identity_type, entry_id = _get_session_entry_identity(db, session_id)
    phone_number: str | None = None
    if identity_type == "phone" and entry_id is not None:
        phone_identity = repositories.get_phone_entry_identity(db, entry_id)
        phone_number = (phone_identity or {}).get("phone_number")
    elif identity_type == "credit_card" and entry_id is not None:
        phone_number = repositories.get_theft_action_fallback_phone_number(db, fingerprint_entry_id=entry_id)
    if not phone_number:
        raise ValueError(f"No phone number is available for session {session_id} to send a WhatsApp message to.")
    if not message_text.strip():
        raise ValueError("Message text is required.")

    theft_action = repositories.create_theft_action(
        db,
        {
            "session_id": session_id,
            "action_type": "whatsapp_message",
            "status": "pending",
            "identity_type": identity_type,
            "identity_entry_id": str(entry_id) if entry_id is not None else None,
            "message_text": message_text,
            "triggered_by": triggered_by,
        },
    )
    theft_action_id = int(theft_action["id"])
    try:
        whatsapp_response = _whatsapp_send_text_message(to_phone_number=phone_number, message_text=message_text)
    except Exception as exc:
        return repositories.update_theft_action(
            db,
            theft_action_id,
            {"status": "failed", "error_message": str(exc)},
        )
    messages = whatsapp_response.get("messages")
    message_id = messages[0].get("id") if isinstance(messages, list) and messages and isinstance(messages[0], Mapping) else None
    return repositories.update_theft_action(
        db,
        theft_action_id,
        {
            "status": "success",
            "provider_reference": message_id,
            "provider_response": whatsapp_response,
        },
    )


def resolve_theft_action_fallback_phone(db: Session, session_id: int) -> str | None:
    """Used by the dashboard to decide whether to offer a "Send WhatsApp
    instead" option after a Stripe charge attempt failed - None means there
    genuinely is no recourse (per the decision: "if no [entrylink], nothing
    can do, just give the outcome of the Stripe [call]")."""
    identity_type, entry_id = _get_session_entry_identity(db, session_id)
    if identity_type != "credit_card" or entry_id is None:
        return None
    return repositories.get_theft_action_fallback_phone_number(db, fingerprint_entry_id=entry_id)


def _evaluate_country_code_check(
    db: Session,
    *,
    location_id: int,
    trigger_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    rules = repositories.list_filter_country_code_checks(db, location_id=location_id, enabled_only=True)
    evidence: dict[str, Any] = {
        "rules_checked": len(rules),
        "matches": [],
        "identities_checked": [],
        "missing_card_country": [],
    }
    if not rules:
        return {**evidence, "hit": False, "reason": "no_country_rules_configured"}

    phone_rules = [
        {**rule, "normalized_phone_prefix": _normalize_phone_prefix(rule.get("phone_prefix"))}
        for rule in rules
        if _normalize_phone_prefix(rule.get("phone_prefix"))
    ]
    card_rules = [
        {**rule, "normalized_card_country": _normalize_country_token(rule.get("card_country") or rule.get("country_code"))}
        for rule in rules
        if _normalize_country_token(rule.get("card_country") or rule.get("country_code"))
    ]

    seen_identity_keys: set[tuple[str, str]] = set()
    for trigger in trigger_rows:
        trigger_id = int(trigger.get("id") or 0)
        phone_entry_id = trigger.get("phone_entry_id")
        if phone_entry_id is not None:
            identity_key = ("phone", str(phone_entry_id))
            if identity_key not in seen_identity_keys:
                seen_identity_keys.add(identity_key)
                identity = repositories.get_phone_entry_identity(db, phone_entry_id)
                phone_number = identity.get("phone_number") if identity else None
                normalized_phone = _normalize_phone_prefix(phone_number)
                identity_evidence = {
                    "trigger_id": trigger_id,
                    "type": "phone",
                    "phone_entry_id": phone_entry_id,
                    "phone_number": phone_number,
                }
                evidence["identities_checked"].append(identity_evidence)
                for rule in phone_rules:
                    prefix = rule["normalized_phone_prefix"]
                    if normalized_phone.startswith(prefix):
                        evidence["matches"].append(
                            {
                                "trigger_id": trigger_id,
                                "type": "phone",
                                "phone_entry_id": phone_entry_id,
                                "phone_number": phone_number,
                                "matched_value": f"+{prefix}",
                                "rule_id": rule.get("id"),
                                "country_code": rule.get("country_code"),
                                "country_name": rule.get("country_name"),
                            }
                        )

        credit_card_entry_id = trigger.get("credit_card_entry_id")
        if credit_card_entry_id is not None:
            identity_key = ("credit_card", str(credit_card_entry_id))
            if identity_key in seen_identity_keys:
                continue
            seen_identity_keys.add(identity_key)
            identity = repositories.get_credit_card_entry_identity(db, credit_card_entry_id)
            stored_card_country = identity.get("country") if identity else None
            stripe_lookup = (
                {"country": stored_card_country, "source": "stored_entrylogs_country"}
                if stored_card_country
                else _resolve_stripe_card_country(identity)
            )
            card_country = stored_card_country or stripe_lookup.get("country")
            normalized_card_country = _normalize_country_token(card_country)
            fingerprint = identity.get("fingerprint") if identity else None
            identity_evidence = {
                "trigger_id": trigger_id,
                "type": "credit_card",
                "credit_card_entry_id": credit_card_entry_id,
                "fingerprint": fingerprint,
                "card_country": card_country,
                "stored_card_country": stored_card_country,
                "stripe_country_lookup": stripe_lookup,
                "payment_method_id": identity.get("payment_method_id") if identity else None,
                "charge_id": identity.get("charge_id") if identity else None,
                "payment_intent_id": identity.get("payment_intent_id") if identity else None,
                "last4": identity.get("last4") if identity else None,
            }
            evidence["identities_checked"].append(identity_evidence)
            if not normalized_card_country:
                evidence["missing_card_country"].append(identity_evidence)
                continue
            for rule in card_rules:
                if normalized_card_country == rule["normalized_card_country"]:
                    evidence["matches"].append(
                        {
                            "trigger_id": trigger_id,
                            "type": "credit_card",
                            "credit_card_entry_id": credit_card_entry_id,
                            "fingerprint": fingerprint,
                            "matched_value": card_country,
                            "country_source": stripe_lookup.get("source"),
                            "rule_id": rule.get("id"),
                            "country_code": rule.get("country_code"),
                            "country_name": rule.get("country_name"),
                        }
                    )

    return {
        **evidence,
        "hit": bool(evidence["matches"]),
        "reason": "country_code_match" if evidence["matches"] else "no_country_code_match",
    }


def _group_entry_identity_values(
    db: Session,
    *,
    trigger_rows: list[dict[str, Any]],
    entry_trigger_ids: list[int],
) -> dict[str, list[str]]:
    entry_id_set = {int(trigger_id) for trigger_id in entry_trigger_ids}
    candidate_rows = [
        row
        for row in trigger_rows
        if not entry_id_set or int(row.get("id") or 0) in entry_id_set
    ]
    phone_numbers: list[str] = []
    card_fingerprints: list[str] = []

    for trigger in candidate_rows:
        phone_entry_id = trigger.get("phone_entry_id")
        if phone_entry_id is not None:
            identity = repositories.get_phone_entry_identity(db, phone_entry_id)
            value = str((identity or {}).get("phone_number") or "").strip()
            if value and value not in phone_numbers:
                phone_numbers.append(value)

        credit_card_entry_id = trigger.get("credit_card_entry_id")
        if credit_card_entry_id is not None:
            identity = repositories.get_credit_card_entry_identity(db, credit_card_entry_id)
            value = str((identity or {}).get("fingerprint") or "").strip()
            if value and value not in card_fingerprints:
                card_fingerprints.append(value)

    return {
        "phone_numbers": phone_numbers,
        "card_fingerprints": card_fingerprints,
    }


def _evaluate_unusual_group_size(
    db: Session,
    *,
    batch_id: int,
    location_id: int,
    trigger_rows: list[dict[str, Any]],
    entry_trigger_ids: list[int],
    total_customer: int,
) -> dict[str, Any]:
    identities = _group_entry_identity_values(
        db,
        trigger_rows=trigger_rows,
        entry_trigger_ids=entry_trigger_ids,
    )
    evidence: dict[str, Any] = {
        "current_total_customer": total_customer,
        "identities_checked": identities,
        "history": [],
        "history_count": 0,
        "historical_average": None,
        "historical_max": None,
        "min_history": settings.filter_unusual_group_size_min_history,
        "delta_threshold": settings.filter_unusual_group_size_delta,
    }
    if total_customer <= 0:
        return {**evidence, "hit": False, "reason": "missing_current_group_size"}
    if not identities["phone_numbers"] and not identities["card_fingerprints"]:
        return {**evidence, "hit": False, "reason": "missing_entry_identity"}

    history_rows = repositories.list_identity_group_size_history(
        db,
        location_id=location_id,
        phone_numbers=identities["phone_numbers"],
        card_fingerprints=identities["card_fingerprints"],
        exclude_batch_id=batch_id,
        limit=20,
    )
    history_sizes = [
        int(size)
        for row in history_rows
        if (size := _coerce_int(row.get("total_customer"), 0)) and int(size) > 0
    ]
    evidence["history"] = [
        {
            "batch_id": row.get("batch_id"),
            "group_key": row.get("group_key"),
            "window_start": row.get("window_start"),
            "window_end": row.get("window_end"),
            "total_customer": row.get("total_customer"),
        }
        for row in history_rows
    ]
    evidence["history_count"] = len(history_sizes)
    if not history_sizes:
        return {**evidence, "hit": False, "reason": "no_identity_group_size_history"}

    historical_average = sum(history_sizes) / len(history_sizes)
    historical_max = max(history_sizes)
    evidence["historical_average"] = round(historical_average, 2)
    evidence["historical_max"] = historical_max

    min_history = max(1, int(settings.filter_unusual_group_size_min_history or 1))
    if len(history_sizes) < min_history:
        return {**evidence, "hit": False, "reason": "insufficient_identity_group_size_history"}

    delta_threshold = max(1, int(settings.filter_unusual_group_size_delta or 1))
    hit = total_customer >= historical_max + delta_threshold
    evidence["increase_from_historical_max"] = total_customer - historical_max
    evidence["increase_from_historical_average"] = round(total_customer - historical_average, 2)
    return {
        **evidence,
        "hit": hit,
        "reason": "identity_group_size_unusual" if hit else "identity_group_size_within_history",
    }


def _transaction_event_time(row: Mapping[str, Any]) -> datetime | None:
    return (
        _coerce_datetime_value(row.get("created_at"))
        or _coerce_datetime_value(row.get("createdAt"))
        or _coerce_datetime_value(row.get("transaction_time"))
    )


def _seconds_between(left: datetime, right: datetime) -> float:
    if left.tzinfo is not None and right.tzinfo is None:
        right = right.replace(tzinfo=left.tzinfo)
    elif left.tzinfo is None and right.tzinfo is not None:
        left = left.replace(tzinfo=right.tzinfo)
    return (left - right).total_seconds()


def _transaction_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for row in rows:
        details = row.get("details") if isinstance(row.get("details"), list) else []
        payload.append(
            {
                "receipt_number": row.get("receipt_number"),
                "transaction_id": row.get("transaction_id"),
                "machine_name": row.get("machine_name") or _kiosk_transaction_machine_name(row),
                "receipt_attribution": row.get("receipt_attribution"),
                **({"resolved_by_receipt": row["resolved_by_receipt"]} if row.get("resolved_by_receipt") is not None else {}),
                "status": row.get("status"),
                "created_at": row.get("created_at"),
                "transaction_time": row.get("transaction_time"),
                "initiated_at": row.get("initiated_at"),
                "payment_attempt_at": row.get("payment_attempt_at"),
                "total_amount": row.get("total_amount"),
                "total_items": row.get("total_items"),
                "details": [
                    {
                        "item_name": detail.get("item_name"),
                        "barcode": detail.get("barcode"),
                        "quantity": detail.get("quantity"),
                        "price": detail.get("price"),
                        "subtotal": detail.get("subtotal"),
                    }
                    for detail in details
                    if isinstance(detail, Mapping)
                ],
            }
        )
    return payload


def _reconcile_pending_payment_retries(issues, transactions):
    from . import payment_retry_reconciliation

    def event_time(row):
        # POS event time is store-local; audit timestamps are stored in UTC.
        return (_coerce_datetime_value(row.get("transaction_time"))
                or _utc_naive_to_local(_coerce_datetime_value(row.get("created_at") or row.get("createdAt"))))

    return payment_retry_reconciliation.classify(
        issues, transactions, event_time=event_time,
        machine_name=lambda row: row.get("machine_name") or _kiosk_transaction_machine_name(row))


def _has_short_period_transaction_issues(rows: list[dict[str, Any]], threshold_seconds: int) -> tuple[bool, dict[str, Any]]:
    issue_times = sorted(
        event_time for row in rows if (event_time := _transaction_event_time(row)) is not None
    )
    if len(issue_times) < 2:
        return False, {"issue_count": len(rows), "matched_window_seconds": None}
    best_window: tuple[datetime, datetime] | None = None
    best_seconds: float | None = None
    for previous_time, current_time in zip(issue_times, issue_times[1:]):
        seconds = abs(_seconds_between(current_time, previous_time))
        if best_seconds is None or seconds < best_seconds:
            best_seconds = seconds
            best_window = (previous_time, current_time)
    hit = best_seconds is not None and best_seconds <= threshold_seconds
    return hit, {
        "issue_count": len(rows),
        "short_period_seconds": threshold_seconds,
        "matched_window_seconds": best_seconds,
        "matched_start": best_window[0].isoformat() if best_window else None,
        "matched_end": best_window[1].isoformat() if best_window else None,
    }


def _match_alert_ids_near_transactions(
    alerts: list[dict[str, Any]],
    transactions: list[dict[str, Any]],
    threshold_seconds: int,
) -> list[int]:
    transaction_times = [
        event_time for row in transactions if (event_time := _transaction_event_time(row)) is not None
    ]
    matched_ids: list[int] = []
    for alert in alerts:
        alert_time = _coerce_datetime_value(alert.get("created_at") or alert.get("createdAt"))
        if alert_time is None:
            continue
        for transaction_time in transaction_times:
            if abs(_seconds_between(alert_time, transaction_time)) <= threshold_seconds:
                try:
                    matched_ids.append(int(alert["id"]))
                except (KeyError, TypeError, ValueError):
                    pass
                break
    return sorted(set(matched_ids))


def _group_carry_evidence(group: Mapping[str, Any]) -> dict[str, Any]:
    entry_carry = _read_group_value(group, "entry_carry")
    exit_carry = _read_group_value(group, "exit_carry")
    return {
        "entry_carry": entry_carry if isinstance(entry_carry, Mapping) else None,
        "exit_carry": exit_carry if isinstance(exit_carry, Mapping) else None,
        "carry_change_summary": _read_group_value(group, "carry_change_summary"),
        "legacy_carry_score": _coerce_number(_read_group_value(group, "carry_something_from_store_score", "carry_score"), 0.0),
        "before_is_yellow_bag": _read_group_value(group, "before_is_yellow_bag"),
        "after_is_yellow_bag": _read_group_value(group, "after_is_yellow_bag"),
    }


_CARRY_CHECK_EXIT_PROBE_FRAME_COUNT = 12
_CARRY_CHECK_EXIT_PROBE_INTERVAL_SECONDS = 0.5
_CARRY_CHECK_KIOSK_PROBE_FRAME_COUNT = 6
_CARRY_CHECK_KIOSK_PROBE_INTERVAL_SECONDS = 1.0


def _capture_carry_check_probe_frames(
    db: Session,
    *,
    location_id: int,
    section: str,
    anchor_time: datetime,
    frame_count: int,
    interval_seconds: float,
    label: str,
    snapshot_root: Path,
    trigger_id: int | None = None,
) -> list[str]:
    """Ad-hoc frame capture used only by carry_item_signal's insufficient-
    evidence re-check (see _reexamine_carry_item_signal_with_probe_frames) -
    same capture mechanics as _capture_kiosk_probe_frames, generalized to any
    camera section/anchor/frame-count/interval and usable before a session
    exists: carry_item_signal runs during confidence scoring, before
    need_deep_analysis has decided whether to create one, and
    _capture_snapshot_frame's session_id param is accepted but never actually
    used inside it.
    """
    try:
        cctv = repositories.get_cctv_by_location_section(db, location_id=location_id, section=section)
    except Exception:
        logger.exception(
            "Could not load %s CCTV record for carry-check probe location_id=%s", section, location_id
        )
        return []
    recorder_channel = str(cctv.get("recorder_channel") or "").strip()
    if not recorder_channel:
        return []
    delayed_seconds = _current_delayed_seconds(db, location_id=location_id, section=section, cctv=cctv)
    safe_label = re.sub(r"[^A-Za-z0-9._-]+", "_", label) or "probe"
    image_urls: list[str] = []
    for index in range(max(1, int(frame_count))):
        sample_time = anchor_time + timedelta(seconds=index * interval_seconds)
        snapshot_path = (
            snapshot_root / safe_label / f"probe_{index + 1:02d}_{sample_time.strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        )
        capture_meta = _capture_snapshot_frame(
            location_id=location_id,
            session_id=0,
            section=section,
            recorder_channel=recorder_channel,
            start_time=sample_time,
            delayed_seconds=delayed_seconds,
            snapshot_path=snapshot_path,
        )
        if capture_meta["status"] != "ok":
            continue
        if section == "kiosk":
            try:
                _label_kiosk_machines_on_frame(snapshot_path)
            except Exception:
                logger.exception("Could not draw kiosk machine labels on carry-check probe frame %s", snapshot_path)
        _object_key, image_url = _upload_runner_input_file(
            snapshot_path,
            kind="carry_check_probe_image",
            location_id=location_id,
            session_id=None,
            trigger_id=trigger_id,
            section=section,
        )
        image_urls.append(image_url)
    return image_urls


def _reexamine_carry_item_signal_with_probe_frames(
    db: Session,
    *,
    location_id: int,
    group: Mapping[str, Any],
    transactions: list[dict[str, Any]],
    script_run_id: int,
) -> dict[str, Any] | None:
    """carry_item_signal's first pass is text-only, reading only the carry
    description grouping already wrote - when it says insufficient_evidence,
    this captures real images from three vantage points that first pass never
    saw (a denser re-sample of the exit door camera, plus the kiosk camera at
    the start and end of checkout) and re-asks with those images directly,
    instead of leaving the group permanently flagged as ambiguous. Returns
    None if no probe frames could be captured at all (e.g. no exit trigger or
    no transaction timestamps to anchor on), in which case the original
    insufficient_evidence result stands as final.
    """
    exit_trigger_ids = [int(value) for value in (_read_group_value(group, "exit") or []) if value is not None]
    exit_trigger_id = exit_trigger_ids[0] if exit_trigger_ids else None
    exit_trigger_time: datetime | None = None
    if exit_trigger_id is not None:
        try:
            exit_trigger_time = _coerce_datetime_value(repositories.get_trigger(db, exit_trigger_id).get("trigger_time"))
        except Exception:
            logger.exception("Could not load exit trigger_time for carry-check probe trigger_id=%s", exit_trigger_id)

    initiated_times = [value for row in transactions if (value := _coerce_datetime_value(row.get("initiated_at"))) is not None]
    first_initiated_at = min(initiated_times) if initiated_times else None
    payment_times = [value for row in transactions if (value := _coerce_datetime_value(row.get("payment_attempt_at"))) is not None]
    last_payment_at = max(payment_times) if payment_times else None

    snapshot_root = tmp_trigger_root(location_id, exit_trigger_id or 0) / "carry_check"
    probe_plan = (
        ("entrance", exit_trigger_time, _CARRY_CHECK_EXIT_PROBE_FRAME_COUNT, _CARRY_CHECK_EXIT_PROBE_INTERVAL_SECONDS, "exit"),
        ("kiosk", first_initiated_at, _CARRY_CHECK_KIOSK_PROBE_FRAME_COUNT, _CARRY_CHECK_KIOSK_PROBE_INTERVAL_SECONDS, "kiosk_start"),
        ("kiosk", last_payment_at, _CARRY_CHECK_KIOSK_PROBE_FRAME_COUNT, _CARRY_CHECK_KIOSK_PROBE_INTERVAL_SECONDS, "kiosk_end"),
    )
    probe_descriptions = {
        "exit": "exit door camera, a denser re-sample of the same exit moment",
        "kiosk_start": "kiosk camera, starting when the customer began scanning items (first transaction's initiated_at)",
        "kiosk_end": "kiosk camera, starting when payment last resolved (last transaction's payment_attempt_at)",
    }

    image_blocks: list[str] = []
    all_image_urls: list[str] = []
    offset = 0
    for section, anchor_time, frame_count, interval_seconds, label in probe_plan:
        if anchor_time is None:
            continue
        urls = _capture_carry_check_probe_frames(
            db,
            location_id=location_id,
            section=section,
            anchor_time=anchor_time,
            frame_count=frame_count,
            interval_seconds=interval_seconds,
            label=label,
            snapshot_root=snapshot_root,
            trigger_id=exit_trigger_id,
        )
        if not urls:
            continue
        range_start = offset + 1
        range_end = offset + len(urls)
        image_blocks.append(
            f"Images {range_start}-{range_end}: {probe_descriptions[label]}, "
            f"{len(urls)} frames at {interval_seconds}s intervals."
        )
        all_image_urls.extend(urls)
        offset += len(urls)

    if not all_image_urls:
        return None

    prompt = (
        "You are re-examining a retail theft confidence case where a first text-only pass could not tell whether "
        "the customer's exit carrying state is suspicious. You now have real camera stills from these vantage "
        "points the first pass never saw:\n"
        + "\n".join(image_blocks)
        + "\n\n"
        "Decide whether the exit carrying state is suspicious by comparing what the exit door camera images show "
        "the customer carrying against the paid receipt item details - use the kiosk stills only as supporting "
        "context (e.g. to see them bagging items at checkout) when that helps. "
        "Flag only when the exit bag/plastic bag/container/items are not reasonably explained by the paid "
        "transaction. If even these real images don't show the carrying state clearly enough to judge, set "
        "insufficient_evidence=true and reason='insufficient_visual_carry_evidence_after_reexamination' - this is "
        "now the final answer; do not guess further after this. "
        "Yellow bag rule: if a yellow bag, yellow plastic bag, or any yellow-colored carried container is visible "
        "anywhere in the images, set hit=true - this overrides the usual receipt-reasonableness check. "
        "Bag-enlarged-in-hand rule: if a bag held folded, scrunched, or bunched up in hand in the earlier images "
        "appears visibly larger, fuller, or more rigid/loaded in the later images, this is a strong concealment "
        "sign - set bag_enlarged_at_exit=true and hit=true, even if the receipt could otherwise seem to explain "
        "some items. "
        "Use item names, quantity, likely physical size, and total value from the transaction details below. Be "
        "conservative when evidence is unclear. Return strict JSON only with schema: "
        '{"hit":true|false,"insufficient_evidence":true|false,"score":number,"reason":string,"entry_bag_count":integer,'
        '"exit_bag_count":integer,"reasonable_with_receipt":true|false,"bag_enlarged_at_exit":true|false,'
        '"evidence_summary":string,"suspicious_objects":[string]}. '
        f"Transaction details: {json.dumps(_transaction_summary(transactions), default=str)}."
    )
    try:
        result, meta = _call_grouping_vision(
            db,
            prompt=prompt,
            image_urls=all_image_urls,
            gemini_model_name=_current_grouping_model_name(db, settings.grouping_gemini_model or "gemini-3.5-flash-lite"),
            gemini_resize_scale=_grouping_gemini_resize_scale(),
            script_run_id=script_run_id,
        )
    except Exception:
        logger.exception("Carry-check probe re-ask call failed")
        return None
    _record_grouping_cost(db, script_run_id, meta)
    return {
        "hit": _as_boolish(result.get("hit")),
        "insufficient_evidence": _as_boolish(result.get("insufficient_evidence")),
        "score": _coerce_number(result.get("score"), 0.0),
        "reason": str(result.get("reason") or "carry_ai_reexamined"),
        "entry_bag_count": _coerce_int(result.get("entry_bag_count"), 0),
        "exit_bag_count": _coerce_int(result.get("exit_bag_count"), 0),
        "reasonable_with_receipt": _as_boolish(result.get("reasonable_with_receipt")),
        "bag_enlarged_at_exit": _as_boolish(result.get("bag_enlarged_at_exit")),
        "evidence_summary": result.get("evidence_summary"),
        "suspicious_objects": result.get("suspicious_objects") if isinstance(result.get("suspicious_objects"), list) else [],
        "probe_image_urls": all_image_urls,
        "probe_image_count": len(all_image_urls),
    }


def _carry_factor_hit(result: Mapping[str, Any], low_purchase: bool) -> bool:
    if result.get("source") == "openrouter_jev_carry":
        return result.get("status") == "suspicious" and _as_boolish(result.get("hit"))
    return _as_boolish(result.get("hit")) or (_as_boolish(result.get("insufficient_evidence")) and low_purchase)


def _evaluate_carry_item_signal_with_ai(
    db: Session,
    *,
    batch_id: int,
    group_key: str,
    location_id: int,
    trigger_ids: list[int],
    group: Mapping[str, Any],
    transactions: list[dict[str, Any]],
    total_quantity: int,
    total_value: float,
) -> dict[str, Any]:
    if not transactions:
        from . import session_analysis
        return {"hit": False, "status": "deferred", "reason": "deferred_to_session_analysis",
                "message": "No-transaction checks run only in session analysis after a factor hits."
                           + (" Session analysis is currently paused." if session_analysis.PAUSED else ""),
                "no_purchase_identifier_check": False}
    if _current_jev_stage_provider(db, "carry") == "jev":
        return jev_pipeline.evaluate_carry(
            db, batch_id=batch_id, group_key=group_key, location_id=location_id,
            group=group, transactions=transactions,
        )
    carry_evidence = _group_carry_evidence(group)
    legacy_hit = (
        carry_evidence["legacy_carry_score"] >= settings.filter_carry_score_threshold
        or not _as_boolish(carry_evidence["before_is_yellow_bag"])
        and _as_boolish(carry_evidence["after_is_yellow_bag"])
    )
    model_name = _current_grouping_model_name(db, settings.grouping_gemini_model or "gemini-3.5-flash-lite")
    transaction_payload = _transaction_summary(transactions)
    runner_payload = {
        "batch_id": batch_id,
        "group_key": group_key,
        "location_id": location_id,
        "trigger_ids": trigger_ids,
        "model": model_name,
        "carry_evidence": carry_evidence,
        "transactions": transaction_payload,
        "total_quantity": total_quantity,
        "total_value": total_value,
        "transaction_details": transaction_payload,
    }
    script_run_id = _create_gemini_script_run(
        db,
        session_id=None,
        trigger_id=trigger_ids[0] if trigger_ids else None,
        script_name="carry_confidence",
        model_name=model_name,
        runner_payload=runner_payload,
    )
    prompt = (
        "You are a retail theft confidence reviewer. Decide whether a customer's exit carrying state is suspicious "
        "after comparing entry carry evidence, exit carry evidence, and paid receipt item details. "
        "Flag only when the exit bag/plastic bag/container/items are not reasonably explained by the paid transaction. "
        "If visual carry evidence is missing or too weak to make a real determination either way, do not guess - set "
        "insufficient_evidence=true and reason='insufficient_visual_carry_evidence'. This is a separate signal from hit: "
        "it means a human or deeper video analysis needs to look at this case because the evidence here wasn't enough "
        "to clear it, not that it's confirmed innocent. "
        "Examples: entry empty-handed then exit with a large red woven bag while receipt has only one small drink = suspicious. "
        "Entry already carrying the same bag and exit still carrying it = usually not suspicious. "
        "Exit carrying a normal plastic bag with several paid items that fit inside = usually reasonable. "
        "Yellow bag rule: if a yellow bag, yellow plastic bag, or any yellow-colored carried container is visible "
        "anywhere in the carry evidence, set hit=true - this overrides the usual receipt-reasonableness check. "
        "Bag-enlarged-in-hand rule: some customers enter holding a plastic bag or woven bag folded, scrunched, or "
        "bunched up in their hand rather than open and hanging - watch for this. If that same bag appears visibly "
        "larger, fuller, or more rigid/loaded by exit compared to how it looked folded in hand at entry, this is a "
        "strong concealment sign - set bag_enlarged_at_exit=true and hit=true, even if the receipt could otherwise "
        "seem to explain some items, since a bag carried folded like this is a common way to hide items rather than "
        "purchases. "
        "Use item names, quantity, likely physical size, and total value. Be conservative when evidence is unclear. "
        "Return strict JSON only with schema: "
        '{"hit":true|false,"insufficient_evidence":true|false,"score":number,"reason":string,"entry_bag_count":integer,'
        '"exit_bag_count":integer,"reasonable_with_receipt":true|false,'
        '"bag_enlarged_at_exit":true|false,'
        '"evidence_summary":string,"suspicious_objects":[string]}. '
        f"Input: {json.dumps(runner_payload, default=str)}"
    )
    try:
        result, meta = _call_grouping_vision(
            db,
            prompt=prompt,
            image_urls=[],
            gemini_model_name=model_name,
            gemini_resize_scale=None,
            allow_text_only=True,
            script_run_id=script_run_id,
        )
        cost_detail = _record_grouping_cost(db, script_run_id, meta)
        normalized = {
            "hit": _as_boolish(result.get("hit")),
            "insufficient_evidence": _as_boolish(result.get("insufficient_evidence")),
            "score": _coerce_number(result.get("score"), 0.0),
            "reason": str(result.get("reason") or "carry_ai"),
            "source": f"{_current_grouping_provider(db).replace('-', '_').replace('.', '_')}_carry_confidence",
            "entry_bag_count": _coerce_int(result.get("entry_bag_count"), 0),
            "exit_bag_count": _coerce_int(result.get("exit_bag_count"), 0),
            "reasonable_with_receipt": _as_boolish(result.get("reasonable_with_receipt")),
            "bag_enlarged_at_exit": _as_boolish(result.get("bag_enlarged_at_exit")),
            "evidence_summary": result.get("evidence_summary"),
            "suspicious_objects": result.get("suspicious_objects") if isinstance(result.get("suspicious_objects"), list) else [],
            "evidence": carry_evidence,
            "raw_result": result,
            "cost_detail": cost_detail,
            "script_run_id": script_run_id,
            "transactions": transaction_payload,
            "total_quantity": total_quantity,
            "total_value": total_value,
        }
        if normalized["insufficient_evidence"]:
            # The first pass is text-only - before accepting "can't tell" as
            # final, try again with real images from three vantage points it
            # never saw (see _reexamine_carry_item_signal_with_probe_frames).
            # Reuses this same script_run_id, so both calls show up together.
            try:
                reexamined = _reexamine_carry_item_signal_with_probe_frames(
                    db,
                    location_id=location_id,
                    group=group,
                    transactions=transactions,
                    script_run_id=script_run_id,
                )
            except Exception:
                logger.exception(
                    "Carry-check probe re-examination failed batch_id=%s group_key=%s", batch_id, group_key
                )
                reexamined = None
            if reexamined is not None:
                normalized["first_pass"] = {
                    "hit": normalized["hit"],
                    "insufficient_evidence": normalized["insufficient_evidence"],
                    "score": normalized["score"],
                    "reason": normalized["reason"],
                }
                normalized.update(reexamined)
                normalized["reexamined_with_probe_frames"] = True
        repositories.finish_script_run(
            db,
            script_run_id,
            status="success",
            # Merges into the "calls" already incrementally persisted by
            # _call_vision_with_retry, instead of replacing them.
            stdout_log=repositories.merge_script_run_stdout_fields(db, script_run_id, normalized),
            stderr_log="",
        )
        return normalized
    except Exception as exc:
        logger.exception("Carry confidence AI failed batch_id=%s group_key=%s", batch_id, group_key)
        repositories.finish_script_run(
            db,
            script_run_id,
            status="failed",
            # Preserves whatever _call_vision_with_retry already
            # incrementally persisted, instead of hardcoding "".
            stdout_log=repositories.merge_script_run_stdout_fields(db, script_run_id, {}),
            stderr_log=str(exc),
        )
        return {
            "hit": legacy_hit,
            # The AI call itself failed, so we genuinely don't know either way -
            # that's exactly the "can't clear it" case, not a confirmed pass.
            "insufficient_evidence": True,
            "score": carry_evidence["legacy_carry_score"],
            "reason": "carry_ai_failed_legacy_fallback" if legacy_hit else "carry_ai_failed",
            "source": "legacy_carry_fallback",
            "error": str(exc),
            "evidence": carry_evidence,
            "script_run_id": script_run_id,
        }


def _ensure_session_for_confidence_group(
    db: Session,
    *,
    location_id: int,
    entry_trigger_ids: list[int],
    exit_trigger_ids: list[int],
    entry_has_identity: bool = True,
) -> dict[str, Any] | None:
    if not settings.session_creation_enabled:
        logger.info(
            "Session creation temporarily disabled (session_creation_enabled=False) - skipping for "
            "location_id=%s entry_trigger_ids=%s exit_trigger_ids=%s",
            location_id,
            entry_trigger_ids,
            exit_trigger_ids,
        )
        return None
    trigger_rows: dict[int, dict[str, Any]] = {}
    for trigger_id in sorted(set(entry_trigger_ids + exit_trigger_ids)):
        try:
            trigger_rows[trigger_id] = repositories.get_trigger(db, trigger_id)
        except Exception:
            logger.exception("Could not load trigger while creating confidence session trigger_id=%s", trigger_id)

    # A visually confirmed entry with no phone/credit id is still a real
    # session - it's just missing a confirmed identity anchor. That gets
    # recorded on the session below rather than blocking creation outright.
    entry_candidates = [
        row
        for trigger_id in entry_trigger_ids
        if (row := trigger_rows.get(trigger_id)) is not None
        and int(row.get("location_id") or 0) == location_id
    ]
    if not entry_candidates:
        logger.info(
            "Layer 0 confidence could not create session because no entry trigger resolved for this location "
            "location_id=%s entry_trigger_ids=%s exit_trigger_ids=%s",
            location_id,
            entry_trigger_ids,
            exit_trigger_ids,
        )
        return None

    def _trigger_time(row: Mapping[str, Any]) -> datetime | None:
        return _coerce_datetime_value(row.get("trigger_time"))

    def _trigger_time_sort_value(row: Mapping[str, Any], default: float) -> float:
        value = _trigger_time(row)
        return value.timestamp() if value is not None else default

    entry_trigger = min(entry_candidates, key=lambda row: _trigger_time_sort_value(row, float("inf")))
    exit_candidates = [
        row
        for trigger_id in exit_trigger_ids
        if (row := trigger_rows.get(trigger_id)) is not None
        and int(row.get("location_id") or 0) == location_id
    ]
    exit_trigger = (
        max(exit_candidates, key=lambda row: _trigger_time_sort_value(row, float("-inf")))
        if exit_candidates
        else None
    )

    session: dict[str, Any] | None = None
    if exit_trigger is not None:
        try:
            session = repositories.get_session_by_trigger_pair(
                db,
                entry_trigger_id=int(entry_trigger["id"]),
                exit_trigger_id=int(exit_trigger["id"]),
            )
        except ValueError:
            session = None

    if session is None:
        session, _created = _get_or_create_session_for_entry_trigger(
            db,
            entry_trigger_id=int(entry_trigger["id"]),
            location_id=location_id,
            start_time=_trigger_time(entry_trigger),
        )
        if exit_trigger is not None:
            exit_time = _trigger_time(exit_trigger)
            if exit_time is not None:
                session = repositories.close_session(
                    db,
                    int(session["id"]),
                    exit_time,
                    exit_trigger_id=int(exit_trigger["id"]),
                )

    raw_summary = session.get("result_summary")
    if isinstance(raw_summary, str):
        try:
            existing_summary = json.loads(raw_summary)
        except (TypeError, ValueError, json.JSONDecodeError):
            existing_summary = {}
    elif isinstance(raw_summary, Mapping):
        existing_summary = dict(raw_summary)
    else:
        existing_summary = {}
    if existing_summary.get("entry_has_identity") != entry_has_identity:
        existing_summary["entry_has_identity"] = entry_has_identity
        session = repositories.update_session_summary(
            db,
            session_id=int(session["id"]),
            result_summary=existing_summary,
        )

    return session


def force_deep_analysis_for_confidence_result(db: Session, confidence_result_id: int) -> dict[str, Any]:
    from . import confidence_media

    row = repositories.get_filter_confidence_result(db, confidence_result_id)
    if row is None:
        raise ValueError(f"Confidence result {confidence_result_id} was not found.")
    payload = dict(row.get("factor_payload") or {})
    if not payload.get("entry_trigger_ids") or not payload.get("exit_trigger_ids"):
        raise ValueError("A complete entry/exit group is required before L1 analysis.")
    factors = list(payload.get("triggered_factors") or [])
    if "triggered_by_admin" not in factors:
        factors.append("triggered_by_admin")
    payload["triggered_factors"] = factors
    details = dict(payload.get("factor_details") or {})
    details["triggered_by_admin"] = {"hit": True, "enabled": True, "message": "Manually sent to L1 analysis by an admin."}
    payload["factor_details"] = details
    # Re-open completed evidence so an existing safe session can become L1 eligible.
    if payload.get("media_retrieval", {}).get("status") == "complete":
        payload["media_retrieval"]["status"] = "pending"
    repositories.upsert_filter_confidence_result(
        db, batch_id=row["batch_id"], group_key=row["group_key"], location_id=row["location_id"],
        score=float(row.get("score") or 0), need_deep_analysis=True,
        reason=f"{row.get('reason') or ''}; manual_deep_analysis_override".strip("; "), factor_payload=payload)
    queued = confidence_media.queue_for_group(db, batch_id=row["batch_id"], group_key=row["group_key"])
    return {"ok": True, "confidence_result_id": confidence_result_id, "batch_id": row["batch_id"],
            "session_id": payload.get("media_retrieval", {}).get("session_id"),
            "queued_video_asset_ids": queued, "promoted_count": 0}


def _queue_l1_video_for_trigger(
    db: Session,
    *,
    session_id: int,
    location_id: int,
    trigger: Mapping[str, Any],
    video_section: str,
    link_section: str,
) -> int | None:
    normalized_video_section = video_section.strip().lower()
    normalized_link_section = link_section.strip().lower()
    if normalized_video_section not in {"entrance", "kiosk"} or normalized_link_section not in {"entry", "exit"}:
        return None
    trigger_time = _coerce_datetime_value(trigger.get("trigger_time"))
    if trigger_time is None:
        return None
    trigger_id = int(trigger["id"])
    start_time = trigger_time - timedelta(seconds=40)
    end_time = trigger_time + timedelta(seconds=10)
    file_section = "exit" if normalized_link_section == "exit" else normalized_video_section
    filename = f"{file_section}_playback_{_format_dahua_playback_time(start_time)}_{_format_dahua_playback_time(end_time)}.mp4"
    output_path = session_tmp_video_path(location_id, session_id, file_section, filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_asset = repositories.find_video_asset_by_window(
        db,
        section=normalized_video_section,
        location_id=location_id,
        start_time=start_time,
        end_time=end_time,
    )
    if existing_asset is not None:
        video_asset_id = int(existing_asset["id"])
    else:
        video_asset_id = repositories.create_video_asset(
            db,
            {
                "trigger_id": trigger_id,
                "section": normalized_video_section,
                "sequence_no": None,
                "video_url": "",
                "file_path": str(output_path),
                "captured_start_time": start_time,
                "captured_end_time": end_time,
                "retrieved_at": None,
                "analyzed_at": None,
                "retention_until": end_time + timedelta(days=3),
                "status": "not_retrieved",
                "metadata": {
                    "location_id": location_id,
                    "retrieval_source": "layer0_deep_analysis",
                    "promoted_from_layer0": True,
                    "retrieval_mode": "full_video",
                    "full_video_window_source": "trigger_time",
                    "full_video_before_seconds": 40,
                    "full_video_after_seconds": 10,
                    "session_link_section": normalized_link_section,
                },
            },
        )
        repositories.update_video_asset_url(db, video_asset_id, f"/api/v1/videos/assets/{video_asset_id}/content")
    repositories.update_video_asset_status(
        db,
        video_asset_id,
        "not_retrieved",
        metadata={
            "location_id": location_id,
            "retrieval_source": "layer0_deep_analysis",
            "promoted_from_layer0": True,
            "retrieval_mode": "full_video",
            "full_video_window_source": "trigger_time",
            "full_video_before_seconds": 40,
            "full_video_after_seconds": 10,
            "session_link_section": normalized_link_section,
        },
    )
    repositories.create_session_video_asset_link(
        db,
        session_id,
        video_asset_id,
        {
            "section": normalized_link_section,
            "sequence_no": None,
            "clip_start_time": start_time,
            "clip_end_time": end_time,
            "is_primary": normalized_link_section == "entry",
            "metadata": {
                "source": "layer0_deep_analysis",
                "trigger_id": trigger_id,
                "video_section": normalized_video_section,
            },
        },
    )
    return video_asset_id


def _theft_confidence_lock_name(batch_id: int) -> str:
    return f"tds_theft_confidence_batch_{int(batch_id)}"


def _try_acquire_theft_confidence_lock(batch_id: int, *, wait_seconds: int = 0) -> Connection | None:
    # A dedicated raw Connection, entirely independent of any ORM Session's
    # transaction lifecycle - GET_LOCK/RELEASE_LOCK only work when called from
    # the exact same physical DB connection. Calling both through a Session's
    # db.execute(...) was the bug: a rollback (or even just autobegin
    # starting a new transaction) can hand that Session a DIFFERENT pooled
    # connection for its next statement, so release_lock silently no-ops on
    # the wrong connection and the lock is never actually freed - even on a
    # fully successful run with no error at all (confirmed in production:
    # batches stuck "Analyzing" for hours with nothing actually running).
    # Keeping our own Connection open for the lock's whole lifetime sidesteps
    # this entirely.
    conn = transactional_engine.connect()
    lock_name = _theft_confidence_lock_name(batch_id)
    acquired_row = conn.execute(
        text("select get_lock(:lock_name, :wait_seconds) as acquired"),
        {"lock_name": lock_name, "wait_seconds": wait_seconds},
    ).mappings().first()
    if int((acquired_row or {}).get("acquired") or 0) != 1:
        conn.close()
        return None
    return conn


def _release_theft_confidence_lock(conn: Connection, batch_id: int) -> None:
    lock_name = _theft_confidence_lock_name(batch_id)
    try:
        conn.execute(text("select release_lock(:lock_name)"), {"lock_name": lock_name})
    finally:
        conn.close()


def run_theft_confidence_for_grouping_batch(
    db: Session,
    *,
    batch_id: int,
) -> dict[str, Any]:
    from . import transaction_assignment
    if not transaction_assignment.is_enabled(db):
        return {"ok": True, "batch_id": batch_id, "analyzed_count": 0, "promoted_count": 0,
                "skipped": True, "reason": "transaction_assignment_paused"}
    lock_conn = _try_acquire_theft_confidence_lock(batch_id, wait_seconds=0)
    if lock_conn is None:
        return {
            "ok": True,
            "batch_id": batch_id,
            "analyzed_count": 0,
            "promoted_count": 0,
            "skipped": True,
            "reason": "theft_confidence_batch_already_running",
        }
    try:
        return _run_theft_confidence_for_grouping_batch_locked(db, batch_id=batch_id)
    finally:
        _release_theft_confidence_lock(lock_conn, batch_id)


def _run_theft_confidence_for_grouping_batch_locked(
    db: Session,
    *,
    batch_id: int,
) -> dict[str, Any]:
    batch = repositories.get_grouping_batch(db, batch_id)
    grouping_summary = batch.get("result_payload")
    if not isinstance(grouping_summary, Mapping):
        raise ValueError(f"Grouping batch {batch_id} does not have a result payload.")
    grouping_summary = dict(grouping_summary)
    grouping_summary_before_repair = json.dumps(grouping_summary, sort_keys=True, default=str)
    repaired_grouping_summary = (
        _repair_grouping_with_gemini(
            db,
            parent_script_run_id=int(batch["script_run_id"]) if batch.get("script_run_id") is not None else None,
            batch_id=batch_id,
            location_id=int(batch.get("location_id") or 0) or None,
            grouping_summary=grouping_summary,
        )
        if settings.grouping_repair_enabled
        else grouping_summary
    )
    grouping_summary_after_repair = json.dumps(repaired_grouping_summary, sort_keys=True, default=str)
    if grouping_summary_after_repair != grouping_summary_before_repair:
        grouping_summary = repaired_grouping_summary
        repositories.update_grouping_batch(
            db,
            batch_id,
            {
                "result_payload": grouping_summary,
                "issue_reason": None,
            },
        )
        _persist_grouping_items_from_summary(db, batch_id=batch_id, grouping_summary=grouping_summary)
    location_id = int(grouping_summary.get("location_id") or 0)
    if location_id <= 0:
        location_id = int(batch.get("location_id") or 0)
    if location_id <= 0:
        raise ValueError(f"Grouping batch {batch_id} does not have a location_id.")
    groups = grouping_summary.get("groups") or grouping_summary.get("Groups") or []
    if not isinstance(groups, list):
        raise ValueError(f"Grouping batch {batch_id} result payload does not contain groups.")
    factor_settings = _load_filter_factor_settings(db, location_id)
    if not groups:
        repositories.upsert_filter_confidence_result(
            db,
            batch_id=batch_id,
            group_key="__no_groups__",
            location_id=location_id,
            score=0,
            need_deep_analysis=False,
            reason="no_groups",
            factor_payload={"message": "Grouping completed but returned no groups."},
        )
        return {
            "ok": True,
            "batch_id": batch_id,
            "analyzed_count": 0,
            "promoted_count": 0,
        }

    def _trigger_id_list(value: Any) -> list[int]:
        if isinstance(value, list):
            raw_values = value
        elif value is None:
            raw_values = []
        else:
            raw_values = [value]
        ids: list[int] = []
        for raw_value in raw_values:
            try:
                ids.append(int(raw_value))
            except (TypeError, ValueError):
                continue
        return ids

    # A batch that got interrupted partway through (e.g. its subprocess was
    # force-killed for hanging) can be picked up again by
    # list_pending_theft_confidence_batches once any of its groups are still
    # unscored - without this, re-running it would also redo every
    # already-scored group's work all over again (re-triggering its kiosk
    # pipeline, re-running its AI calls) instead of only picking up the rest.
    already_scored_group_keys = repositories.list_scored_group_keys_for_batch(db, batch_id)
    analyzed_count = 0
    promoted_count_total = 0
    created_session_ids: set[int] = set()
    queued_video_asset_ids: set[int] = set()
    for group_index, group in enumerate(groups, start=1):
        if not isinstance(group, Mapping):
            continue
        group_key = str(group.get("group_id") or group.get("id") or group_index)
        if group_key in already_scored_group_keys:
            continue
        entry_trigger_ids = _trigger_id_list(group.get("entry"))
        exit_trigger_ids = _trigger_id_list(group.get("exit"))
        # Default to True for groups from before this field existed, so older
        # stored batches aren't retroactively (and incorrectly) flagged as
        # identity-less just because the field is missing.
        entry_has_identity = bool(group.get("entry_has_identity", True))
        trigger_ids = entry_trigger_ids + exit_trigger_ids
        if not trigger_ids:
            repositories.upsert_filter_confidence_result(
                db,
                batch_id=batch_id,
                group_key=group_key,
                location_id=location_id,
                score=0,
                need_deep_analysis=False,
                reason="no_trigger_ids",
                factor_payload={"group": dict(group)},
            )
            analyzed_count += 1
            continue
        trigger_rows: list[dict[str, Any]] = []
        for trigger_id in trigger_ids:
            try:
                trigger_rows.append(repositories.get_trigger(db, trigger_id))
            except Exception:
                logger.exception("Could not load trigger for confidence analysis trigger_id=%s", trigger_id)
        trigger_times = [
            _coerce_datetime_value(row.get("trigger_time"))
            for row in trigger_rows
            if row.get("trigger_time") is not None
        ]
        trigger_times = [value for value in trigger_times if value is not None]
        if len(trigger_times) < 2:
            repositories.upsert_filter_confidence_result(
                db,
                batch_id=batch_id,
                group_key=group_key,
                location_id=location_id,
                score=0,
                need_deep_analysis=False,
                reason="insufficient_trigger_times",
                factor_payload={"trigger_ids": trigger_ids},
            )
            analyzed_count += 1
            continue
        start_time = min(trigger_times)
        end_time = max(trigger_times)
        from . import transaction_assignment
        transactions, assignment_report = transaction_assignment.assign(
            db, batch_id=batch_id, location_id=location_id, group=group,
            start_time=start_time, end_time=end_time)
        issue_transactions = repositories.list_non_paid_transactions_for_session_window(
            db,
            location_id=location_id,
            start_time=start_time,
            end_time=end_time,
        )
        issue_transactions, normal_payment_retries = _reconcile_pending_payment_retries(issue_transactions, transactions)
        minus_alerts = repositories.list_minus_button_alerts_for_window(
            db,
            location_id=location_id,
            # tds_thief_alert.createdAt is stored in UTC, while start_time/
            # end_time (from trigger_event.trigger_time) are naive local -
            # see _local_naive_to_utc.
            start_time=_local_naive_to_utc(start_time),
            end_time=_local_naive_to_utc(end_time),
        )
        total_quantity = sum(_coerce_int(row.get("total_items")) for row in transactions)
        total_value = 0.0
        for row in transactions:
            total_value += _coerce_number(row.get("total_amount"), 0.0)
        duration_seconds = max(0.0, (end_time - start_time).total_seconds())
        carry_score = _coerce_number(
            _read_group_value(group, "carry_something_from_store_score", "carry_score"),
            0.0,
        )
        before_is_yellow_bag = _read_group_value(group, "before_is_yellow_bag")
        after_is_yellow_bag = _read_group_value(group, "after_is_yellow_bag")

        paid_transaction_count = len(transactions)
        issue_transaction_count = len(issue_transactions)
        low_purchase = (
            paid_transaction_count == 0
            or total_quantity <= settings.filter_low_purchase_quantity
            or (0 < total_value <= settings.filter_low_purchase_value)
        )
        final_paid_receipt = transactions[-1] if transactions else None
        final_paid_time = _transaction_event_time(final_paid_receipt) if final_paid_receipt else None
        final_paid_is_low = bool(
            final_paid_receipt
            and (
                _coerce_int(final_paid_receipt.get("total_items")) <= settings.filter_low_purchase_quantity
                or (
                    0
                    < _coerce_number(final_paid_receipt.get("total_amount"), 0.0)
                    <= settings.filter_low_purchase_value
                )
            )
        )
        issue_before_final_paid = bool(
            final_paid_time
            and any(
                _seconds_between(final_paid_time, issue_time) >= 0
                for row in issue_transactions
                if (issue_time := _transaction_event_time(row)) is not None
            )
        )
        # Prolonged Scan Low Purchase: initiatedAt (start scanning) to
        # Formatted Timestamp (finished scanning, chose payment method) took
        # unusually long for how little was actually bought - reuses
        # final_paid_is_low rather than a separate quantity check, since "low
        # purchase" already means the same thing here. Reads transaction_time
        # directly (NOT final_paid_time/_transaction_event_time, which prefers
        # created_at - a separate UTC audit timestamp, not the local POS event
        # time this scan-duration math needs).
        final_paid_initiated_at = (
            _utc_naive_to_local(_coerce_datetime_value(final_paid_receipt.get("initiated_at")))
            if final_paid_receipt
            else None
        )
        final_paid_scan_end = (
            _coerce_datetime_value(final_paid_receipt.get("transaction_time")) if final_paid_receipt else None
        )
        scan_duration_seconds = (
            max(0.0, (final_paid_scan_end - final_paid_initiated_at).total_seconds())
            if final_paid_initiated_at and final_paid_scan_end
            else None
        )
        prolonged_scan = (
            scan_duration_seconds is not None and scan_duration_seconds >= settings.filter_prolonged_scan_seconds
        )
        multiple_issue_hit, multiple_issue_evidence = _has_short_period_transaction_issues(
            issue_transactions,
            settings.filter_transaction_issue_short_period_seconds,
        )
        related_minus_alert_ids = _match_alert_ids_near_transactions(
            minus_alerts,
            issue_transactions,
            settings.filter_transaction_issue_short_period_seconds,
        )
        long_stay = duration_seconds >= settings.filter_long_stay_seconds
        total_customer = _coerce_int(_read_group_value(group, "total_customer", "customer_count"), 0)
        unusual_group_size_result = (
            _evaluate_unusual_group_size(
                db,
                batch_id=batch_id,
                location_id=location_id,
                trigger_rows=trigger_rows,
                entry_trigger_ids=entry_trigger_ids,
                total_customer=total_customer,
            )
            if _filter_factor_enabled(factor_settings, "unusual_group_size")
            else {"hit": False, "reason": "unusual_group_size_disabled", "current_total_customer": total_customer}
        )
        country_code_result: dict[str, Any] = {"hit": False, "reason": "not_evaluated"}
        carry_ai_result: dict[str, Any] = {"hit": False, "reason": "not_evaluated"}

        reasons: list[str] = []
        factor_details: dict[str, Any] = {}
        triggered_factors: list[str] = []
        should_continue_filtering = True

        if should_continue_filtering and _apply_filter_factor(
            reasons=reasons,
            factor_details=factor_details,
            factors=factor_settings,
            factor_code="long_stay_low_purchase",
            hit=long_stay and low_purchase and total_value > 0,
            reason="long_stay_low_purchase",
            evidence={
                "duration_seconds": duration_seconds,
                "paid_transaction_count": paid_transaction_count,
                "total_quantity": total_quantity,
                "total_value": total_value,
            },
        ):
            triggered_factors.append("long_stay_low_purchase")
            should_continue_filtering = False
        if should_continue_filtering and _apply_filter_factor(
            reasons=reasons,
            factor_details=factor_details,
            factors=factor_settings,
            factor_code="prolonged_scan_low_purchase",
            hit=prolonged_scan and final_paid_is_low,
            reason="prolonged_scan_low_purchase",
            evidence={
                "scan_duration_seconds": scan_duration_seconds,
                "final_paid_receipt": _transaction_summary([final_paid_receipt])[0] if final_paid_receipt else None,
                "final_paid_is_low": final_paid_is_low,
            },
        ):
            triggered_factors.append("prolonged_scan_low_purchase")
            should_continue_filtering = False
        if should_continue_filtering and _apply_filter_factor(
            reasons=reasons,
            factor_details=factor_details,
            factors=factor_settings,
            factor_code="transaction_issue_low_purchase",
            hit=issue_before_final_paid and final_paid_is_low,
            reason="transaction_issue_low_purchase",
            evidence={
                "issue_transaction_count": issue_transaction_count,
                "normal_payment_retry_count": len(normal_payment_retries),
                "paid_transaction_count": paid_transaction_count,
                "total_quantity": total_quantity,
                "total_value": total_value,
                "final_paid_receipt": _transaction_summary([final_paid_receipt])[0] if final_paid_receipt else None,
                "issue_before_final_paid": issue_before_final_paid,
            },
        ):
            triggered_factors.append("transaction_issue_low_purchase")
            should_continue_filtering = False
        if should_continue_filtering and _apply_filter_factor(
            reasons=reasons,
            factor_details=factor_details,
            factors=factor_settings,
            factor_code="multiple_transaction_issues",
            hit=multiple_issue_hit,
            reason="multiple_transaction_issues",
            evidence={
                **multiple_issue_evidence,
                "normal_payment_retry_count": len(normal_payment_retries),
                "related_minus_alert_ids": related_minus_alert_ids,
                "issue_transactions": _transaction_summary(issue_transactions),
            },
        ):
            triggered_factors.append("multiple_transaction_issues")
            should_continue_filtering = False
        if should_continue_filtering and _apply_filter_factor(
            reasons=reasons,
            factor_details=factor_details,
            factors=factor_settings,
            factor_code="multiple_minus_button_alert",
            hit=len(minus_alerts) > 0,
            reason="multiple_minus_button_alert",
            evidence={"alert_count": len(minus_alerts), "alert_ids": [row.get("id") for row in minus_alerts]},
        ):
            triggered_factors.append("multiple_minus_button_alert")
            should_continue_filtering = False
        if should_continue_filtering and _apply_filter_factor(
            reasons=reasons,
            factor_details=factor_details,
            factors=factor_settings,
            factor_code="unusual_group_size",
            hit=_as_boolish(unusual_group_size_result.get("hit")),
            reason="unusual_group_size",
            evidence=unusual_group_size_result,
        ):
            triggered_factors.append("unusual_group_size")
            should_continue_filtering = False
        if should_continue_filtering and _apply_filter_factor(
            reasons=reasons,
            factor_details=factor_details,
            factors=factor_settings,
            factor_code="customer_risk_history",
            hit=False,
            reason="customer_risk_history",
            evidence={"implemented": False, "message": "Skipped until grouping returns stable customer identity."},
        ):
            triggered_factors.append("customer_risk_history")
            should_continue_filtering = False

        if should_continue_filtering and _filter_factor_enabled(factor_settings, "country_code_check"):
            country_code_result = _evaluate_country_code_check(
                db,
                location_id=location_id,
                trigger_rows=trigger_rows,
            )
        elif not should_continue_filtering:
            _mark_filter_factor_skipped(
                factor_details=factor_details,
                factors=factor_settings,
                factor_code="country_code_check",
                reason="skipped_after_previous_factor_hit",
            )
        if should_continue_filtering and _apply_filter_factor(
            reasons=reasons,
            factor_details=factor_details,
            factors=factor_settings,
            factor_code="country_code_check",
            hit=_as_boolish(country_code_result.get("hit")),
            reason="country_code_check",
            evidence=country_code_result,
        ):
            triggered_factors.append("country_code_check")
            should_continue_filtering = False

        if should_continue_filtering:
            carry_signal = (
                carry_score >= settings.filter_carry_score_threshold
                or not _as_boolish(before_is_yellow_bag)
                and _as_boolish(after_is_yellow_bag)
            )
            carry_ai_result = (
                _evaluate_carry_item_signal_with_ai(
                    db,
                    batch_id=batch_id,
                    group_key=group_key,
                    location_id=location_id,
                    trigger_ids=trigger_ids,
                    group=group,
                    transactions=transactions,
                    total_quantity=total_quantity,
                    total_value=total_value,
                )
                if _filter_factor_enabled(factor_settings, "carry_item_signal")
                else {
                    "hit": carry_signal,
                    "score": carry_score,
                    "reason": "carry_item_signal_disabled",
                    "source": "legacy_carry_skipped_disabled",
                    "evidence": _group_carry_evidence(group),
                }
            )
        else:
            _mark_filter_factor_skipped(
                factor_details=factor_details,
                factors=factor_settings,
                factor_code="carry_item_signal",
                reason="skipped_after_previous_factor_hit",
            )
        if should_continue_filtering and _apply_filter_factor(
            reasons=reasons,
            factor_details=factor_details,
            factors=factor_settings,
            factor_code="carry_item_signal",
            # Jev only flags suspicious. The legacy provider keeps its
            # insufficient-evidence + low-purchase escalation on rollback.
            hit=_carry_factor_hit(carry_ai_result, low_purchase),
            reason="carry_item_signal",
            evidence=carry_ai_result,
        ):
            triggered_factors.append("carry_item_signal")

        score = float(len(triggered_factors))
        need_deep_analysis = bool(triggered_factors)
        repositories.upsert_filter_confidence_result(
            db,
            batch_id=batch_id,
            group_key=group_key,
            location_id=location_id,
            score=score,
            need_deep_analysis=need_deep_analysis,
            reason=", ".join(reasons) if reasons else "low_confidence",
            factor_payload={
                "duration_seconds": duration_seconds,
                "transaction_count": len(transactions),
                "issue_transaction_count": issue_transaction_count,
                "minus_button_alert_count": len(minus_alerts),
                "total_quantity": total_quantity,
                "total_value": total_value,
                "low_purchase": low_purchase,
                "final_paid_is_low": final_paid_is_low,
                "issue_before_final_paid": issue_before_final_paid,
                "carry_something_from_store_score": carry_score,
                "before_is_yellow_bag": before_is_yellow_bag,
                "after_is_yellow_bag": after_is_yellow_bag,
                "carry_ai_result": carry_ai_result,
                "country_code_result": country_code_result,
                "unusual_group_size_result": unusual_group_size_result,
                "total_customer": total_customer,
                "transaction_assignment": assignment_report,
                "transactions": _transaction_summary(transactions),
                "issue_transactions": _transaction_summary(issue_transactions),
                "normal_payment_retries": _transaction_summary(normal_payment_retries),
                "minus_alerts": [
                    {
                        "id": row.get("id"),
                        "method": row.get("method"),
                        "detail": row.get("detail"),
                        "created_at": row.get("created_at"),
                    }
                    for row in minus_alerts
                ],
                "trigger_ids": trigger_ids,
                "entry_trigger_ids": entry_trigger_ids,
                "exit_trigger_ids": exit_trigger_ids,
                "entry_has_identity": entry_has_identity,
                "session_window_start": start_time.isoformat(),
                "session_window_end": end_time.isoformat(),
                "factor_settings": factor_settings,
                "factor_details": factor_details,
                "triggered_factors": triggered_factors,
                "decision_rule": "any_enabled_factor_hit",
            },
        )
        analyzed_count += 1
        try:
            from . import confidence_media
            queued_video_asset_ids.update(confidence_media.queue_for_group(db, batch_id=batch_id, group_key=group_key))
        except Exception:
            logger.exception("Could not queue confidence evidence batch_id=%s group_key=%s", batch_id, group_key)
    return {
        "ok": True,
        "batch_id": batch_id,
        "analyzed_count": analyzed_count,
        "promoted_count": promoted_count_total,
        "session_count": 0,
        "session_ids": [],
        "queued_video_asset_ids": sorted(queued_video_asset_ids),
    }


def score_confidence_for_single_group(
    db: Session,
    *,
    batch_id: int,
    location_id: int,
    group: Mapping[str, Any],
    group_index: int,
    factor_settings: Any,
    created_session_ids: set[int],
    queued_video_asset_ids: set[int],
) -> dict[str, int]:
    from . import transaction_assignment
    transaction_assignment.require_enabled(db)
    # Scores exactly one group and writes its filter_confidence_result -
    # duplicated from the per-group body of
    # _run_theft_confidence_for_grouping_batch_locked() (rather than shared)
    # so a manually-added group can be scored immediately via
    # add_manual_group_to_grouping_batch(), without touching or risking the
    # existing whole-batch pipeline that every other batch depends on.
    if not isinstance(group, Mapping):
        return {"analyzed_count": 0, "promoted_count": 0}
    group_key = str(group.get("group_id") or group.get("id") or group_index)
    entry_trigger_ids = _group_trigger_id_list(group.get("entry"))
    exit_trigger_ids = _group_trigger_id_list(group.get("exit"))
    entry_has_identity = bool(group.get("entry_has_identity", True))
    trigger_ids = entry_trigger_ids + exit_trigger_ids
    if not trigger_ids:
        repositories.upsert_filter_confidence_result(
            db,
            batch_id=batch_id,
            group_key=group_key,
            location_id=location_id,
            score=0,
            need_deep_analysis=False,
            reason="no_trigger_ids",
            factor_payload={"group": dict(group)},
        )
        return {"analyzed_count": 1, "promoted_count": 0}
    trigger_rows: list[dict[str, Any]] = []
    for trigger_id in trigger_ids:
        try:
            trigger_rows.append(repositories.get_trigger(db, trigger_id))
        except Exception:
            logger.exception("Could not load trigger for confidence analysis trigger_id=%s", trigger_id)
    trigger_times = [
        _coerce_datetime_value(row.get("trigger_time"))
        for row in trigger_rows
        if row.get("trigger_time") is not None
    ]
    trigger_times = [value for value in trigger_times if value is not None]
    if len(trigger_times) < 2:
        repositories.upsert_filter_confidence_result(
            db,
            batch_id=batch_id,
            group_key=group_key,
            location_id=location_id,
            score=0,
            need_deep_analysis=False,
            reason="insufficient_trigger_times",
            factor_payload={"trigger_ids": trigger_ids},
        )
        return {"analyzed_count": 1, "promoted_count": 0}
    start_time = min(trigger_times)
    end_time = max(trigger_times)
    from . import transaction_assignment
    transactions, assignment_report = transaction_assignment.assign(
        db, batch_id=batch_id, location_id=location_id, group=group,
        start_time=start_time, end_time=end_time)
    issue_transactions = repositories.list_non_paid_transactions_for_session_window(
        db,
        location_id=location_id,
        start_time=start_time,
        end_time=end_time,
    )
    issue_transactions, normal_payment_retries = _reconcile_pending_payment_retries(issue_transactions, transactions)
    minus_alerts = repositories.list_minus_button_alerts_for_window(
        db,
        location_id=location_id,
        # tds_thief_alert.createdAt is stored in UTC, while start_time/
        # end_time (from trigger_event.trigger_time) are naive local - see
        # _local_naive_to_utc.
        start_time=_local_naive_to_utc(start_time),
        end_time=_local_naive_to_utc(end_time),
    )
    total_quantity = sum(_coerce_int(row.get("total_items")) for row in transactions)
    total_value = 0.0
    for row in transactions:
        total_value += _coerce_number(row.get("total_amount"), 0.0)
    duration_seconds = max(0.0, (end_time - start_time).total_seconds())
    carry_score = _coerce_number(
        _read_group_value(group, "carry_something_from_store_score", "carry_score"),
        0.0,
    )
    before_is_yellow_bag = _read_group_value(group, "before_is_yellow_bag")
    after_is_yellow_bag = _read_group_value(group, "after_is_yellow_bag")

    paid_transaction_count = len(transactions)
    issue_transaction_count = len(issue_transactions)
    low_purchase = (
        paid_transaction_count == 0
        or total_quantity <= settings.filter_low_purchase_quantity
        or (0 < total_value <= settings.filter_low_purchase_value)
    )
    final_paid_receipt = transactions[-1] if transactions else None
    final_paid_time = _transaction_event_time(final_paid_receipt) if final_paid_receipt else None
    final_paid_is_low = bool(
        final_paid_receipt
        and (
            _coerce_int(final_paid_receipt.get("total_items")) <= settings.filter_low_purchase_quantity
            or (
                0
                < _coerce_number(final_paid_receipt.get("total_amount"), 0.0)
                <= settings.filter_low_purchase_value
            )
        )
    )
    issue_before_final_paid = bool(
        final_paid_time
        and any(
            _seconds_between(final_paid_time, issue_time) >= 0
            for row in issue_transactions
            if (issue_time := _transaction_event_time(row)) is not None
        )
    )
    final_paid_initiated_at = (
        _utc_naive_to_local(_coerce_datetime_value(final_paid_receipt.get("initiated_at")))
        if final_paid_receipt
        else None
    )
    final_paid_scan_end = (
        _coerce_datetime_value(final_paid_receipt.get("transaction_time")) if final_paid_receipt else None
    )
    scan_duration_seconds = (
        max(0.0, (final_paid_scan_end - final_paid_initiated_at).total_seconds())
        if final_paid_initiated_at and final_paid_scan_end
        else None
    )
    prolonged_scan = (
        scan_duration_seconds is not None and scan_duration_seconds >= settings.filter_prolonged_scan_seconds
    )
    multiple_issue_hit, multiple_issue_evidence = _has_short_period_transaction_issues(
        issue_transactions,
        settings.filter_transaction_issue_short_period_seconds,
    )
    related_minus_alert_ids = _match_alert_ids_near_transactions(
        minus_alerts,
        issue_transactions,
        settings.filter_transaction_issue_short_period_seconds,
    )
    long_stay = duration_seconds >= settings.filter_long_stay_seconds
    total_customer = _coerce_int(_read_group_value(group, "total_customer", "customer_count"), 0)
    unusual_group_size_result = (
        _evaluate_unusual_group_size(
            db,
            batch_id=batch_id,
            location_id=location_id,
            trigger_rows=trigger_rows,
            entry_trigger_ids=entry_trigger_ids,
            total_customer=total_customer,
        )
        if _filter_factor_enabled(factor_settings, "unusual_group_size")
        else {"hit": False, "reason": "unusual_group_size_disabled", "current_total_customer": total_customer}
    )
    country_code_result: dict[str, Any] = {"hit": False, "reason": "not_evaluated"}
    carry_ai_result: dict[str, Any] = {"hit": False, "reason": "not_evaluated"}

    reasons: list[str] = []
    factor_details: dict[str, Any] = {}
    triggered_factors: list[str] = []
    should_continue_filtering = True

    if should_continue_filtering and _apply_filter_factor(
        reasons=reasons,
        factor_details=factor_details,
        factors=factor_settings,
        factor_code="long_stay_low_purchase",
        hit=long_stay and low_purchase and total_value > 0,
        reason="long_stay_low_purchase",
        evidence={
            "duration_seconds": duration_seconds,
            "paid_transaction_count": paid_transaction_count,
            "total_quantity": total_quantity,
            "total_value": total_value,
        },
    ):
        triggered_factors.append("long_stay_low_purchase")
        should_continue_filtering = False
    if should_continue_filtering and _apply_filter_factor(
        reasons=reasons,
        factor_details=factor_details,
        factors=factor_settings,
        factor_code="prolonged_scan_low_purchase",
        hit=prolonged_scan and final_paid_is_low,
        reason="prolonged_scan_low_purchase",
        evidence={
            "scan_duration_seconds": scan_duration_seconds,
            "final_paid_receipt": _transaction_summary([final_paid_receipt])[0] if final_paid_receipt else None,
            "final_paid_is_low": final_paid_is_low,
        },
    ):
        triggered_factors.append("prolonged_scan_low_purchase")
        should_continue_filtering = False
    if should_continue_filtering and _apply_filter_factor(
        reasons=reasons,
        factor_details=factor_details,
        factors=factor_settings,
        factor_code="transaction_issue_low_purchase",
        hit=issue_before_final_paid and final_paid_is_low,
        reason="transaction_issue_low_purchase",
        evidence={
            "issue_transaction_count": issue_transaction_count,
            "normal_payment_retry_count": len(normal_payment_retries),
            "paid_transaction_count": paid_transaction_count,
            "total_quantity": total_quantity,
            "total_value": total_value,
            "final_paid_receipt": _transaction_summary([final_paid_receipt])[0] if final_paid_receipt else None,
            "issue_before_final_paid": issue_before_final_paid,
        },
    ):
        triggered_factors.append("transaction_issue_low_purchase")
        should_continue_filtering = False
    if should_continue_filtering and _apply_filter_factor(
        reasons=reasons,
        factor_details=factor_details,
        factors=factor_settings,
        factor_code="multiple_transaction_issues",
        hit=multiple_issue_hit,
        reason="multiple_transaction_issues",
        evidence={
            **multiple_issue_evidence,
            "normal_payment_retry_count": len(normal_payment_retries),
            "related_minus_alert_ids": related_minus_alert_ids,
            "issue_transactions": _transaction_summary(issue_transactions),
        },
    ):
        triggered_factors.append("multiple_transaction_issues")
        should_continue_filtering = False
    if should_continue_filtering and _apply_filter_factor(
        reasons=reasons,
        factor_details=factor_details,
        factors=factor_settings,
        factor_code="multiple_minus_button_alert",
        hit=len(minus_alerts) > 0,
        reason="multiple_minus_button_alert",
        evidence={"alert_count": len(minus_alerts), "alert_ids": [row.get("id") for row in minus_alerts]},
    ):
        triggered_factors.append("multiple_minus_button_alert")
        should_continue_filtering = False
    if should_continue_filtering and _apply_filter_factor(
        reasons=reasons,
        factor_details=factor_details,
        factors=factor_settings,
        factor_code="unusual_group_size",
        hit=_as_boolish(unusual_group_size_result.get("hit")),
        reason="unusual_group_size",
        evidence=unusual_group_size_result,
    ):
        triggered_factors.append("unusual_group_size")
        should_continue_filtering = False
    if should_continue_filtering and _apply_filter_factor(
        reasons=reasons,
        factor_details=factor_details,
        factors=factor_settings,
        factor_code="customer_risk_history",
        hit=False,
        reason="customer_risk_history",
        evidence={"implemented": False, "message": "Skipped until grouping returns stable customer identity."},
    ):
        triggered_factors.append("customer_risk_history")
        should_continue_filtering = False

    if should_continue_filtering and _filter_factor_enabled(factor_settings, "country_code_check"):
        country_code_result = _evaluate_country_code_check(
            db,
            location_id=location_id,
            trigger_rows=trigger_rows,
        )
    elif not should_continue_filtering:
        _mark_filter_factor_skipped(
            factor_details=factor_details,
            factors=factor_settings,
            factor_code="country_code_check",
            reason="skipped_after_previous_factor_hit",
        )
    if should_continue_filtering and _apply_filter_factor(
        reasons=reasons,
        factor_details=factor_details,
        factors=factor_settings,
        factor_code="country_code_check",
        hit=_as_boolish(country_code_result.get("hit")),
        reason="country_code_check",
        evidence=country_code_result,
    ):
        triggered_factors.append("country_code_check")
        should_continue_filtering = False

    if should_continue_filtering:
        carry_signal = (
            carry_score >= settings.filter_carry_score_threshold
            or not _as_boolish(before_is_yellow_bag)
            and _as_boolish(after_is_yellow_bag)
        )
        carry_ai_result = (
            _evaluate_carry_item_signal_with_ai(
                db,
                batch_id=batch_id,
                group_key=group_key,
                location_id=location_id,
                trigger_ids=trigger_ids,
                group=group,
                transactions=transactions,
                total_quantity=total_quantity,
                total_value=total_value,
            )
            if _filter_factor_enabled(factor_settings, "carry_item_signal")
            else {
                "hit": carry_signal,
                "score": carry_score,
                "reason": "carry_item_signal_disabled",
                "source": "legacy_carry_skipped_disabled",
                "evidence": _group_carry_evidence(group),
            }
        )
    else:
        _mark_filter_factor_skipped(
            factor_details=factor_details,
            factors=factor_settings,
            factor_code="carry_item_signal",
            reason="skipped_after_previous_factor_hit",
        )
    if should_continue_filtering and _apply_filter_factor(
        reasons=reasons,
        factor_details=factor_details,
        factors=factor_settings,
        factor_code="carry_item_signal",
        # Same Jev/legacy policy as scheduled confidence analysis.
        hit=_carry_factor_hit(carry_ai_result, low_purchase),
        reason="carry_item_signal",
        evidence=carry_ai_result,
    ):
        triggered_factors.append("carry_item_signal")

    score = float(len(triggered_factors))
    need_deep_analysis = bool(triggered_factors)
    repositories.upsert_filter_confidence_result(
        db,
        batch_id=batch_id,
        group_key=group_key,
        location_id=location_id,
        score=score,
        need_deep_analysis=need_deep_analysis,
        reason=", ".join(reasons) if reasons else "low_confidence",
        factor_payload={
            "duration_seconds": duration_seconds,
            "transaction_count": len(transactions),
            "issue_transaction_count": issue_transaction_count,
            "minus_button_alert_count": len(minus_alerts),
            "total_quantity": total_quantity,
            "total_value": total_value,
            "low_purchase": low_purchase,
            "final_paid_is_low": final_paid_is_low,
            "issue_before_final_paid": issue_before_final_paid,
            "carry_something_from_store_score": carry_score,
            "before_is_yellow_bag": before_is_yellow_bag,
            "after_is_yellow_bag": after_is_yellow_bag,
            "carry_ai_result": carry_ai_result,
            "country_code_result": country_code_result,
            "unusual_group_size_result": unusual_group_size_result,
            "total_customer": total_customer,
            "transaction_assignment": assignment_report,
            "transactions": _transaction_summary(transactions),
            "issue_transactions": _transaction_summary(issue_transactions),
            "normal_payment_retries": _transaction_summary(normal_payment_retries),
            "minus_alerts": [
                {
                    "id": row.get("id"),
                    "method": row.get("method"),
                    "detail": row.get("detail"),
                    "created_at": row.get("created_at"),
                }
                for row in minus_alerts
            ],
            "trigger_ids": trigger_ids,
            "entry_trigger_ids": entry_trigger_ids,
            "exit_trigger_ids": exit_trigger_ids,
            "entry_has_identity": entry_has_identity,
            "session_window_start": start_time.isoformat(),
            "session_window_end": end_time.isoformat(),
            "factor_settings": factor_settings,
            "factor_details": factor_details,
            "triggered_factors": triggered_factors,
            "decision_rule": "any_enabled_factor_hit",
        },
    )
    promoted_count_total = 0
    try:
        from . import confidence_media
        queued_video_asset_ids.update(confidence_media.queue_for_group(db, batch_id=batch_id, group_key=group_key))
    except Exception:
        logger.exception("Could not queue confidence evidence batch_id=%s group_key=%s", batch_id, group_key)
    return {"analyzed_count": 1, "promoted_count": promoted_count_total}


def run_pending_theft_confidence_batches(db: Session, *, limit: int = 10) -> dict[str, Any]:
    candidates = repositories.list_pending_theft_confidence_batches(db, limit=max(1, min(limit, 50)))
    results: list[dict[str, Any]] = []
    for candidate in candidates:
        batch_id = int(candidate["id"])
        try:
            result = run_theft_confidence_for_grouping_batch(db, batch_id=batch_id)
            results.append({"batch_id": batch_id, "status": "success", **result})
        except Exception as exc:
            logger.exception("Theft confidence failed for batch_id=%s", batch_id)
            try:
                repositories.upsert_filter_confidence_result(
                    db,
                    batch_id=batch_id,
                    group_key="__error__",
                    location_id=int(candidate.get("location_id") or 0),
                    score=0,
                    need_deep_analysis=False,
                    reason="confidence_error",
                    factor_payload={"error": str(exc)},
                )
            except Exception:
                logger.exception("Could not persist theft confidence error for batch_id=%s", batch_id)
            results.append({"batch_id": batch_id, "status": "failed", "error": str(exc)})
    return {
        "ok": True,
        "requested_limit": limit,
        "queued_count": len(candidates),
        "processed_count": len(results),
        "success_count": sum(1 for item in results if item.get("status") == "success"),
        "failed_count": sum(1 for item in results if item.get("status") == "failed"),
        "results": results,
    }


def _prepare_session_kiosk_pipeline(
    db: Session,
    *,
    session_id: int,
    location_id: int,
    session_start_time: datetime,
    session_end_time: datetime,
    exit_trigger_time: datetime | None = None,
) -> tuple[int, dict[str, Any], list[tuple[datetime, datetime]]]:
    from . import transaction_assignment
    authoritative = transaction_assignment.for_session(db, session_id)
    paid_transactions = authoritative if authoritative is not None else repositories.list_paid_transactions_for_session_window(
        db,
        location_id=location_id,
        start_time=session_start_time,
        end_time=session_end_time,
    )

    repositories.delete_session_transactions(db, session_id)
    total_transaction_items = 0
    raw_windows: list[tuple[datetime, datetime]] = []
    transaction_summaries: list[dict[str, Any]] = []
    for candidate_index, transaction in enumerate(paid_transactions, start=1):
        transaction_time = _coerce_datetime_value(transaction.get("transaction_time"))
        if transaction_time is None:
            continue
        total_items = int(transaction.get("total_items") or 0)
        total_transaction_items += total_items
        window_start, window_end = _build_transaction_window_bounds(
            initiated_at=_utc_naive_to_local(_coerce_datetime_value(transaction.get("initiated_at"))),
            payment_attempt_at=_utc_naive_to_local(_coerce_datetime_value(transaction.get("payment_attempt_at"))),
            fallback_time=transaction_time,
            exit_trigger_time=exit_trigger_time,
        )
        raw_windows.append((window_start, window_end))
        transaction_summaries.append(
            {
                "candidate_index": candidate_index,
                "transaction_id": transaction.get("transaction_id"),
                "receipt_number": transaction.get("receipt_number"),
                "transaction_time": transaction_time.isoformat() if hasattr(transaction_time, "isoformat") else transaction_time,
                "total_items": total_items,
                "total_amount": transaction.get("total_amount"),
                "window_start": window_start.isoformat(),
                "window_end": window_end.isoformat(),
                "raw_payload": {
                    **dict(transaction),
                    "window_start": window_start.isoformat(),
                    "window_end": window_end.isoformat(),
                },
            }
        )

    merged_windows = _merge_time_windows(raw_windows)
    identification_summary: dict[str, Any] | None = None
    selected_windows = list(merged_windows)
    if len(transaction_summaries) == 1:
        selected = transaction_summaries[0]
        selected_transaction_id = repositories.create_transaction(
            db,
            session_id,
            {
                "receipt_number": str(selected.get("receipt_number") or selected.get("transaction_id") or ""),
                "transaction_time": _coerce_datetime_value(selected.get("transaction_time")),
                "total_items": int(selected.get("total_items") or 0),
                "total_amount": selected.get("total_amount"),
                "raw_payload": dict(selected.get("raw_payload") or {}),
            },
        )
        selected["session_transaction_id"] = selected_transaction_id
    elif len(transaction_summaries) > 1 and authoritative is None:
        candidates = [dict(item.get("raw_payload") or {}) for item in transaction_summaries]
        matched_transactions, identification_summary = _identify_kiosk_transactions_for_session(
            db,
            session_id=session_id,
            location_id=location_id,
            candidates=candidates,
        )
        matched_receipts = {
            str(transaction.get("receipt_number") or "")
            for transaction in matched_transactions
            if transaction.get("receipt_number") is not None
        }
        selected_summaries = [
            item for item in transaction_summaries if str(item.get("receipt_number") or "") in matched_receipts
        ]
        selected_windows = [
            (_coerce_datetime_value(item["window_start"]), _coerce_datetime_value(item["window_end"]))
            for item in selected_summaries
        ]
        for selected in selected_summaries:
            selected_transaction_id = repositories.create_transaction(
                db,
                session_id,
                {
                    "receipt_number": str(selected.get("receipt_number") or selected.get("transaction_id") or ""),
                    "transaction_time": _coerce_datetime_value(selected.get("transaction_time")),
                    "total_items": int(selected.get("total_items") or 0),
                    "total_amount": selected.get("total_amount"),
                    "raw_payload": dict(selected.get("raw_payload") or {}),
                },
            )
            selected["session_transaction_id"] = selected_transaction_id

    if authoritative is not None:
        transaction_assignment.sync_session(db, session_id, authoritative)
        identification_summary = {"source": "confidence_transaction_assignment", "status": "confirmed"}

    session_close_summary = {
        "session_close_pipeline": {
            "session_start_time": session_start_time.isoformat() if hasattr(session_start_time, "isoformat") else session_start_time,
            "session_end_time": session_end_time.isoformat() if hasattr(session_end_time, "isoformat") else session_end_time,
            "paid_transaction_count": len(transaction_summaries),
            "paid_transactions": transaction_summaries,
            "merged_kiosk_windows": [
                {
                    "start_time": start.isoformat(),
                    "end_time": end.isoformat(),
                }
                for start, end in merged_windows
            ],
            "selected_kiosk_windows": [
                {
                    "start_time": start.isoformat(),
                    "end_time": end.isoformat(),
                }
                for start, end in selected_windows
            ],
            "transaction_identification": identification_summary,
            "queued_kiosk_video_asset_ids": [],
        }
    }
    return total_transaction_items, session_close_summary, selected_windows


def _resolve_shared_kiosk_video_session(
    db: Session,
    *,
    video_asset_id: int,
    video_path: str,
    session_ids: list[int],
) -> tuple[int | None, dict[str, Any]]:
    unique_session_ids = list(dict.fromkeys(int(session_id) for session_id in session_ids))
    video_asset = repositories.get_video_asset(db, video_asset_id)
    captured_start = _coerce_datetime_value(video_asset.get("captured_start_time"))
    captured_end = _coerce_datetime_value(video_asset.get("captured_end_time"))
    video_midpoint = None
    if captured_start is not None and captured_end is not None:
        video_midpoint = captured_start + (captured_end - captured_start) / 2
    details: dict[str, Any] = {
        "video_asset_id": int(video_asset_id),
        "candidate_session_ids": unique_session_ids,
        "method": "temporal_heuristic",
        "session_scores": {},
    }
    if len(unique_session_ids) == 1:
        chosen_session_id = unique_session_ids[0]
        details["chosen_session_id"] = chosen_session_id
        details["reason"] = "single_candidate"
        return chosen_session_id, details

    score_rows: list[tuple[int, tuple[int, float, float]]] = []
    for session_id in unique_session_ids:
        session = repositories.get_session(db, session_id)
        session_start = _coerce_datetime_value(session.get("start_time"))
        session_end = _resolve_session_effective_end_time(db, session_id)
        overlap_seconds = _time_window_overlap_seconds(
            captured_start,
            captured_end,
            session_start,
            session_end,
        )
        transaction_distance_seconds = (
            _seconds_to_nearest_transaction(db, session_id, video_midpoint)
            if video_midpoint is not None
            else float("inf")
        )
        transaction_hit = 1 if transaction_distance_seconds <= 60.0 else 0
        details["session_scores"][str(session_id)] = {
            "transaction_hit": transaction_hit,
            "overlap_seconds": overlap_seconds,
            "transaction_distance_seconds": None if transaction_distance_seconds == float("inf") else transaction_distance_seconds,
            "session_start": session_start.isoformat() if session_start is not None else None,
            "session_end": session_end.isoformat() if session_end is not None else None,
        }
        score_rows.append((session_id, (transaction_hit, overlap_seconds, -transaction_distance_seconds)))

    score_rows.sort(key=lambda item: item[1], reverse=True)
    if not score_rows:
        details["reason"] = "no_candidate_scores"
        return None, details

    best_session_id, best_score = score_rows[0]
    second_score = score_rows[1][1] if len(score_rows) > 1 else None
    details["best_score"] = {
        "transaction_hit": best_score[0],
        "overlap_seconds": best_score[1],
        "negative_transaction_distance_seconds": best_score[2],
    }
    if second_score is not None:
        details["second_best_score"] = {
            "transaction_hit": second_score[0],
            "overlap_seconds": second_score[1],
            "negative_transaction_distance_seconds": second_score[2],
        }
    if second_score is not None and best_score == second_score:
        details["reason"] = "score_margin_too_small"
        return None, details
    if best_score[0] == 0 and best_score[1] <= KIOSK_OWNERSHIP_MIN_MARGIN_SECONDS:
        details["reason"] = "insufficient_temporal_signal"
        return None, details
    details["chosen_session_id"] = int(best_session_id)
    details["reason"] = "resolved"
    return int(best_session_id), details


def _coerce_int(value: Any, default: int | None = None) -> int | None:
    try:
        return int(float(str(value).replace(",", "").strip()))
    except (TypeError, ValueError):
        return default


def _candidate_gallery_image_paths(
    *,
    cross_state: dict[str, Any],
    output_dir: Path,
    gallery_id: int,
) -> list[str]:
    image_paths = cross_state.get("persistent_gallery_view_paths", {}).get(gallery_id) or []
    if image_paths:
        from . import session_archive
        for path in image_paths:
            session_archive.restore_if_archived(path)
        return sorted(str(path) for path in image_paths)
    reid_dir = output_dir.parent / "reid_views" / f"ID{gallery_id}"
    if not reid_dir.exists():
        return []
    from . import session_archive
    for receipt in reid_dir.glob("*.jpg" + session_archive.RECEIPT_SUFFIX):
        session_archive.restore_if_archived(str(receipt).removesuffix(session_archive.RECEIPT_SUFFIX))
    return sorted(str(path) for path in reid_dir.glob("*.jpg"))


def _resolve_runtime_gallery_entry(
    *,
    persistent_gallery: dict[int, dict[str, Any]],
    runtime_person_id: int,
) -> dict[str, Any]:
    gallery_entry = persistent_gallery.get(runtime_person_id) or {}
    if gallery_entry:
        return gallery_entry
    return {}


TERMINAL_SESSION_STATUSES = {"detected", "not_detected", "closed", "issue", "need_review", "whitelisted"}


def _trigger_has_required_entry_identity(trigger: Mapping[str, Any] | None) -> bool:
    if not isinstance(trigger, Mapping):
        return False
    if trigger.get("phone_entry_id") is not None:
        return True
    if trigger.get("credit_card_entry_id") is not None:
        return True
    return False


def _get_or_create_session_for_entry_trigger(
    db: Session,
    *,
    entry_trigger_id: int,
    location_id: int,
    start_time: datetime | None,
) -> tuple[dict[str, Any], bool]:
    try:
        session = repositories.get_session_by_entry_trigger_id(db, entry_trigger_id)
        return session, False
    except ValueError:
        session = repositories.create_session(
            db,
            {
                "entry_trigger_id": entry_trigger_id,
                "exit_trigger_id": None,
                "location_id": location_id,
                "start_time": start_time,
            },
        )
        return session, True


def _resolve_open_session_customer_for_gallery(
    db: Session,
    *,
    location_id: int,
    session_customer_id: int,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    try:
        session_customer = repositories.get_session_customer(db, session_customer_id)
        session = repositories.get_session(db, int(session_customer["session_id"]))
    except ValueError:
        return None

    session_status = str(session.get("status") or "").strip().lower()
    if int(session.get("location_id") or 0) != location_id:
        return None
    if session_status in TERMINAL_SESSION_STATUSES:
        return None
    if session.get("end_time") is not None:
        return None
    if session_customer.get("leave_time") is not None:
        return None
    return session, session_customer


def _resolve_session_customer_identity_from_active_gallery(
    db: Session,
    *,
    location_id: int,
    session_customer_id: int,
    fallback_session_id: int | None = None,
    fallback_person_id: int | None = None,
) -> tuple[int | None, int | None] | None:
    try:
        session_customer = repositories.get_session_customer(db, session_customer_id)
        session = repositories.get_session(db, int(session_customer["session_id"]))
    except ValueError:
        if fallback_session_id is None and fallback_person_id is None:
            return None
        return fallback_session_id, fallback_person_id

    if int(session.get("location_id") or 0) != location_id:
        return None
    if session_customer.get("merged_into_session_customer_id") is not None:
        return None
    if session_customer.get("leave_time") is not None:
        return None
    return (
        int(session["id"]),
        _coerce_int(session_customer.get("person_id")) or fallback_person_id,
    )


def _extract_identity_id_from_metadata(value: Any) -> int | None:
    if not isinstance(value, Mapping):
        return None
    return _coerce_int(value.get("identity_id"))


def _ensure_identity_for_session_customer(
    vector_db: Session,
    *,
    location_id: int,
    session_id: int | None,
    session_customer_id: int,
    person_id: int | None,
    seen_at: datetime | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    identity = vector_repositories.find_identity_by_current_session_customer(
        vector_db,
        location_id=location_id,
        current_session_customer_id=session_customer_id,
    )
    payload_metadata = dict(metadata or {})
    if identity is not None:
        merged_metadata = (
            _merge_metadata(identity.get("metadata"), payload_metadata)
            if payload_metadata
            else identity.get("metadata")
        )
        return vector_repositories.update_identity_record(
            vector_db,
            int(identity["id"]),
            status="active",
            current_session_id=session_id,
            current_session_customer_id=session_customer_id,
            person_id=person_id,
            last_seen_at=seen_at,
            metadata=merged_metadata,
        )
    return vector_repositories.create_identity(
        vector_db,
        location_id=location_id,
        status="active",
        current_session_id=session_id,
        current_session_customer_id=session_customer_id,
        person_id=person_id,
        first_seen_at=seen_at,
        last_seen_at=seen_at,
        metadata=payload_metadata or None,
    )


def _canonicalize_session_customer_for_person(
    transactional_db: Session,
    vector_db: Session,
    *,
    session_id: int,
    person_id: int,
    merge_reason: str,
) -> dict[str, Any]:
    rows = repositories.list_session_customers_by_session_person(
        transactional_db,
        session_id,
        person_id,
    )
    if not rows:
        raise ValueError(
            f"Session customer for session_id={session_id} person_id={person_id} was not found."
        )

    canonical_row = next(
        (row for row in rows if row.get("merged_into_session_customer_id") is None),
        rows[0],
    )
    alias_ids = [
        int(row["id"])
        for row in rows
        if int(row["id"]) != int(canonical_row["id"])
    ]
    if alias_ids:
        vector_repositories.reassign_session_customer_aliases(
            vector_db,
            canonical_session_customer_id=int(canonical_row["id"]),
            alias_session_customer_ids=alias_ids,
            person_id=person_id,
        )
        repositories.merge_session_customer_aliases(
            transactional_db,
            canonical_session_customer_id=int(canonical_row["id"]),
            alias_session_customer_ids=alias_ids,
            merge_reason=merge_reason,
        )
        canonical_row = repositories.get_session_customer(
            transactional_db,
            int(canonical_row["id"]),
        )
        logger.info(
            "Merged duplicate session_customer rows session_id=%s person_id=%s canonical_session_customer_id=%s alias_session_customer_ids=%s reason=%s",
            session_id,
            person_id,
            canonical_row["id"],
            alias_ids,
            merge_reason,
        )
    return canonical_row


def _build_cross_state_from_active_gallery(
    location_id: int,
    *,
    gallery_date: Any | None = None,
    period_code: str | None = None,
) -> dict[str, Any]:
    vector_db = VectorSessionLocal()
    transactional_db = TransactionalSessionLocal()
    try:
        active_session_customer_ids = {
            int(row["id"])
            for row in repositories.list_active_session_customers_for_location(
                transactional_db,
                location_id=location_id,
            )
            if row.get("id") is not None
        }
        active_rows = vector_repositories.list_active_gallery_records(
            vector_db,
            location_id=location_id,
            gallery_date=gallery_date,
            period_code=period_code,
            limit=5000,
        )
        persistent_gallery: dict[int, dict[str, Any]] = {}
        persistent_gallery_view_paths: dict[int, list[str]] = {}
        next_gid = 1
        hydrated_rows = 0
        skipped_rows = 0

        for row in active_rows:
            session_customer_id = _coerce_int(row.get("session_customer_id"))
            if session_customer_id is None:
                skipped_rows += 1
                continue
            if session_customer_id not in active_session_customer_ids:
                skipped_rows += 1
                continue
            resolved_identity = _resolve_session_customer_identity_from_active_gallery(
                transactional_db,
                location_id=location_id,
                session_customer_id=session_customer_id,
                fallback_session_id=_coerce_int(row.get("session_id")),
                fallback_person_id=_coerce_int(row.get("person_id")),
            )
            if resolved_identity is None:
                skipped_rows += 1
                continue
            resolved_session_id, resolved_person_id = resolved_identity
            metadata = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
            identity_id = _extract_identity_id_from_metadata(metadata)
            if identity_id is None:
                identity = _ensure_identity_for_session_customer(
                    vector_db,
                    location_id=location_id,
                    session_id=resolved_session_id,
                    session_customer_id=session_customer_id,
                    person_id=resolved_person_id,
                    metadata={
                        "source": "active_gallery_hydration",
                        "legacy_person_id": _coerce_int(row.get("person_id")),
                    },
                )
                identity_id = int(identity["id"])
            gallery_id = identity_id

            next_gid = max(next_gid, gallery_id + 1)

            image_paths = [str(row["image_url"])] if row.get("image_url") else []
            osnet_views = []
            osnet_tensor = _float_list_to_tensor(row.get("embedding_osnet"))
            if osnet_tensor is not None:
                osnet_views.append(osnet_tensor)

            fashion_upper, fashion_lower = _split_fashion_embedding(row.get("embedding_fashion"))

            if not osnet_views and fashion_upper is None and fashion_lower is None and not image_paths:
                continue

            gallery_entry = persistent_gallery.setdefault(
                gallery_id,
                {
                    "views": [],
                    "session_id": resolved_session_id,
                    "session_customer_id": session_customer_id,
                    "person_id": resolved_person_id,
                    "identity_id": identity_id,
                    "location_id": _coerce_int(row.get("location_id")),
                    "source": "postgresql_active_gallery",
                },
            )
            gallery_entry["views"].extend(osnet_views)
            if fashion_upper is not None:
                fashion_upper_tensor = _float_list_to_tensor(fashion_upper)
                if fashion_upper_tensor is not None and "fashion_upper_init" not in gallery_entry:
                    gallery_entry["fashion_upper_init"] = fashion_upper_tensor
            if fashion_lower is not None:
                fashion_lower_tensor = _float_list_to_tensor(fashion_lower)
                if fashion_lower_tensor is not None and "fashion_lower_init" not in gallery_entry:
                    gallery_entry["fashion_lower_init"] = fashion_lower_tensor

            if image_paths:
                existing_paths = persistent_gallery_view_paths.setdefault(gallery_id, [])
                for image_path in image_paths:
                    if image_path not in existing_paths:
                        existing_paths.append(image_path)
            hydrated_rows += 1

        logger.info(
            "Hydrated entrance persistent gallery from tds_active_gallery location_id=%s gallery_date=%s period_code=%s active_rows=%s hydrated_rows=%s skipped_rows=%s persistent_ids=%s",
            location_id,
            gallery_date,
            period_code,
            len(active_rows),
            hydrated_rows,
            skipped_rows,
            sorted(int(gid) for gid in persistent_gallery.keys()),
        )

        return {
            "next_gid": next_gid,
            "persistent_gallery": persistent_gallery,
            "persistent_gallery_view_paths": persistent_gallery_view_paths,
        }
    finally:
        vector_db.close()
        transactional_db.close()


def _hydrate_gallery_state_from_active_gallery(
    location_id: int,
    gallery_state_path: Path,
    *,
    gallery_date: Any | None = None,
    period_code: str | None = None,
) -> None:
    cross_state = _build_cross_state_from_active_gallery(
        location_id,
        gallery_date=gallery_date,
        period_code=period_code,
    )
    _write_cross_state_pickle(gallery_state_path, cross_state)


def _find_open_active_session_for_location(db: Session, location_id: int) -> dict[str, Any] | None:
    vector_db = VectorSessionLocal()
    try:
        active_session_customer_ids = {
            int(row["id"])
            for row in repositories.list_active_session_customers_for_location(
                db,
                location_id=location_id,
            )
            if row.get("id") is not None
        }
        active_rows = vector_repositories.list_active_gallery_records(
            vector_db,
            location_id=location_id,
            limit=5000,
        )
    finally:
        vector_db.close()

    seen_session_ids: set[int] = set()
    for row in active_rows:
        session_customer_id = _coerce_int(row.get("session_customer_id"))
        if session_customer_id is None or session_customer_id not in active_session_customer_ids:
            continue
        active_session_id = _coerce_int(row.get("session_id"))
        if active_session_id is None or active_session_id in seen_session_ids:
            continue
        seen_session_ids.add(active_session_id)
        try:
            session = repositories.get_session(db, active_session_id)
        except ValueError:
            continue
        status = str(session.get("status") or "").strip().lower()
        if int(session.get("location_id") or 0) != location_id:
            continue
        if status in {"detected", "not_detected", "closed", "issue", "need_review", "whitelisted"}:
            continue
        return session
    try:
        return repositories.get_latest_open_session_by_location(db, location_id)
    except ValueError:
        return None


def _build_cross_state_from_session_customer_gallery(
    *,
    session_id: int,
    location_id: int,
) -> dict[str, Any]:
    vector_db = VectorSessionLocal()
    try:
        rows = vector_repositories.list_customer_gallery_records(
            vector_db,
            session_id=session_id,
        )
        persistent_gallery: dict[int, dict[str, Any]] = {}
        persistent_gallery_view_paths: dict[int, list[str]] = {}
        next_gid = 1

        for row in rows:
            gallery_id = _coerce_int(row.get("person_id"))
            if gallery_id is None:
                continue
            next_gid = max(next_gid, gallery_id + 1)

            image_paths = [str(row["image_url"])] if row.get("image_url") else []
            osnet_views = []
            osnet_tensor = _float_list_to_tensor(row.get("embedding_osnet"))
            if osnet_tensor is not None:
                osnet_views.append(osnet_tensor)

            fashion_upper, fashion_lower = _split_fashion_embedding(row.get("embedding_fashion"))
            if not osnet_views and fashion_upper is None and fashion_lower is None and not image_paths:
                continue

            gallery_entry = persistent_gallery.setdefault(
                gallery_id,
                {
                    "views": [],
                    "session_id": session_id,
                    "session_customer_id": _coerce_int(row.get("session_customer_id")),
                    "person_id": gallery_id,
                    "location_id": location_id,
                    "source": "session_customer_gallery",
                },
            )
            gallery_entry["views"].extend(osnet_views)
            if fashion_upper is not None:
                fashion_upper_tensor = _float_list_to_tensor(fashion_upper)
                if fashion_upper_tensor is not None and "fashion_upper_init" not in gallery_entry:
                    gallery_entry["fashion_upper_init"] = fashion_upper_tensor
            if fashion_lower is not None:
                fashion_lower_tensor = _float_list_to_tensor(fashion_lower)
                if fashion_lower_tensor is not None and "fashion_lower_init" not in gallery_entry:
                    gallery_entry["fashion_lower_init"] = fashion_lower_tensor

            if image_paths:
                existing_paths = persistent_gallery_view_paths.setdefault(gallery_id, [])
                for image_path in image_paths:
                    if image_path not in existing_paths:
                        existing_paths.append(image_path)

        return {
            "next_gid": next_gid,
            "persistent_gallery": persistent_gallery,
            "persistent_gallery_view_paths": persistent_gallery_view_paths,
        }
    finally:
        vector_db.close()


def _hydrate_gallery_state_from_session_customer_gallery(
    *,
    location_id: int,
    session_id: int,
    gallery_state_path: Path,
) -> None:
    cross_state = _build_cross_state_from_session_customer_gallery(
        session_id=session_id,
        location_id=location_id,
    )
    _write_cross_state_pickle(gallery_state_path, cross_state)


def _coerce_datetime_value(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if value is None:
        return None

    text_value = str(value).strip()
    if not text_value:
        return None

    normalized_value = text_value.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(normalized_value)
    except ValueError:
        pass

    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%d/%m/%Y %H:%M:%S",
        "%d-%m-%Y %H:%M:%S",
    ):
        try:
            return datetime.strptime(text_value, fmt)
        except ValueError:
            continue
    return None


def _build_transaction_window_bounds(
    *,
    initiated_at: datetime | None,
    payment_attempt_at: datetime | None,
    fallback_time: datetime,
    exit_trigger_time: datetime | None = None,
) -> tuple[datetime, datetime]:
    # Brackets the window with the two real events that actually span the
    # customer's kiosk interaction - initiatedAt (start scanning) to
    # paymentAttemptAt (payment gateway responds) - instead of guessing a
    # duration around one single anchor. fallback_time (Formatted Timestamp,
    # i.e. finished scanning/chose payment method) covers whichever end is
    # missing on a given transaction.
    start_anchor = initiated_at or fallback_time
    end_anchor = payment_attempt_at or fallback_time
    before_padding_seconds = max(0, int(settings.kiosk_transaction_extra_before_seconds))
    after_padding_seconds = max(0, int(settings.kiosk_transaction_extra_after_seconds))
    window_start = start_anchor - timedelta(seconds=before_padding_seconds)
    window_end = end_anchor + timedelta(seconds=after_padding_seconds)
    # A later exit trigger means the customer was still around after payment -
    # extend toward it, capped so a bogus/very-late exit trigger can't balloon
    # the retrieval window. An exit trigger at or before window_end is either
    # stale or simply not informative here, so it's ignored rather than
    # shrinking the window back.
    if exit_trigger_time is not None and exit_trigger_time > window_end:
        max_extended_end = window_end + timedelta(
            seconds=max(0, int(settings.kiosk_exit_trigger_extend_max_seconds))
        )
        window_end = min(exit_trigger_time, max_extended_end)
    return (window_start, window_end)


def _merge_time_windows(windows: list[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]:
    if not windows:
        return []
    sorted_windows = sorted(windows, key=lambda item: (item[0], item[1]))
    merged: list[tuple[datetime, datetime]] = []
    current_start, current_end = sorted_windows[0]
    for start, end in sorted_windows[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
            continue
        merged.append((current_start, current_end))
        current_start, current_end = start, end
    merged.append((current_start, current_end))
    return merged


def _kickoff_kiosk_pipeline_for_session(
    db: Session,
    *,
    session_id: int,
    location_id: int,
    transactions: list[Mapping[str, Any]],
    issue_transactions: list[Mapping[str, Any]] | None = None,
    exit_trigger_time: datetime | None = None,
) -> dict[str, Any]:
    """Starts (or resumes) the kiosk pipeline for a session - the single
    shared implementation for every way this can happen: the automatic
    confidence-analysis kickoff (which calls this directly with transactions
    it already gathered) and everything else that goes through
    ensure_kiosk_video_assets_for_session (the Retry button, a manual session
    end-time update, a manual customer exit, manual session creation).
    Kiosk assets can still be prepared here, but automatic analysis dispatch
    has been retired along with the kiosk analysis worker.

    Candidates (paid + pending/failed) are first grouped into transaction
    GROUPS (see _group_transactions_by_machine_and_initiated_at) - the POS
    writes a new row per payment ATTEMPT, not per customer visit, so a failed
    attempt followed by a retried pending/paid one are the same checkout, not
    two things to disambiguate between. If the whole window collapses to one
    group, it's assigned directly with no AI verification (nothing is
    genuinely ambiguous, and that verification call has a track record of
    confidently rejecting even an unambiguous correct match). With more than
    one group, _identify_kiosk_transaction_groups_for_session verifies which
    group(s) actually belong to this session's customer. If none can be
    confidently determined, the session is marked need_review with every
    candidate group recorded in result_summary, so it can be resolved via
    assign_kiosk_transactions_to_session (the dashboard's manual "tick which
    transaction is this session's" action) instead of only ever waiting on a
    fallible AI call.
    """
    from . import session_analysis
    if session_analysis.PAUSED:
        return {"status": "skipped", "reason": "session_analysis_paused", "video_asset_ids": []}
    if _is_kiosk_analysis_disabled(db):
        # Nothing is queued while disabled; re-enabling does not backfill it.
        return {"status": "skipped", "reason": "kiosk_analysis_disabled", "video_asset_ids": []}

    from . import transaction_assignment
    authoritative = transaction_assignment.for_session(db, session_id)
    if authoritative is not None:
        if not authoritative:
            repositories.delete_session_transactions(db, session_id)
            return {"status": "skipped", "reason": "no_assigned_paid_transactions", "video_asset_ids": []}
        return _finalize_kiosk_transaction_match(
            db, session_id=session_id, location_id=location_id, matched_transactions=authoritative,
            identification_summary={"status": "confirmed", "source": "confidence_transaction_assignment"},
            exit_trigger_time=exit_trigger_time)

    all_candidates: list[Mapping[str, Any]] = list(transactions or []) + list(issue_transactions or [])
    if not all_candidates:
        repositories.update_session_fields(
            db,
            session_id=session_id,
            status="need_review",
            issue_reason="No paid, pending, or failed transaction found between the entry and exit triggers.",
        )
        return {"status": "need_review", "reason": "no_transaction_candidates", "video_asset_ids": []}

    groups = _group_transactions_by_machine_and_initiated_at(all_candidates)

    if len(groups) == 1:
        # The whole window is one checkout attempt (however many payment-retry
        # rows it left behind) - nothing for verification to disambiguate.
        matched_transactions = list(groups[0][1])
        identification_summary: dict[str, Any] = {"status": "skipped", "reason": "single_transaction_group"}
    else:
        matched_transactions, identification_summary = _identify_kiosk_transaction_groups_for_session(
            db,
            session_id=session_id,
            location_id=location_id,
            groups=groups,
            exit_trigger_time=exit_trigger_time,
        )
    if not matched_transactions:
        repositories.update_session_fields(
            db,
            session_id=session_id,
            status="need_review",
            issue_reason="Could not confidently match any transaction to this session's customer.",
            result_summary={
                "kiosk_transaction_identification": identification_summary,
                "kiosk_transaction_candidate_groups": _serialize_transaction_groups(groups),
            },
        )
        return {
            "status": "need_review",
            "reason": "no_confident_transaction_match",
            "video_asset_ids": [],
            "identification": identification_summary,
        }

    return _finalize_kiosk_transaction_match(
        db,
        session_id=session_id,
        location_id=location_id,
        matched_transactions=matched_transactions,
        identification_summary=identification_summary,
        exit_trigger_time=exit_trigger_time,
    )


def _kiosk_video_window_for_group(
    *,
    group_key: tuple[Any, Any],
    rows: list[Mapping[str, Any]],
    exit_trigger_time: datetime | None,
) -> tuple[datetime, datetime] | None:
    """The kiosk video to retrieve for a matched checkout attempt should never
    depend on whether any row in it happened to be 'paid' - it's the same
    physical customer standing at the kiosk regardless of how the payment
    resolved. Window = earliest initiated_at (when they started scanning) to
    the latest payment_attempt_at among the group's rows, or this session's
    own exit trigger time when no payment ever resolved (see
    _kiosk_transaction_group_anchor_range, shared with the probe-frame
    range used for AI verification) - padded the same way a single
    transaction's window always has been.
    """
    anchor_start, anchor_end = _kiosk_transaction_group_anchor_range(
        group_key=group_key, rows=rows, exit_trigger_time=exit_trigger_time
    )
    if anchor_start is None:
        return None
    if anchor_end is None or anchor_end <= anchor_start:
        anchor_end = anchor_start
    before_padding_seconds = max(0, int(settings.kiosk_transaction_extra_before_seconds))
    after_padding_seconds = max(0, int(settings.kiosk_transaction_extra_after_seconds))
    window_start = anchor_start - timedelta(seconds=before_padding_seconds)
    window_end = anchor_end + timedelta(seconds=after_padding_seconds)
    # A later exit trigger than our own computed end means the customer was
    # still around after payment last resolved - extend toward it, capped so
    # a bogus/very-late exit trigger can't balloon the retrieval window.
    if exit_trigger_time is not None and exit_trigger_time > window_end:
        max_extended_end = window_end + timedelta(
            seconds=max(0, int(settings.kiosk_exit_trigger_extend_max_seconds))
        )
        window_end = min(exit_trigger_time, max_extended_end)
    return (window_start, window_end)


def _serialize_transaction_groups(
    groups: list[tuple[tuple[Any, Any], list[Mapping[str, Any]]]],
) -> list[dict[str, Any]]:
    """JSON-safe view of candidate transaction groups, persisted on a
    need_review session so the dashboard can list them for manual selection
    (see assign_kiosk_transactions_to_session) without re-querying the POS
    tables just to show what was already found."""
    serialized: list[dict[str, Any]] = []
    for (machine_name, initiated_at), rows in groups:
        serialized.append(
            {
                "machine_name": machine_name,
                "initiated_at": initiated_at.isoformat() if isinstance(initiated_at, datetime) else initiated_at,
                "transactions": [
                    {
                        "receipt_number": row.get("receipt_number") or row.get("transaction_id"),
                        "status": row.get("status"),
                        "transaction_time": _isoformat_or_none(row.get("transaction_time")),
                        "initiated_at": _isoformat_or_none(row.get("initiated_at")),
                        "payment_attempt_at": _isoformat_or_none(row.get("payment_attempt_at")),
                        "total_amount": row.get("total_amount"),
                        "total_items": row.get("total_items"),
                    }
                    for row in rows
                ],
            }
        )
    return serialized


def _isoformat_or_none(value: Any) -> str | None:
    coerced = _coerce_datetime_value(value)
    return coerced.isoformat() if coerced is not None else (str(value) if value is not None else None)


def _finalize_kiosk_transaction_match(
    db: Session,
    *,
    session_id: int,
    location_id: int,
    matched_transactions: list[Mapping[str, Any]],
    identification_summary: dict[str, Any],
    exit_trigger_time: datetime | None,
) -> dict[str, Any]:
    """Shared tail of the kiosk transaction-matching pipeline: persists every
    matched transaction row, builds and merges their capture windows, and
    queues kiosk video retrieval for each. Used both by the automatic path
    (_kickoff_kiosk_pipeline_for_session) and the manual one
    (assign_kiosk_transactions_to_session), so a human's selection is
    finalized in exactly the same way an AI-confirmed match would be."""
    # Keyed by receipt_number so each matched transaction's own row can carry
    # the probe frames + reasoning that confirmed it, not just the failure
    # case - the dashboard can then show "here's what the model saw and why
    # it decided this receipt belongs to this customer" per receipt, not only
    # when identification fails. A group-level candidate (see
    # _identify_kiosk_transaction_groups_for_session) carries "receipt_numbers"
    # (plural - one candidate can cover several rows) instead of a single
    # "receipt_number", so every receipt in that list is pointed at the same
    # candidate entry.
    identification_by_receipt: dict[str, Mapping[str, Any]] = {}
    for candidate in identification_summary.get("candidates") or []:
        if not isinstance(candidate, Mapping):
            continue
        if candidate.get("receipt_number") is not None:
            identification_by_receipt[str(candidate.get("receipt_number"))] = candidate
        for receipt_number in candidate.get("receipt_numbers") or []:
            if receipt_number is not None:
                identification_by_receipt[str(receipt_number)] = candidate
    reference_image_urls = identification_summary.get("reference_image_urls") or []

    # Persisted so get_transaction_total_items (used later by finalize_session_result
    # to compare against Gemini's kiosk item count) has something real to sum -
    # without this every session would read 0 items paid for and get falsely
    # marked "detected" regardless of what was actually bought.
    repositories.delete_session_transactions(db, session_id)
    for transaction in matched_transactions:
        # Use transaction_time specifically, not the generic _transaction_event_time
        # helper (which prefers created_at/createdAt) - created_at on this row is a
        # separate audit timestamp stored in UTC, while transaction_time is the
        # actual local POS event time everything else in this pipeline relies on.
        transaction_time = _coerce_datetime_value(transaction.get("transaction_time"))
        if transaction_time is None:
            continue
        total_items = _coerce_int(transaction.get("total_items"))
        raw_payload = dict(transaction)
        matched_candidate = identification_by_receipt.get(str(transaction.get("receipt_number")))
        if matched_candidate is not None:
            raw_payload["kiosk_transaction_identification"] = {
                **matched_candidate,
                "reference_image_urls": reference_image_urls,
            }
        repositories.create_transaction(
            db,
            session_id,
            {
                "receipt_number": str(transaction.get("receipt_number") or transaction.get("transaction_id") or ""),
                "transaction_time": transaction_time,
                "total_items": total_items,
                "total_amount": transaction.get("total_amount"),
                "raw_payload": raw_payload,
            },
        )

    # The video window is computed per checkout-attempt GROUP, not per
    # individual transaction row - a group's window never depends on whether
    # any of its rows happened to be 'paid' (see _kiosk_video_window_for_group).
    # Re-grouping here (rather than threading the caller's own groups through)
    # means this works identically whether matched_transactions came from the
    # automatic group-match path or a manual assign_kiosk_transactions_to_session
    # selection that only ever hands over flat rows.
    windows: list[tuple[datetime, datetime]] = []
    for group_key, rows in _group_transactions_by_machine_and_initiated_at(matched_transactions):
        window = _kiosk_video_window_for_group(group_key=group_key, rows=rows, exit_trigger_time=exit_trigger_time)
        if window is not None:
            windows.append(window)

    if not windows:
        repositories.update_session_fields(
            db,
            session_id=session_id,
            status="need_review",
            issue_reason="A transaction was matched but had no usable timestamp.",
        )
        return {"status": "need_review", "reason": "no_usable_transaction_time", "video_asset_ids": []}

    merged_windows = _merge_time_windows(windows)
    video_asset_ids: list[int] = []
    for window_start, window_end in merged_windows:
        try:
            queued = retrieve_kiosk_video_window(
                db,
                session_id=session_id,
                location_id=location_id,
                start_time=window_start,
                end_time=window_end,
            )
        except Exception:
            logger.exception(
                "Could not queue kiosk video retrieval session_id=%s window_start=%s window_end=%s",
                session_id,
                window_start,
                window_end,
            )
            continue
        video_asset_ids.append(int(queued.video_asset_id))
    return {"status": "queued", "video_windows": merged_windows, "video_asset_ids": video_asset_ids}


def _gather_kiosk_transaction_candidate_groups_for_session(
    db: Session, session_id: int
) -> tuple[dict[str, Any], int, datetime | None, list[tuple[tuple[Any, Any], list[dict[str, Any]]]]]:
    """Recomputes the same paid+pending/failed candidate pool and grouping
    _kickoff_kiosk_pipeline_for_session uses, straight from the session's own
    entry/exit trigger times - used both to list candidates for the manual
    "tick which transaction" UI and to resolve a manual selection back to its
    full transaction row(s)."""
    session = repositories.get_session(db, session_id)
    location_id = int(session["location_id"])
    entry_trigger_id = session.get("entry_trigger_id")
    exit_trigger_id = session.get("exit_trigger_id")
    entry_time = (
        _coerce_datetime_value(repositories.get_trigger(db, int(entry_trigger_id)).get("trigger_time"))
        if entry_trigger_id is not None
        else None
    )
    exit_time = (
        _coerce_datetime_value(repositories.get_trigger(db, int(exit_trigger_id)).get("trigger_time"))
        if exit_trigger_id is not None
        else None
    )
    exit_time = exit_time or _coerce_datetime_value(session.get("end_time"))
    if entry_time is None or exit_time is None:
        return session, location_id, exit_time, []
    start_time, end_time = (entry_time, exit_time) if entry_time <= exit_time else (exit_time, entry_time)
    from . import transaction_assignment
    authoritative = transaction_assignment.for_session(db, session_id)
    if authoritative is not None:
        groups = _group_transactions_by_machine_and_initiated_at(authoritative)
        return session, location_id, exit_time, groups
    transactions = repositories.list_paid_transactions_for_session_window(
        db, location_id=location_id, start_time=start_time, end_time=end_time
    )
    issue_transactions = repositories.list_non_paid_transactions_for_session_window(
        db, location_id=location_id, start_time=start_time, end_time=end_time
    )
    groups = _group_transactions_by_machine_and_initiated_at(list(transactions) + list(issue_transactions))
    return session, location_id, exit_time, groups


def list_kiosk_transaction_candidates_for_session(db: Session, session_id: int) -> dict[str, Any]:
    """Backs the dashboard's "select the related transaction" picker on a
    need_review session - the same candidate groups the automatic pipeline
    saw (or would see right now, if called before the pipeline ever ran)."""
    _session, _location_id, _exit_time, groups = _gather_kiosk_transaction_candidate_groups_for_session(
        db, session_id
    )
    return {"session_id": session_id, "groups": _serialize_transaction_groups(groups)}


def assign_kiosk_transactions_to_session(
    db: Session, *, session_id: int, receipt_numbers: list[str]
) -> dict[str, Any]:
    """Manual override for a session stuck at need_review because no
    transaction group could be confidently identified automatically - the
    dashboard lets the user tick which transaction(s) actually belong to this
    session, and this finalizes them exactly like an AI-confirmed match
    would (see _finalize_kiosk_transaction_match), skipping identification
    entirely since a human already made the call."""
    if not receipt_numbers:
        raise ValueError("At least one receipt_number must be selected.")
    _session, location_id, exit_trigger_time, groups = _gather_kiosk_transaction_candidate_groups_for_session(
        db, session_id
    )
    receipt_set = {str(value) for value in receipt_numbers}
    matched_transactions = [
        row
        for _key, rows in groups
        for row in rows
        if str(row.get("receipt_number") or row.get("transaction_id") or "") in receipt_set
    ]
    if not matched_transactions:
        raise ValueError(
            f"None of the selected receipt number(s) {sorted(receipt_set)} match a transaction in this "
            "session's entry-to-exit window."
        )
    result = _finalize_kiosk_transaction_match(
        db,
        session_id=session_id,
        location_id=location_id,
        matched_transactions=matched_transactions,
        identification_summary={"status": "manual", "reason": "user_selected", "receipt_numbers": sorted(receipt_set)},
        exit_trigger_time=exit_trigger_time,
    )
    repositories.update_session_fields(
        db,
        session_id=session_id,
        status="pending" if result.get("status") == "queued" else "need_review",
        issue_reason=None if result.get("status") == "queued" else "A transaction was matched but had no usable timestamp.",
    )
    return result


def _maybe_close_session_and_prepare_kiosk(
    db: Session,
    *,
    session_id: int,
    exit_trigger_id: int | None = None,
) -> None:
    session = repositories.get_session(db, session_id)
    session_status = str(session.get("status") or "").strip().lower()
    if session_status in {"detected", "not_detected"}:
        return
    existing_kiosk_videos = repositories.list_session_video_assets(
        db,
        session_id=session_id,
        section="kiosk",
    )
    if session.get("end_time") is not None and existing_kiosk_videos:
        return

    session_customers = repositories.list_session_customers(db, session_id)
    if not session_customers:
        return
    if any(customer.get("leave_time") is None for customer in session_customers):
        return

    leave_times = [customer.get("leave_time") for customer in session_customers if customer.get("leave_time") is not None]
    if not leave_times:
        return

    session_end_time = session.get("end_time") or max(leave_times)
    session_start_time = session.get("start_time")
    if session_start_time is None:
        repositories.update_session_fields(
            db,
            session_id=session_id,
            status="issue",
            end_time=session_end_time,
            exit_trigger_id=exit_trigger_id,
            total_customer=len(session_customers),
            issue_reason="Session start_time is missing; kiosk analysis could not be prepared.",
        )
        return

    exit_trigger_time: datetime | None = None
    if exit_trigger_id is not None:
        try:
            exit_trigger_time = _coerce_datetime_value(repositories.get_trigger(db, int(exit_trigger_id)).get("trigger_time"))
        except Exception:
            logger.exception("Could not load exit trigger time for kiosk window extension trigger_id=%s", exit_trigger_id)

    total_transaction_items, session_close_summary, selected_windows = _prepare_session_kiosk_pipeline(
        db,
        session_id=session_id,
        location_id=int(session["location_id"]),
        session_start_time=session_start_time,
        session_end_time=session_end_time,
        exit_trigger_time=exit_trigger_time,
    )
    repositories.update_session_fields(
        db,
        session_id=session_id,
        end_time=session_end_time,
        exit_trigger_id=exit_trigger_id,
        total_customer=len(session_customers),
        transaction_total_items=total_transaction_items,
        result_summary=session_close_summary,
        issue_reason=None,
    )

    if not selected_windows and session_close_summary.get("session_close_pipeline", {}).get("transaction_identification"):
        repositories.update_session_fields(
            db,
            session_id=session_id,
            status="need_review",
            end_time=session_end_time,
            exit_trigger_id=exit_trigger_id,
            total_customer=len(session_customers),
            transaction_total_items=total_transaction_items,
            result_summary=session_close_summary,
            issue_reason="Could not confidently match any transaction to this session's customer.",
        )
        return

    if not selected_windows:
        repositories.update_session_fields(
            db,
            session_id=session_id,
            status="need_review",
            end_time=session_end_time,
            exit_trigger_id=exit_trigger_id,
            total_customer=len(session_customers),
            transaction_total_items=total_transaction_items,
            result_summary=session_close_summary,
            issue_reason=NO_KIOSK_VIDEO_REASON,
        )
        return

    queued_video_asset_ids: list[int] = []
    try:
        for window_start, window_end in selected_windows:
            queued = retrieve_kiosk_video_window(
                db,
                session_id=session_id,
                location_id=int(session["location_id"]),
                start_time=window_start,
                end_time=window_end,
            )
            queued_video_asset_ids.append(int(queued.video_asset_id))
    except Exception as exc:
        session_close_summary["session_close_pipeline"]["queued_kiosk_video_asset_ids"] = queued_video_asset_ids
        repositories.update_session_fields(
            db,
            session_id=session_id,
            status="issue",
            end_time=session_end_time,
            exit_trigger_id=exit_trigger_id,
            total_customer=len(session_customers),
            transaction_total_items=total_transaction_items,
            result_summary=session_close_summary,
            issue_reason=f"Kiosk preparation failed: {exc}",
        )
        return

    session_close_summary["session_close_pipeline"]["queued_kiosk_video_asset_ids"] = queued_video_asset_ids
    repositories.update_session_fields(
        db,
        session_id=session_id,
        status="pending",
        end_time=session_end_time,
        exit_trigger_id=exit_trigger_id,
        total_customer=len(session_customers),
        transaction_total_items=total_transaction_items,
        result_summary=session_close_summary,
        issue_reason=None,
    )


def _sync_gallery_state_after_entry(
    *,
    location_id: int,
    session_id: int | None,
    video_asset_id: int,
    exit_trigger_id: int | None,
    video_path: str,
    output_dir: Path,
    gallery_state_path: Path,
    enter_time: datetime | None,
    leave_time: datetime | None,
    captured_start_time: datetime | None,
    captured_end_time: datetime | None,
) -> None:
    tracking_summary = _load_tracking_summary(video_path, output_dir)
    reid_views_summary = _load_reid_views_summary(video_path, output_dir)
    cross_state = _load_cross_state_pickle(gallery_state_path)
    persistent_gallery = cross_state.get("persistent_gallery", {})
    reid_views_by_person: dict[int, list[dict[str, Any]]] = {}
    for customer_views in reid_views_summary.get("customers", []):
        try:
            summary_person_id = int(customer_views["person_id"])
        except (KeyError, TypeError, ValueError):
            continue
        raw_views = customer_views.get("views") or []
        if isinstance(raw_views, list):
            reid_views_by_person[summary_person_id] = [
                view for view in raw_views if isinstance(view, dict)
            ]

    summary_customers = tracking_summary.get("customers", [])
    if not summary_customers and reid_views_by_person:
        summary_customers = [
            {
                "person_id": person_id,
                "entered": False,
                "exited": False,
                "group_id": None,
            }
            for person_id in sorted(reid_views_by_person)
        ]
        logger.info(
            "Tracking summary had no customers for video=%s; falling back to reid_views_summary customers=%s",
            Path(video_path).name,
            [customer["person_id"] for customer in summary_customers],
        )

    transactional_db = TransactionalSessionLocal()
    vector_db = VectorSessionLocal()
    try:
        trigger_row = repositories.get_trigger(transactional_db, int(exit_trigger_id)) if exit_trigger_id is not None else None
        can_create_entry_session = _trigger_has_required_entry_identity(trigger_row)
        allowed_video_link_section = "entry" if can_create_entry_session else "exit"
        entrance_mode = allowed_video_link_section == "entry"
        gallery_scope_time = (
            _coerce_datetime_value(trigger_row.get("trigger_time")) if trigger_row else None
        ) or captured_start_time
        gallery_date = _to_time_period_local_naive(gallery_scope_time).date() if gallery_scope_time is not None else None
        gallery_period_code = _period_code_for_datetime(transactional_db, location_id, gallery_scope_time)
        current_entry_session_id = session_id
        sessions_to_close: set[int] = set()
        linked_session_video_keys: set[tuple[int, str]] = set()
        resolved_exit_session_customer_ids: set[int] = set()
        resolved_exit_person_ids: set[int] = set()

        def ensure_entry_session(start_time: datetime | None) -> int:
            nonlocal current_entry_session_id
            if current_entry_session_id is not None:
                return int(current_entry_session_id)
            if not can_create_entry_session:
                raise ValueError(
                    "Cannot create session from entry analysis because trigger_event does not have a matched "
                    "phone_entry_id or credit_card_entry_id."
                )
            session, created = _get_or_create_session_for_entry_trigger(
                transactional_db,
                entry_trigger_id=int(exit_trigger_id),
                location_id=location_id,
                start_time=start_time,
            )
            current_entry_session_id = int(session["id"])
            if exit_trigger_id is not None:
                repositories.update_trigger_status(transactional_db, int(exit_trigger_id), "video_pending")
            if created:
                logger.info(
                    "Created session after unmatched entry was confirmed video=%s location_id=%s session_id=%s trigger_id=%s start_time=%s",
                    Path(video_path).name,
                    location_id,
                    current_entry_session_id,
                    exit_trigger_id,
                    start_time,
                )
            else:
                logger.info(
                    "Reused existing session after unmatched entry was confirmed video=%s location_id=%s session_id=%s trigger_id=%s",
                    Path(video_path).name,
                    location_id,
                    current_entry_session_id,
                    exit_trigger_id,
                )
            return current_entry_session_id

        def link_session_video_asset(event_session_id: int | None, section: str, metadata: dict[str, Any]) -> None:
            if event_session_id is None:
                return
            normalized_session_id = int(event_session_id)
            normalized_section = section.strip().lower()
            if normalized_section not in {"entry", "exit"}:
                return
            if normalized_section != allowed_video_link_section:
                logger.info(
                    "Skipping mixed video section link video=%s location_id=%s session_id=%s requested_section=%s allowed_section=%s",
                    Path(video_path).name,
                    location_id,
                    normalized_session_id,
                    normalized_section,
                    allowed_video_link_section,
                )
                return
            key = (normalized_session_id, normalized_section)
            if key in linked_session_video_keys:
                return
            repositories.create_session_video_asset_link(
                transactional_db,
                normalized_session_id,
                video_asset_id,
                {
                    "link_section": normalized_section,
                    "link_sequence_no": None,
                    "clip_start_time": captured_start_time,
                    "clip_end_time": captured_end_time,
                    "is_primary": normalized_section == "entry",
                    "metadata": {
                        "source": "entry_analysis",
                        "video": Path(video_path).name,
                        **metadata,
                    },
                },
            )
            linked_session_video_keys.add(key)

        raw_exit_customer_ids = tracking_summary.get("exit_customer") or []
        if entrance_mode and raw_exit_customer_ids:
            logger.info(
                "Ignoring exit_customer ids from entrance analysis video=%s location_id=%s exit_customer_ids=%s",
                Path(video_path).name,
                location_id,
                raw_exit_customer_ids,
            )
        if not entrance_mode and isinstance(raw_exit_customer_ids, list):
            for raw_session_customer_id in raw_exit_customer_ids:
                session_customer_id = _coerce_int(raw_session_customer_id)
                if session_customer_id is None:
                    continue
                try:
                    session_customer = repositories.get_session_customer(
                        transactional_db,
                        session_customer_id,
                    )
                except ValueError:
                    logger.warning(
                        "Tracking summary exit_customer id does not exist video=%s session_customer_id=%s",
                        Path(video_path).name,
                        session_customer_id,
                    )
                    continue
                active_owner = _resolve_open_session_customer_for_gallery(
                    transactional_db,
                    location_id=location_id,
                    session_customer_id=session_customer_id,
                )
                if active_owner is None:
                    logger.info(
                        "Ignoring stale tracking_summary exit_customer for closed/left session video=%s location_id=%s session_customer_id=%s",
                        Path(video_path).name,
                        location_id,
                        session_customer_id,
                    )
                    continue
                repositories.update_session_customer_leave_time(
                    transactional_db,
                    session_customer_id=session_customer_id,
                    leave_time=leave_time,
                    match_status="resolved",
                )
                exit_person_id = _coerce_int(session_customer.get("person_id"))
                sessions_to_close.add(int(session_customer["session_id"]))
                link_session_video_asset(
                    int(session_customer["session_id"]),
                    "exit",
                    {
                        "session_customer_id": session_customer_id,
                        "person_id": session_customer.get("person_id"),
                        "source_event": "tracking_summary.exit_customer",
                    },
                )
                logger.info(
                    "Updated session customer from tracking_summary exit_customer video=%s session_id=%s session_customer_id=%s leave_time=%s",
                    Path(video_path).name,
                    session_customer.get("session_id"),
                    session_customer_id,
                    leave_time,
                )
                resolved_exit_session_customer_ids.add(int(session_customer_id))
                if exit_person_id is not None:
                    resolved_exit_person_ids.add(exit_person_id)
                archived_count = vector_repositories.archive_active_gallery_by_aliases(
                    vector_db,
                    location_id=location_id,
                    session_customer_ids=[int(session_customer_id)],
                    archived_reason="customer_exited",
                    metadata_extra={
                        "source": "entry_analysis",
                        "video": Path(video_path).name,
                        "session_id": session_customer.get("session_id"),
                        "session_customer_id": session_customer_id,
                        "person_id": exit_person_id,
                        "source_event": "tracking_summary.exit_customer",
                    },
                )
                logger.info(
                    "Archived active gallery rows from tracking_summary exit_customer video=%s location_id=%s session_id=%s session_customer_id=%s person_id=%s archived_count=%s",
                    Path(video_path).name,
                    location_id,
                    session_customer.get("session_id"),
                    session_customer_id,
                    exit_person_id,
                    archived_count,
                )

        for customer in summary_customers:
            person_id = int(customer["person_id"])
            entered = bool(customer.get("entered"))
            exited = bool(customer.get("exited"))
            if entrance_mode and exited:
                logger.info(
                    "Ignoring exited flag from entrance analysis video=%s location_id=%s runtime_person_id=%s group_id=%s",
                    Path(video_path).name,
                    location_id,
                    person_id,
                    customer.get("group_id"),
                )
                exited = False
            view_rows = reid_views_by_person.get(person_id) or []
            if not entered and not exited and not view_rows:
                continue
            if not entered and not exited:
                logger.info(
                    "Skipping gallery-only customer without entry/exit event video=%s location_id=%s runtime_person_id=%s view_count=%s",
                    Path(video_path).name,
                    location_id,
                    person_id,
                    len(view_rows),
                )
                continue

            customer_enter_time = (
                _customer_event_time(
                    customer=customer,
                    tracking_summary=tracking_summary,
                    captured_start_time=captured_start_time,
                    fallback_time=enter_time,
                    event_key="entry",
                )
                if entered
                else enter_time
            )
            customer_leave_time = (
                _customer_event_time(
                    customer=customer,
                    tracking_summary=tracking_summary,
                    captured_start_time=captured_start_time,
                    fallback_time=leave_time,
                    event_key="exit",
                )
                if exited
                else None
            )

            gallery_entry = _resolve_runtime_gallery_entry(
                persistent_gallery=persistent_gallery,
                runtime_person_id=person_id,
            )
            source_session_id = _coerce_int(customer.get("session_id")) or _coerce_int(gallery_entry.get("session_id"))
            source_session_customer_id = _coerce_int(customer.get("session_customer_id")) or _coerce_int(gallery_entry.get("session_customer_id"))
            source_person_id = (
                _coerce_int(customer.get("matched_person_id"))
                or _coerce_int(gallery_entry.get("person_id"))
                or person_id
            )
            if source_session_customer_id is not None:
                resolved_identity = _resolve_session_customer_identity_from_active_gallery(
                    transactional_db,
                    location_id=location_id,
                    session_customer_id=source_session_customer_id,
                    fallback_session_id=source_session_id,
                    fallback_person_id=source_person_id,
                )
                if resolved_identity is None:
                    logger.info(
                        "Ignoring active-gallery match because session identity could not be resolved video=%s location_id=%s runtime_person_id=%s session_customer_id=%s",
                        Path(video_path).name,
                        location_id,
                        person_id,
                        source_session_customer_id,
                    )
                    source_session_customer_id = None
                    source_session_id = None
                    source_person_id = person_id
                else:
                    source_session_id, resolved_person_id = resolved_identity
                    source_person_id = resolved_person_id or source_person_id
            if exited and source_session_customer_id is None:
                fallback_person_ids = [
                    value
                    for value in (source_person_id, person_id)
                    if value is not None
                ]
                for fallback_person_id in dict.fromkeys(fallback_person_ids):
                    try:
                        fallback_session_customer = repositories.get_latest_open_session_customer_by_location_person(
                            transactional_db,
                            location_id=location_id,
                            person_id=int(fallback_person_id),
                        )
                    except ValueError:
                        continue
                    source_session_customer_id = int(fallback_session_customer["id"])
                    source_session_id = int(fallback_session_customer["session_id"])
                    source_person_id = int(fallback_session_customer["person_id"])
                    logger.info(
                        "Resolved exit customer from MySQL open session fallback video=%s location_id=%s runtime_person_id=%s session_id=%s session_customer_id=%s person_id=%s",
                        Path(video_path).name,
                        location_id,
                        person_id,
                        source_session_id,
                        source_session_customer_id,
                        source_person_id,
                    )
                    break

            if (
                not exited
                and (
                    (source_session_customer_id is not None and source_session_customer_id in resolved_exit_session_customer_ids)
                    or (source_person_id is not None and source_person_id in resolved_exit_person_ids)
                    or person_id in resolved_exit_person_ids
                )
            ):
                logger.info(
                    "Skipping customer that was already marked exited in this video to avoid recreating active gallery "
                    "video=%s location_id=%s runtime_person_id=%s source_session_customer_id=%s source_person_id=%s",
                    Path(video_path).name,
                    location_id,
                    person_id,
                    source_session_customer_id,
                    source_person_id,
                )
                continue

            if exited and source_session_customer_id is not None:
                repositories.update_session_customer_leave_time(
                    transactional_db,
                    session_customer_id=source_session_customer_id,
                    leave_time=customer_leave_time,
                    match_status="resolved",
                )
                customer_session_id = source_session_id or session_id
                session_customer = _canonicalize_session_customer_for_person(
                    transactional_db,
                    vector_db,
                    session_id=int(customer_session_id),
                    person_id=int(source_person_id or person_id),
                    merge_reason="duplicate_person_same_session",
                )
                session_customer_id = int(session_customer["id"])
                resolved_exit_session_customer_ids.add(int(session_customer_id))
                if source_person_id is not None:
                    resolved_exit_person_ids.add(int(source_person_id))
                sessions_to_close.add(customer_session_id)
                link_session_video_asset(
                    customer_session_id,
                    "exit",
                    {
                        "session_customer_id": session_customer_id,
                        "person_id": source_person_id,
                        "runtime_person_id": person_id,
                        "source_event": "tracking_summary.customers.exited",
                    },
                )
            elif exited and not entered:
                logger.warning(
                    "Exit-only customer had no matching active session; skipping new session_customer creation video=%s location_id=%s runtime_person_id=%s",
                    Path(video_path).name,
                    location_id,
                    person_id,
                )
                continue
            elif entered and source_session_customer_id is not None:
                customer_session_id = source_session_id or session_id
                session_customer = _canonicalize_session_customer_for_person(
                    transactional_db,
                    vector_db,
                    session_id=int(customer_session_id),
                    person_id=int(source_person_id or person_id),
                    merge_reason="duplicate_person_same_session",
                )
                session_customer_id = int(session_customer["id"])
                logger.info(
                    "Entered customer matched active gallery; not creating a new session customer video=%s location_id=%s runtime_person_id=%s active_session_id=%s active_session_customer_id=%s active_person_id=%s",
                    Path(video_path).name,
                    location_id,
                    person_id,
                    customer_session_id,
                    session_customer_id,
                    source_person_id,
                )
            else:
                if not can_create_entry_session:
                    logger.info(
                        "Skipping unmatched entry customer because trigger_event lacks matched phone/card identity "
                        "video=%s location_id=%s runtime_person_id=%s trigger_id=%s",
                        Path(video_path).name,
                        location_id,
                        person_id,
                        exit_trigger_id,
                    )
                    continue
                entry_session_id = ensure_entry_session(customer_enter_time)
                repositories.create_session_customer(
                    transactional_db,
                    entry_session_id,
                    {
                        "person_id": person_id,
                        "enter_time": customer_enter_time,
                        "kiosk_start_time": None,
                        "leave_time": customer_leave_time,
                        "match_status": "resolved" if exited else "tracked",
                    },
                )
                session_customer = _canonicalize_session_customer_for_person(
                    transactional_db,
                    vector_db,
                    session_id=int(entry_session_id),
                    person_id=person_id,
                    merge_reason="duplicate_person_same_session",
                )
                session_customer_id = int(session_customer["id"])
                customer_session_id = entry_session_id
                if exited:
                    sessions_to_close.add(entry_session_id)
                if entered:
                    link_session_video_asset(
                        customer_session_id,
                        "entry",
                        {
                            "session_customer_id": session_customer_id,
                            "person_id": person_id,
                            "runtime_person_id": person_id,
                            "source_event": "tracking_summary.customers.entered",
                        },
                    )
                if exited:
                    link_session_video_asset(
                        customer_session_id,
                        "exit",
                        {
                            "session_customer_id": session_customer_id,
                            "person_id": person_id,
                            "runtime_person_id": person_id,
                            "source_event": "tracking_summary.customers.exited",
                        },
                    )

            if entered and source_session_customer_id is not None:
                active_session_id = customer_session_id
                active_session_customer_id = session_customer_id
                active_person_id = source_person_id or person_id
            elif entered:
                active_session_id = customer_session_id
                active_session_customer_id = session_customer_id
                active_person_id = person_id
            else:
                active_session_id = source_session_id or customer_session_id
                active_session_customer_id = source_session_customer_id or session_customer_id
                active_person_id = source_person_id or person_id
            delete_session_customer_ids = [active_session_customer_id, session_customer_id]
            identity_seen_at = customer_leave_time if exited else customer_enter_time
            identity_row = _ensure_identity_for_session_customer(
                vector_db,
                location_id=location_id,
                session_id=active_session_id,
                session_customer_id=int(active_session_customer_id),
                person_id=active_person_id,
                seen_at=identity_seen_at,
                metadata={
                    "source": "entry_analysis",
                    "runtime_person_id": person_id,
                    "group_id": customer.get("group_id"),
                },
            )
            identity_id = int(identity_row["id"])

            vector_repositories.delete_customer_gallery_records_for_session_customer(
                vector_db,
                session_customer_id=session_customer_id,
            )

            osnet_views = gallery_entry.get("views") or []
            fashion_embedding = _combine_fashion_embedding(
                gallery_entry.get("fashion_upper_init"),
                gallery_entry.get("fashion_lower_init"),
            )
            image_paths = _candidate_gallery_image_paths(
                cross_state=cross_state,
                output_dir=output_dir,
                gallery_id=person_id,
            )
            canonical_view = view_rows[0] if view_rows else None
            canonical_image_url = (
                canonical_view.get("image_url")
                if canonical_view and canonical_view.get("image_url")
                else (image_paths[0] if image_paths else None)
            )
            canonical_image_public_url = (
                canonical_view.get("image_public_url")
                if canonical_view and canonical_view.get("image_public_url")
                else None
            )
            if not canonical_image_public_url and canonical_view and canonical_view.get("image_object_key"):
                canonical_image_public_url = _spaces_download_url_for_object_key(str(canonical_view["image_object_key"]))
            canonical_osnet = (
                canonical_view.get("embedding_osnet")
                if canonical_view
                else (_tensor_like_to_float_list(osnet_views[0]) if osnet_views else None)
            )
            canonical_fashion = (
                canonical_view.get("embedding_fashion")
                if canonical_view
                else fashion_embedding
            )
            if not canonical_image_public_url:
                canonical_image_public_url = _upload_customer_gallery_image_to_spaces(
                    canonical_image_url,
                    location_id=location_id,
                    session_id=customer_session_id,
                    session_customer_id=session_customer_id,
                    person_id=active_person_id,
                    output_dir=output_dir,
                )
            if (
                canonical_osnet is not None
                or canonical_fashion is not None
                or canonical_image_url is not None
            ):
                vector_repositories.create_customer_gallery_record(
                    vector_db,
                    location_id=location_id,
                    session_id=customer_session_id,
                    session_customer_id=session_customer_id,
                    person_id=active_person_id,
                    image_url=canonical_image_url,
                    image_public_url=canonical_image_public_url,
                    image_kind="reid_view" if canonical_osnet is not None else "fashion_view",
                    embedding_osnet=canonical_osnet,
                    embedding_fashion=canonical_fashion,
                    metadata={
                        "source": "entry_analysis",
                        "identity_id": identity_id,
                        "exited": bool(customer.get("exited")),
                        "group_id": customer.get("group_id"),
                        "active_view_count": len(view_rows) if view_rows else len(osnet_views),
                        "active_image_count": len(view_rows) if view_rows else len(image_paths),
                    },
                )
            if exited:
                vector_repositories.update_identity_record(
                    vector_db,
                    identity_id,
                    status="exited",
                    current_session_id=active_session_id,
                    current_session_customer_id=active_session_customer_id,
                    person_id=active_person_id,
                    last_seen_at=customer_leave_time,
                    exited_at=customer_leave_time,
                    metadata={
                        "source": "entry_analysis_exit",
                        "runtime_person_id": person_id,
                        "group_id": customer.get("group_id"),
                    },
                )
                archived_count = vector_repositories.archive_active_gallery_by_aliases(
                    vector_db,
                    location_id=location_id,
                    session_customer_ids=delete_session_customer_ids,
                    archived_reason="customer_exited",
                    metadata_extra={
                        "source": "entry_analysis",
                        "identity_id": identity_id,
                        "video": Path(video_path).name,
                        "session_id": active_session_id,
                        "session_customer_id": active_session_customer_id,
                        "person_id": active_person_id,
                    },
                )
                logger.info(
                    "Archived active gallery rows for exited customer video=%s location_id=%s session_id=%s session_customer_id=%s person_id=%s archived_count=%s",
                    Path(video_path).name,
                    location_id,
                    active_session_id,
                    active_session_customer_id,
                    active_person_id,
                    archived_count,
                )
                continue

            if view_rows or osnet_views or fashion_embedding is not None or image_paths:
                vector_repositories.delete_active_gallery_by_aliases(
                    vector_db,
                    location_id=location_id,
                    session_customer_ids=delete_session_customer_ids,
                )
                active_metadata = {
                    "source": "entry_analysis",
                    "identity_id": identity_id,
                    "group_id": customer.get("group_id"),
                    "entered": bool(customer.get("entered")),
                    "exited": False,
                    "gallery_date": gallery_date.isoformat() if gallery_date is not None else None,
                    "period_code": gallery_period_code,
                }
                if view_rows:
                    for index, view_row in enumerate(view_rows):
                        vector_repositories.create_active_gallery_record(
                            vector_db,
                            location_id=location_id,
                            session_id=active_session_id,
                            session_customer_id=active_session_customer_id,
                            person_id=active_person_id,
                            image_url=view_row.get("image_url"),
                            image_kind=str(view_row.get("image_kind") or "reid_view"),
                            gallery_date=gallery_date,
                            period_code=gallery_period_code,
                            embedding_osnet=view_row.get("embedding_osnet"),
                            embedding_fashion=view_row.get("embedding_fashion"),
                            metadata={**active_metadata, "view_index": index},
                        )
                    logger.info(
                        "Inserted active gallery rows from reid_views video=%s location_id=%s session_id=%s session_customer_id=%s person_id=%s row_count=%s entered=%s exited=%s",
                        Path(video_path).name,
                        location_id,
                        active_session_id,
                        active_session_customer_id,
                        active_person_id,
                        len(view_rows),
                        entered,
                        exited,
                    )
                elif osnet_views:
                    for index, osnet_view in enumerate(osnet_views):
                        image_url = image_paths[index] if index < len(image_paths) else (image_paths[0] if image_paths else None)
                        vector_repositories.create_active_gallery_record(
                            vector_db,
                            location_id=location_id,
                            session_id=active_session_id,
                            session_customer_id=active_session_customer_id,
                            person_id=active_person_id,
                            image_url=image_url,
                            image_kind="reid_view",
                            gallery_date=gallery_date,
                            period_code=gallery_period_code,
                            embedding_osnet=_tensor_like_to_float_list(osnet_view),
                            embedding_fashion=fashion_embedding,
                            metadata={**active_metadata, "view_index": index},
                        )
                    logger.info(
                        "Inserted active gallery rows from runtime gallery video=%s location_id=%s session_id=%s session_customer_id=%s person_id=%s row_count=%s entered=%s exited=%s",
                        Path(video_path).name,
                        location_id,
                        active_session_id,
                        active_session_customer_id,
                        active_person_id,
                        len(osnet_views),
                        entered,
                        exited,
                    )
                elif fashion_embedding is not None or canonical_image_url is not None:
                    vector_repositories.create_active_gallery_record(
                        vector_db,
                        location_id=location_id,
                        session_id=active_session_id,
                        session_customer_id=active_session_customer_id,
                        person_id=active_person_id,
                        image_url=canonical_image_url,
                        image_kind="fashion_view",
                        gallery_date=gallery_date,
                        period_code=gallery_period_code,
                        embedding_osnet=None,
                        embedding_fashion=fashion_embedding,
                        metadata=active_metadata,
                    )
                    logger.info(
                        "Inserted active gallery fallback row video=%s location_id=%s session_id=%s session_customer_id=%s person_id=%s entered=%s exited=%s",
                        Path(video_path).name,
                        location_id,
                        active_session_id,
                        active_session_customer_id,
                        active_person_id,
                        entered,
                        exited,
                    )
            else:
                logger.info(
                    "Preserving active gallery because there is no exit event and no fresh embeddings to refresh "
                    "video=%s location_id=%s session_id=%s session_customer_id=%s person_id=%s entered=%s exited=%s",
                    Path(video_path).name,
                    location_id,
                    active_session_id,
                    active_session_customer_id,
                    active_person_id,
                    entered,
                    exited,
                )

        for close_session_id in sorted(sessions_to_close):
            _maybe_close_session_and_prepare_kiosk(
                transactional_db,
                session_id=close_session_id,
                exit_trigger_id=exit_trigger_id,
            )
    finally:
        vector_db.close()
        transactional_db.close()


def _lookup_video_asset_by_file_path(db: Session, video_path: str) -> dict[str, Any] | None:
    try:
        return repositories.get_video_asset_by_file_path(db, video_path)
    except ValueError:
        return None


def _upload_processed_video_for_asset(
    db: Session,
    *,
    video_asset_row: dict[str, Any],
    location_id: int,
    session_id: int | None,
    trigger_id: int | None,
    processed_video_path: Path,
    source_video_path: str,
    output_dir: Path,
    script_name: str,
    model_name: str | None,
) -> None:
    target = _build_processed_video_upload_target(
        video_asset_row=video_asset_row,
        location_id=location_id,
        session_id=session_id,
        trigger_id=trigger_id,
        script_name=script_name,
        processed_video_path=processed_video_path,
        source_video_path=source_video_path,
    )
    upload_result = upload_private_file(
        processed_video_path,
        target["object_key"],
        content_type=guess_media_type(str(processed_video_path)),
    )
    _apply_processed_video_upload_result(
        db,
        video_asset_row=video_asset_row,
        object_key=upload_result["object_key"],
        video_url=str(upload_result.get("public_url") or target["video_url"]),
    )
    _remove_uploaded_temp_video(processed_video_path)


def _record_followup_failure(
    db: Session,
    *,
    script_run_id: int,
    session_id: int | None,
    trigger_id: int | None,
    script_name: str,
    model_name: str | None,
    stdout: str,
    stderr: str,
) -> None:
    repositories.revise_script_run(
        db,
        script_run_id,
        status="failed",
        stdout_log=stdout,
        stderr_log=stderr,
    )


def create_trigger_and_session(
    db: Session,
    *,
    location_id: int,
    aqara_event_id: str | None,
    trigger_time: datetime,
    raw_payload: dict | None,
    whitelist_hit: bool,
    create_session: bool = True,
    trigger_source: str = "aqara",
) -> dict:
    trigger = repositories.create_trigger(
        db,
        {
            "location_id": location_id,
            "aqara_event_id": aqara_event_id,
            "trigger_source": trigger_source,
            "trigger_time": trigger_time,
            "raw_payload": raw_payload,
        },
    )
    if whitelist_hit:
        repositories.update_trigger_status(db, trigger["id"], "whitelisted")
        trigger = repositories.get_trigger(db, trigger["id"])
        return {"trigger": trigger, "session": None, "message": "Whitelist hit. Downstream LLM flow can be skipped."}

    if not _trigger_has_required_entry_identity(trigger):
        repositories.update_trigger_status(db, trigger["id"], "pending")
        trigger = repositories.get_trigger(db, trigger["id"])
        return {
            "trigger": trigger,
            "session": None,
            "message": "Trigger created. Session creation blocked until trigger_event has matched phone_entry_id or credit_card_entry_id.",
        }

    if not create_session:
        repositories.update_trigger_status(db, trigger["id"], "pending")
        trigger = repositories.get_trigger(db, trigger["id"])
        return {"trigger": trigger, "session": None, "message": "Trigger created. Session creation deferred."}

    session, created = _get_or_create_session_for_entry_trigger(
        db,
        entry_trigger_id=int(trigger["id"]),
        location_id=location_id,
        start_time=trigger_time - timedelta(seconds=int(settings.entrance_trigger_extra_before_seconds)),
    )
    repositories.update_trigger_status(db, trigger["id"], "video_pending")
    trigger = repositories.get_trigger(db, trigger["id"])
    return {
        "trigger": trigger,
        "session": session,
        "message": "Trigger and session created." if created else "Trigger updated and existing session reused.",
    }


def _format_dahua_playback_time(value: datetime) -> str:
    return value.strftime("%Y_%m_%d_%H_%M_%S")


def _build_dahua_rtsp_playback_url(
    *,
    host: str,
    username: str,
    password: str,
    rtsp_port: int,
    channel: str,
    start_time: datetime,
    end_time: datetime,
) -> str:
    if not host or not username or not password:
        raise ValueError("Dahua RTSP settings are incomplete. Set location Dahua host, username, and password.")

    encoded_username = quote(username, safe="")
    encoded_password = quote(password, safe="")
    start = _format_dahua_playback_time(start_time)
    end = _format_dahua_playback_time(end_time)
    return (
        f"rtsp://{encoded_username}:{encoded_password}@{host}:{rtsp_port}"
        f"/cam/playback?channel={channel}&subtype={settings.dahua_playback_subtype}"
        f"&starttime={start}&endtime={end}"
    )


def _query_dahua_nvr_current_time(*, host: str, username: str, password: str) -> datetime | None:
    # Dahua's CGI API (same host/credentials as RTSP) reports the NVR's own
    # clock - comparing this to our server's clock is how delayed_seconds
    # gets recalibrated, since it's meant to compensate for the NVR's clock
    # actually being ahead of or behind real time, not just a one-time guess.
    url = f"http://{host}/cgi-bin/global.cgi?action=getCurrentTime"
    password_manager = HTTPPasswordMgrWithDefaultRealm()
    password_manager.add_password(None, url, username, password)
    opener = build_opener(HTTPDigestAuthHandler(password_manager))
    try:
        with opener.open(url, timeout=10) as response:
            body = response.read().decode("utf-8", errors="ignore").strip()
    except (HTTPError, URLError, OSError) as exc:
        logger.warning("Could not query Dahua NVR current time host=%s error=%s", host, exc)
        return None
    match = re.search(r"result=(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", body)
    if not match:
        logger.warning("Unexpected Dahua getCurrentTime response host=%s body=%s", host, body[:200])
        return None
    try:
        return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        logger.warning("Could not parse Dahua getCurrentTime response host=%s body=%s", host, body[:200])
        return None


def _current_delayed_seconds(db: Session, *, location_id: int, section: str, cctv: Mapping[str, Any]) -> int:
    # Recalibrates tds_cctv.delayed_seconds against the NVR's own clock at
    # most once per calendar day (per location+section camera) instead of on
    # every single retrieval - delayed_updated_at tracks when this last ran.
    stored_delayed_seconds = int(cctv.get("delayed_seconds") or 0)
    delayed_updated_at = _coerce_datetime_value(cctv.get("delayed_updated_at"))
    today = _time_period_now().date()
    if delayed_updated_at is not None and delayed_updated_at.date() == today:
        return stored_delayed_seconds

    try:
        location = repositories.get_location_endpoint(db, location_id)
    except Exception:
        logger.exception("Could not load location endpoint for delayed_seconds recalibration location_id=%s", location_id)
        return stored_delayed_seconds
    host = str(location.get("dahua_host") or "").strip()
    username = str(location.get("dahua_username") or "").strip()
    password_encrypted = str(location.get("dahua_password_encrypted") or "").strip()
    if not host or not username or not password_encrypted:
        return stored_delayed_seconds

    our_time = _time_period_now()
    nvr_time = _query_dahua_nvr_current_time(host=host, username=username, password=decrypt_secret(password_encrypted))
    if nvr_time is None:
        # Couldn't reach the NVR - leave delayed_updated_at untouched so this
        # is retried on the next retrieval instead of being treated as
        # "checked today" when it actually failed.
        return stored_delayed_seconds

    measured_delayed_seconds = int(round((our_time - nvr_time).total_seconds()))
    try:
        repositories.update_cctv_delayed_seconds(
            db,
            cctv_id=int(cctv["id"]),
            delayed_seconds=measured_delayed_seconds,
            delayed_updated_at=our_time,
        )
    except Exception:
        logger.exception("Could not persist recalibrated delayed_seconds cctv_id=%s", cctv.get("id"))
        return stored_delayed_seconds
    logger.info(
        "Recalibrated delayed_seconds location_id=%s section=%s old=%s new=%s nvr_time=%s our_time=%s",
        location_id,
        section,
        stored_delayed_seconds,
        measured_delayed_seconds,
        nvr_time.isoformat(),
        our_time.isoformat(),
    )
    return measured_delayed_seconds


def _build_retrieval_command(rtsp_url: str, output_path: Path) -> list[str]:
    codec = settings.dahua_output_video_codec.strip()
    threads = str(max(1, int(settings.dahua_ffmpeg_threads)))
    scale = _coerce_number(settings.dahua_output_scale, 1.0)
    if codec == "copy":
        # Stream copy remuxes without re-encoding, so it can't be resized this way.
        return [
            settings.ffmpeg_bin,
            "-y",
            "-rtsp_transport",
            "tcp",
            "-i",
            rtsp_url,
            "-c",
            "copy",
            str(output_path),
        ]

    scale_args = (
        ["-vf", f"scale=trunc(iw*{scale}/2)*2:trunc(ih*{scale}/2)*2"] if 0 < scale < 1 else []
    )
    return [
        settings.ffmpeg_bin,
        "-y",
        "-rtsp_transport",
        "tcp",
        "-threads",
        threads,
        "-i",
        rtsp_url,
        "-c:v",
        codec,
        "-threads",
        threads,
        *scale_args,
        "-preset",
        settings.dahua_output_preset,
        "-crf",
        str(settings.dahua_output_crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output_path),
    ]


def _prepare_video_retrieval(
    db: Session,
    *,
    section: str,
    location_id: int,
    session_id: int | None,
    trigger_id: int | None,
    alert_id: int | None,
    start_time: datetime,
    end_time: datetime,
) -> VideoRetrievalQueued:
    existing_asset = None
    if section == "kiosk":
        existing_asset = repositories.find_video_asset_by_window(
            db,
            section=section,
            location_id=location_id,
            start_time=start_time,
            end_time=end_time,
        )
    if existing_asset is not None:
        existing_video_asset_id = int(existing_asset["id"])
        access_url = str(existing_asset.get("video_url") or f"/api/v1/videos/assets/{existing_video_asset_id}/content")
        output_path = _resolve_local_video_retrieval_output_path(
            video_asset_row=existing_asset,
            location_id=location_id,
            session_id=session_id,
            trigger_id=trigger_id,
            alert_id=alert_id,
        )
        if session_id is not None:
            repositories.create_session_video_asset_link(
                db,
                session_id,
                existing_video_asset_id,
                {
                    "section": section,
                    "sequence_no": None,
                    "clip_start_time": start_time,
                    "clip_end_time": end_time,
                    "is_primary": False,
                    "metadata": {
                        "retrieval_source": "shared_existing_video_asset",
                        "reused_video_asset_id": existing_video_asset_id,
                    },
                },
            )
        cctv = repositories.get_cctv_by_location_section(db, location_id=location_id, section=section)
        location = repositories.get_location_endpoint(db, location_id)
        delayed_seconds = _current_delayed_seconds(db, location_id=location_id, section=section, cctv=cctv)
        adjusted_start_time = start_time - timedelta(seconds=delayed_seconds)
        adjusted_end_time = end_time - timedelta(seconds=delayed_seconds)
        rtsp_url = _build_dahua_rtsp_playback_url(
            host=str(location.get("dahua_host") or "").strip(),
            username=str(location.get("dahua_username") or "").strip(),
            password=decrypt_secret(str(location.get("dahua_password_encrypted") or "").strip()),
            rtsp_port=int(location.get("rtsp_port") or settings.dahua_rtsp_port),
            channel=str(cctv.get("recorder_channel") or "").strip(),
            start_time=adjusted_start_time,
            end_time=adjusted_end_time,
        )
        return VideoRetrievalQueued(
            video_asset_id=existing_video_asset_id,
            session_id=session_id,
            trigger_id=trigger_id,
            location_id=location_id,
            section=section,
            requested_start_time=start_time,
            requested_end_time=end_time,
            delayed_seconds=delayed_seconds,
            adjusted_start_time=adjusted_start_time,
            adjusted_end_time=adjusted_end_time,
            output_path=output_path,
            rtsp_url=rtsp_url,
            dahua_host=str(location.get("dahua_host") or "").strip(),
            dahua_username=str(location.get("dahua_username") or "").strip(),
            rtsp_port=int(location.get("rtsp_port") or settings.dahua_rtsp_port),
            status=str(existing_asset.get("status") or "not_retrieved"),
            video_url=access_url,
        )

    cctv = repositories.get_cctv_by_location_section(db, location_id=location_id, section=section)
    location = repositories.get_location_endpoint(db, location_id)
    channel = str(cctv.get("recorder_channel") or "").strip()
    if not channel:
        raise ValueError(f"{section.capitalize()} CCTV record does not have a recorder_channel.")
    dahua_host = str(location.get("dahua_host") or "").strip()
    dahua_username = str(location.get("dahua_username") or "").strip()
    dahua_password_encrypted = str(location.get("dahua_password_encrypted") or "").strip()
    if not dahua_host or not dahua_username or not dahua_password_encrypted:
        raise ValueError(f"Location {location_id} does not have complete Dahua host credentials configured.")
    dahua_password = decrypt_secret(dahua_password_encrypted)
    rtsp_port = int(location.get("rtsp_port") or settings.dahua_rtsp_port)
    delayed_seconds = _current_delayed_seconds(db, location_id=location_id, section=section, cctv=cctv)
    adjusted_start_time = start_time - timedelta(seconds=delayed_seconds)
    adjusted_end_time = end_time - timedelta(seconds=delayed_seconds)

    rtsp_url = _build_dahua_rtsp_playback_url(
        host=dahua_host,
        username=dahua_username,
        password=dahua_password,
        rtsp_port=rtsp_port,
        channel=channel,
        start_time=adjusted_start_time,
        end_time=adjusted_end_time,
    )
    filename = f"{section}_playback_{_format_dahua_playback_time(start_time)}_{_format_dahua_playback_time(end_time)}.mp4"
    if session_id is not None:
        output_path = session_tmp_video_path(location_id, session_id, section, filename)
    elif trigger_id is not None:
        output_path = trigger_tmp_video_path(location_id, trigger_id, section, filename)
    elif alert_id is not None:
        output_path = alert_tmp_video_path(location_id, alert_id, section, filename)
    else:
        raise ValueError("Either session_id, trigger_id, or alert_id is required for video retrieval.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    retention_until = end_time + timedelta(days=3)
    video_asset_id = repositories.create_video_asset(
        db,
        {
            "trigger_id": trigger_id,
            "section": section,
            "sequence_no": None,
            "video_url": "",
            "file_path": str(output_path),
            "captured_start_time": start_time,
            "captured_end_time": end_time,
            "retrieved_at": None,
            "analyzed_at": None,
            "retention_until": retention_until,
            "status": "not_retrieved",
            "metadata": {
                "location_id": location_id,
                "alert_id": alert_id,
                "retrieval_source": "dahua_rtsp_playback",
            },
        },
    )
    access_url = f"/api/v1/videos/assets/{video_asset_id}/content"
    repositories.update_video_asset_url(db, video_asset_id, access_url)
    if session_id is not None:
        repositories.create_session_video_asset_link(
            db,
            session_id,
            video_asset_id,
            {
                "section": section,
                "sequence_no": None,
                "clip_start_time": start_time,
                "clip_end_time": end_time,
                "is_primary": True,
                "metadata": {
                    "retrieval_source": "dahua_rtsp_playback",
                },
            },
        )
    return VideoRetrievalQueued(
        video_asset_id=video_asset_id,
        session_id=session_id,
        trigger_id=trigger_id,
        location_id=location_id,
        section=section,
        requested_start_time=start_time,
        requested_end_time=end_time,
        delayed_seconds=delayed_seconds,
        adjusted_start_time=adjusted_start_time,
        adjusted_end_time=adjusted_end_time,
        output_path=str(output_path),
        rtsp_url=rtsp_url,
        dahua_host=dahua_host,
        dahua_username=dahua_username,
        rtsp_port=rtsp_port,
        status="not_retrieved",
        video_url=access_url,
    )


def _resolve_local_video_retrieval_output_path(
    *,
    video_asset_row: dict[str, Any],
    location_id: int,
    session_id: int | None,
    trigger_id: int | None,
    alert_id: int | None,
) -> str:
    existing_file_path = str(video_asset_row.get("file_path") or "").strip()
    if existing_file_path and not existing_file_path.startswith("spaces://"):
        return existing_file_path

    captured_start = video_asset_row.get("captured_start_time")
    captured_end = video_asset_row.get("captured_end_time")
    section = str(video_asset_row.get("section") or "").strip()
    if not section:
        raise ValueError(f"Video asset {int(video_asset_row['id'])} does not have a section.")
    if not isinstance(captured_start, datetime) or not isinstance(captured_end, datetime):
        raise ValueError(f"Video asset {int(video_asset_row['id'])} is missing capture timestamps.")

    filename = f"{section}_playback_{_format_dahua_playback_time(captured_start)}_{_format_dahua_playback_time(captured_end)}.mp4"
    if session_id is not None:
        return str(session_tmp_video_path(location_id, session_id, section, filename))
    if trigger_id is not None:
        return str(trigger_tmp_video_path(location_id, trigger_id, section, filename))
    if alert_id is not None:
        return str(alert_tmp_video_path(location_id, alert_id, section, filename))
    raise ValueError("Either session_id, trigger_id, or alert_id is required for video retrieval.")


def build_retrieval_job_from_video_asset(db: Session, video_asset_id: int) -> VideoRetrievalQueued:
    video_asset = repositories.get_video_asset(db, video_asset_id)
    section = str(video_asset.get("section") or "").strip()
    if not section:
        raise ValueError(f"Video asset {video_asset_id} does not have a section.")

    trigger_id = video_asset.get("trigger_id")
    session_id = None
    location_id = None

    if trigger_id is not None:
        trigger = repositories.get_trigger(db, int(trigger_id))
        location_id = int(trigger["location_id"])
    else:
        candidates = repositories.list_pending_video_asset_retrievals(db, limit=500)
        matched = next((row for row in candidates if int(row["id"]) == video_asset_id), None)
        if matched is None:
            matched = next((row for row in repositories.list_running_video_asset_retrievals(db) if int(row["id"]) == video_asset_id), None)
        if matched is None:
            raise ValueError(f"Could not resolve session/location for video asset {video_asset_id}.")
        session_id = int(matched["session_id"]) if matched.get("session_id") is not None else None
        location_id = int(matched["location_id"]) if matched.get("location_id") is not None else None

    if location_id is None:
        raise ValueError(f"Could not resolve location_id for video asset {video_asset_id}.")

    start_time = video_asset.get("captured_start_time")
    end_time = video_asset.get("captured_end_time")
    if start_time is None or end_time is None:
        raise ValueError(f"Video asset {video_asset_id} is missing capture timestamps.")

    cctv = repositories.get_cctv_by_location_section(db, location_id=location_id, section=section)
    location = repositories.get_location_endpoint(db, location_id)
    channel = str(cctv.get("recorder_channel") or "").strip()
    if not channel:
        raise ValueError(f"{section.capitalize()} CCTV record does not have a recorder_channel.")
    dahua_host = str(location.get("dahua_host") or "").strip()
    dahua_username = str(location.get("dahua_username") or "").strip()
    dahua_password_encrypted = str(location.get("dahua_password_encrypted") or "").strip()
    if not dahua_host or not dahua_username or not dahua_password_encrypted:
        raise ValueError(f"Location {location_id} does not have complete Dahua host credentials configured.")
    dahua_password = decrypt_secret(dahua_password_encrypted)
    rtsp_port = int(location.get("rtsp_port") or settings.dahua_rtsp_port)
    delayed_seconds = _current_delayed_seconds(db, location_id=location_id, section=section, cctv=cctv)
    adjusted_start_time = start_time - timedelta(seconds=delayed_seconds)
    adjusted_end_time = end_time - timedelta(seconds=delayed_seconds)
    rtsp_url = _build_dahua_rtsp_playback_url(
        host=dahua_host,
        username=dahua_username,
        password=dahua_password,
        rtsp_port=rtsp_port,
        channel=channel,
        start_time=adjusted_start_time,
        end_time=adjusted_end_time,
    )
    output_path = _resolve_local_video_retrieval_output_path(
        video_asset_row=video_asset,
        location_id=location_id,
        session_id=session_id,
        trigger_id=int(trigger_id) if trigger_id is not None else None,
        alert_id=(
            int(video_asset.get("metadata", {}).get("alert_id"))
            if isinstance(video_asset.get("metadata"), dict) and video_asset.get("metadata", {}).get("alert_id") is not None
            else None
        ),
    )
    metadata = video_asset.get("metadata") if isinstance(video_asset.get("metadata"), Mapping) else {}
    claimed_from_status = str(metadata.get("claimed_from_status") or video_asset.get("status") or "retrieving")
    retrieval_mode = str(metadata.get("retrieval_mode") or "").strip().lower() or None

    return VideoRetrievalQueued(
        video_asset_id=video_asset_id,
        session_id=session_id,
        trigger_id=int(trigger_id) if trigger_id is not None else None,
        location_id=location_id,
        section=section,
        requested_start_time=start_time,
        requested_end_time=end_time,
        delayed_seconds=delayed_seconds,
        adjusted_start_time=adjusted_start_time,
        adjusted_end_time=adjusted_end_time,
        output_path=output_path,
        rtsp_url=rtsp_url,
        dahua_host=dahua_host,
        dahua_username=dahua_username,
        rtsp_port=rtsp_port,
        status=claimed_from_status,
        video_url=str(video_asset.get("video_url") or f"/api/v1/videos/assets/{video_asset_id}/content"),
        retrieval_mode=retrieval_mode,
    )


def build_retrieval_job_from_trigger_frame_asset(db: Session, frame_asset_id: int) -> TriggerFrameAssetRetrievalQueued:
    frame_asset = repositories.get_trigger_frame_asset(db, frame_asset_id)
    trigger_id = int(frame_asset["trigger_id"])
    location_id = int(frame_asset["location_id"])
    start_time = frame_asset.get("start_time")
    end_time = frame_asset.get("end_time")
    if start_time is None or end_time is None:
        raise ValueError(f"Frame asset {frame_asset_id} is missing capture timestamps.")

    section = "entrance"
    cctv = repositories.get_cctv_by_location_section(db, location_id=location_id, section=section)
    location = repositories.get_location_endpoint(db, location_id)
    channel = str(cctv.get("recorder_channel") or "").strip()
    if not channel:
        raise ValueError("Entrance CCTV record does not have a recorder_channel.")
    dahua_host = str(location.get("dahua_host") or "").strip()
    dahua_username = str(location.get("dahua_username") or "").strip()
    dahua_password_encrypted = str(location.get("dahua_password_encrypted") or "").strip()
    if not dahua_host or not dahua_username or not dahua_password_encrypted:
        raise ValueError(f"Location {location_id} does not have complete Dahua host credentials configured.")
    dahua_password = decrypt_secret(dahua_password_encrypted)
    rtsp_port = int(location.get("rtsp_port") or settings.dahua_rtsp_port)
    delayed_seconds = _current_delayed_seconds(db, location_id=location_id, section=section, cctv=cctv)
    adjusted_start_time = start_time - timedelta(seconds=delayed_seconds)
    adjusted_end_time = end_time - timedelta(seconds=delayed_seconds)
    rtsp_url = _build_dahua_rtsp_playback_url(
        host=dahua_host,
        username=dahua_username,
        password=dahua_password,
        rtsp_port=rtsp_port,
        channel=channel,
        start_time=adjusted_start_time,
        end_time=adjusted_end_time,
    )
    output_dir = (
        tmp_media_root()
        / f"location_{location_id}"
        / f"trigger_{trigger_id}"
        / section
        / "frames"
        / f"frame_asset_{frame_asset_id}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    return TriggerFrameAssetRetrievalQueued(
        frame_asset_id=frame_asset_id,
        trigger_id=trigger_id,
        location_id=location_id,
        section=section,
        requested_start_time=start_time,
        requested_end_time=end_time,
        adjusted_start_time=adjusted_start_time,
        adjusted_end_time=adjusted_end_time,
        output_dir=str(output_dir),
        rtsp_url=rtsp_url,
    )


def build_entrance_analysis_job_from_video_asset(db: Session, video_asset_id: int) -> EntranceAnalysisQueued:
    from . import session_analysis
    session_analysis.require_active()
    video_asset = repositories.get_video_asset(db, video_asset_id)
    trigger_id = video_asset.get("trigger_id")
    if trigger_id is None:
        raise ValueError(f"Video asset {video_asset_id} does not have a related trigger.")
    if str(video_asset.get("section") or "") != "entrance":
        raise ValueError(f"Video asset {video_asset_id} is not an entrance video.")
    video_path = str(video_asset.get("file_path") or "").strip()
    if not video_path:
        raise ValueError(f"Video asset {video_asset_id} does not have a file path.")
    trigger = repositories.get_trigger(db, int(trigger_id))
    session_id = None
    try:
        existing_session = repositories.get_session_by_entry_trigger_id(db, int(trigger_id))
        session_id = int(existing_session["id"])
    except ValueError:
        session_id = None
    video_asset = _repair_video_asset_source_file_path_for_analysis(
        db,
        video_asset_row=video_asset,
        location_id=int(trigger["location_id"]),
        session_id=session_id,
        trigger_id=int(trigger_id),
    )
    video_path = str(video_asset.get("file_path") or "").strip()
    _ensure_analysis_uses_source_video(video_path, video_asset_id=video_asset_id)
    return EntranceAnalysisQueued(
        video_asset_id=video_asset_id,
        trigger_id=int(trigger_id),
        session_id=session_id,
        location_id=int(trigger["location_id"]),
        video_path=video_path,
        model_name=None,
    )


def _trigger_frame_spaces_key(
    *,
    location_id: int,
    trigger_id: int,
    section: str,
    filename: str,
) -> str:
    return build_spaces_object_key(
        f"location_{location_id}",
        f"trigger_{trigger_id}",
        section,
        "frames",
        filename,
    )


def _trigger_frame_crop_filter() -> str | None:
    # The left and right portions of these entrance frames are street/background,
    # not the door - cropping them out before they ever reach Spaces or Gemini
    # shrinks every downstream image (and every carry-forward resend of it) for
    # free, and removes exactly the kind of background clutter that has caused
    # mismatched-identity hallucinations in the grouping prompt.
    left_fraction = max(0.0, _coerce_number(settings.trigger_frame_crop_left_fraction, 0.0))
    right_fraction = max(0.0, _coerce_number(settings.trigger_frame_crop_right_fraction, 0.0))
    if left_fraction <= 0 and right_fraction <= 0:
        return None
    if left_fraction + right_fraction >= 0.9:
        scale = 0.9 / (left_fraction + right_fraction)
        left_fraction *= scale
        right_fraction *= scale
    keep = 1 - left_fraction - right_fraction
    return f"crop=iw*{keep}:ih:iw*{left_fraction}:0"


def _build_frame_batch_capture_command(
    rtsp_url: str,
    *,
    start_offset_seconds: float,
    gap_seconds: float,
    frame_count: int,
    output_pattern: Path,
    apply_entrance_crop: bool = True,
    image_scale: float = 1.0,
) -> list[str]:
    if not 0 < image_scale <= 1:
        raise ValueError("Image scale must be greater than 0 and at most 1.")
    crop_filter = _trigger_frame_crop_filter() if apply_entrance_crop else None
    fps_filter = f"fps={1 / max(0.04, gap_seconds):.6f}"
    vf_filter = f"{crop_filter},{fps_filter}" if crop_filter else fps_filter
    if image_scale < 1:
        vf_filter += f",scale=iw*{image_scale:.6f}:ih*{image_scale:.6f}"
    return [
        settings.ffmpeg_bin,
        "-y",
        "-rtsp_transport",
        "tcp",
        "-threads",
        str(max(1, int(settings.dahua_ffmpeg_threads))),
        "-i",
        rtsp_url,
        "-ss",
        f"{max(0.0, start_offset_seconds):.3f}",
        "-vf",
        vf_filter,
        "-frames:v",
        str(max(1, frame_count)),
        "-q:v",
        "2",
        str(output_pattern),
    ]


def _build_frame_capture_command(rtsp_url: str, offset_seconds: float, output_path: Path) -> list[str]:
    command = [
        settings.ffmpeg_bin,
        "-y",
        "-rtsp_transport",
        "tcp",
        "-threads",
        str(max(1, int(settings.dahua_ffmpeg_threads))),
        "-i",
        rtsp_url,
        "-ss",
        f"{max(0.0, offset_seconds):.3f}",
    ]
    crop_filter = _trigger_frame_crop_filter()
    if crop_filter:
        command += ["-vf", crop_filter]
    command += [
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(output_path),
    ]
    return command


def _selected_trigger_frame_offsets(duration_seconds: float, db: Session | None = None) -> tuple[list[float], int]:
    # Fixed-interval sampling from the start of the window (offset 0), not spread
    # across the whole window - e.g. 6 frames, 1 second apart: [0, 1, 2, 3, 4, 5].
    frame_count = _grouping_frames_per_trigger(db)
    interval_seconds = max(0.01, _coerce_number(settings.trigger_frame_interval_seconds, 1.0))
    duration_seconds = max(0.0, float(duration_seconds))
    offsets = [min(duration_seconds, index * interval_seconds) for index in range(frame_count)]
    return offsets, frame_count


def _run_trigger_frame_retrieval_job(
    *,
    video_asset_id: int,
    trigger_id: int | None,
    location_id: int,
    section: str,
    start_time: datetime,
    end_time: datetime,
    rtsp_url: str,
    output_path: str,
) -> None:
    db = TransactionalSessionLocal()
    script_run_id = repositories.create_script_run_started(
        db,
        session_id=None,
        trigger_id=trigger_id,
        script_name="retrieve_video",
        model_name="dahua_rtsp_playback:trigger_frames",
        status="running",
        command=SCRIPT_RUN_COMMAND_REDACTED,
        runner_payload={"video_asset_id": video_asset_id, "location_id": location_id},
    )
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    try:
        if trigger_id is None:
            raise ValueError("Frame retrieval requires a trigger_id.")
        if not is_spaces_configured():
            raise RuntimeError("Frame retrieval requires DigitalOcean Spaces.")

        frame_root = Path(output_path).with_suffix("") / "frames"
        frame_root.mkdir(parents=True, exist_ok=True)
        duration_seconds = max(0.0, (end_time - start_time).total_seconds())
        offsets, planned_frame_count = _selected_trigger_frame_offsets(duration_seconds, db)
        frame_count = len(offsets)
        gap_seconds = max(0.04, offsets[1] - offsets[0] if len(offsets) > 1 else duration_seconds or 1.0)

        output_pattern = frame_root / f"trigger_{trigger_id}_frame_%02d.jpg"
        command = _build_frame_batch_capture_command(
            rtsp_url,
            start_offset_seconds=offsets[0] if offsets else 0.0,
            gap_seconds=gap_seconds,
            frame_count=frame_count,
            output_pattern=output_pattern,
        )
        completed_stderr = ""
        try:
            completed = retrieval_lease.run_capture(
                command,
                capture_output=True,
                text=True,
                timeout=max(1, int(settings.retrieval_ffmpeg_timeout_seconds)),
            )
            stdout_parts.append(completed.stdout or "")
            stderr_parts.append(completed.stderr or "")
            completed_stderr = str(completed.stderr or "").strip()
        except subprocess.TimeoutExpired as exc:
            completed_stderr = str(exc.stderr or f"ffmpeg timed out after {settings.retrieval_ffmpeg_timeout_seconds}s")
            stdout_parts.append(str(exc.stdout or ""))
            stderr_parts.append(completed_stderr)

        batch_paths = [
            frame_root / f"trigger_{trigger_id}_frame_{index:02d}.jpg"
            for index in range(1, frame_count + 1)
        ]
        missing_batch_paths = [
            (index, offsets[index - 1], path)
            for index, path in enumerate(batch_paths, start=1)
            if not path.exists()
        ]
        if missing_batch_paths:
            stderr_parts.append(
                f"Batch frame capture produced {frame_count - len(missing_batch_paths)}/{frame_count} images; "
                "falling back to per-frame capture for missing images."
            )
            for index, offset_seconds, local_path in missing_batch_paths:
                fallback_command = _build_frame_capture_command(rtsp_url, offset_seconds, local_path)
                try:
                    completed = retrieval_lease.run_capture(
                        fallback_command,
                        capture_output=True,
                        text=True,
                        timeout=max(1, int(settings.retrieval_ffmpeg_timeout_seconds)),
                    )
                    stdout_parts.append(completed.stdout or "")
                    stderr_parts.append(completed.stderr or "")
                except subprocess.TimeoutExpired as exc:
                    stdout_parts.append(str(exc.stdout or ""))
                    stderr_parts.append(str(exc.stderr or f"ffmpeg timed out after {settings.retrieval_ffmpeg_timeout_seconds}s"))

        frame_payload: list[dict[str, Any]] = []
        for index, offset_seconds in enumerate(offsets, start=1):
            sample_time = start_time + timedelta(seconds=offset_seconds)
            filename = f"trigger_{trigger_id}_frame_{index:02d}_{sample_time.strftime('%Y%m%d_%H%M%S')}.jpg"
            local_path = frame_root / f"trigger_{trigger_id}_frame_{index:02d}.jpg"
            frame_record: dict[str, Any] = {
                "index": index,
                "sample_time": sample_time.isoformat(),
                "offset_seconds": round(float(offset_seconds), 3),
                "status": "ok" if local_path.exists() else "failed",
                "stderr": completed_stderr[-1000:],
            }
            if frame_record["status"] == "ok":
                object_key = _trigger_frame_spaces_key(
                    location_id=location_id,
                    trigger_id=trigger_id,
                    section=section,
                    filename=filename,
                )
                upload_result = upload_private_file(local_path, object_key, content_type=guess_media_type(str(local_path)))
                frame_record["image_object_key"] = object_key
                frame_record["image_url"] = str(upload_result.get("public_url") or _spaces_download_url_for_object_key(object_key))
            frame_payload.append(frame_record)

        ok_frames = [frame for frame in frame_payload if frame.get("status") == "ok"]
        final_status = "retrieved" if ok_frames else "issue"
        metadata = {
            "retrieval_mode": "trigger_frames",
            "sampling_strategy": "first_n_from_even_window",
            "planned_frame_count": planned_frame_count,
            "frame_count_requested": frame_count,
            "first_frame_count_from_planned_window": frame_count,
            "frame_gap_seconds": round(float(gap_seconds), 3),
            "frames_retrieved_count": len(ok_frames),
            "frames": frame_payload,
        }
        repositories.update_video_asset(
            db,
            video_asset_id,
            {
                "video_url": str(ok_frames[-1].get("image_url") if ok_frames else f"/api/v1/videos/assets/{video_asset_id}/content"),
                "file_path": output_path,
                "captured_start_time": start_time,
                "captured_end_time": end_time,
                "retrieved_at": datetime.now(UTC) if ok_frames else None,
                "analyzed_at": None,
                "retention_until": end_time + timedelta(days=3),
                "status": final_status,
                "metadata": metadata,
            },
        )
        repositories.finish_script_run(
            db,
            script_run_id,
            status="success" if ok_frames else "failed",
            stdout_log="\n".join(part for part in stdout_parts if part),
            stderr_log="\n".join(part for part in stderr_parts if part),
        )
    except Exception as exc:
        repositories.update_video_asset(
            db,
            video_asset_id,
            {
                "video_url": f"/api/v1/videos/assets/{video_asset_id}/content",
                "file_path": output_path,
                "captured_start_time": start_time,
                "captured_end_time": end_time,
                "retrieved_at": None,
                "analyzed_at": None,
                "retention_until": end_time + timedelta(days=3),
                "status": "issue",
                "metadata": {"retrieval_mode": "trigger_frames", "error": str(exc)},
            },
        )
        repositories.finish_script_run(
            db,
            script_run_id,
            status="failed",
            stdout_log="\n".join(part for part in stdout_parts if part),
            stderr_log=str(exc),
        )
        if isinstance(exc, retrieval_lease.RetrievalLeaseLost):
            raise
    finally:
        db.close()


def _run_video_retrieval_job(
    *,
    video_asset_id: int,
    session_id: int | None,
    trigger_id: int | None,
    location_id: int,
    section: str,
    start_time: datetime,
    end_time: datetime,
    delayed_seconds: int,
    adjusted_start_time: datetime,
    adjusted_end_time: datetime,
    output_path: str,
    rtsp_url: str,
    dahua_host: str,
    dahua_username: str,
    rtsp_port: int,
) -> None:
    db = TransactionalSessionLocal()
    command: list[str] = []
    existing_asset = repositories.get_video_asset(db, video_asset_id)
    metadata: dict[str, Any] = dict(existing_asset.get("metadata") or {})
    metadata["local_file_path"] = output_path
    script_run_id = repositories.create_script_run_started(
        db,
        session_id=session_id,
        trigger_id=trigger_id,
        script_name="retrieve_video",
        model_name=f"dahua_rtsp_playback:{settings.dahua_output_video_codec}",
        status="running",
        command=SCRIPT_RUN_COMMAND_REDACTED,
        runner_payload={"video_asset_id": video_asset_id, "location_id": location_id},
    )
    try:
        target_path = Path(output_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        command = _build_retrieval_command(rtsp_url, target_path)
        completed = retrieval_lease.run_capture(command, capture_output=True, text=True,
                                               timeout=max(60, settings.retrieval_stale_seconds))
        status = "success" if completed.returncode == 0 else "failed"
        source_upload_url = f"/api/v1/videos/assets/{video_asset_id}/content"
        source_file_path = output_path
        if status == "success":
            try:
                video_asset_row = repositories.get_video_asset(db, video_asset_id)
                upload_target = _build_source_video_upload_target(
                    video_asset_row=video_asset_row,
                    location_id=location_id,
                    session_id=session_id,
                    trigger_id=trigger_id,
                    source_video_path=output_path,
                )
                upload_result = upload_private_file(
                    target_path,
                    upload_target["object_key"],
                    content_type=guess_media_type(str(target_path)),
                )
                source_upload_url = str(upload_result.get("public_url") or upload_target["video_url"])
                source_file_path = f"spaces://{upload_target['object_key']}"
                metadata["source_object_key"] = upload_target["object_key"]
            except Exception as upload_exc:
                metadata.update({
                    "warning": "spaces_upload_failed_after_retrieval",
                    "spaces_upload_error": str(upload_exc),
                })
                logger.warning(
                    "Spaces upload failed after successful retrieval for video_asset_id=%s; keeping local file ready. error=%s",
                    video_asset_id,
                    upload_exc,
                )
        repositories.update_video_asset(
            db,
            video_asset_id,
            {
                "video_url": source_upload_url,
                "file_path": source_file_path,
                "captured_start_time": start_time,
                "captured_end_time": end_time,
                "retrieved_at": datetime.now(UTC) if status == "success" else None,
                "analyzed_at": None,
                "retention_until": end_time + timedelta(days=3),
                "status": "ready" if status == "success" else "issue",
                "metadata": metadata,
            },
        )
        repositories.finish_script_run(
            db,
            script_run_id,
            status=status,
            stdout_log=completed.stdout,
            stderr_log=completed.stderr,
        )
        if status == "success" and source_file_path.startswith("spaces://"):
            _remove_uploaded_temp_video(target_path)
        if status != "success" and section == "kiosk" and session_id is not None:
            repositories.update_session_fields(
                db,
                session_id=int(session_id),
                status="issue",
                issue_reason=(completed.stderr or completed.stdout or "Kiosk video retrieval failed.").strip(),
            )
    except Exception as exc:
        repositories.update_video_asset(
            db,
            video_asset_id,
            {
                "video_url": f"/api/v1/videos/assets/{video_asset_id}/content",
                "file_path": output_path,
                "captured_start_time": start_time,
                "captured_end_time": end_time,
                "retrieved_at": None,
                "analyzed_at": None,
                "retention_until": end_time + timedelta(days=3),
                "status": "issue",
                "metadata": metadata,
            },
        )
        repositories.finish_script_run(
            db,
            script_run_id,
            status="failed",
            stdout_log="",
            stderr_log=str(exc),
        )
        if isinstance(exc, retrieval_lease.RetrievalLeaseLost):
            raise
    finally:
        db.close()


def start_trigger_frame_asset_retrieval_job(job: TriggerFrameAssetRetrievalQueued) -> None:
    # Queued jobs defer rather than occupying a subprocess for a 180s lock wait.
    lock_conn = _acquire_retrieval_ffmpeg_lock(wait_seconds=0)
    if lock_conn is None:
        raise RetrievalSlotBusy("Waiting for exclusive ffmpeg/NVR access; another retrieval owns the slot. No capture started.")
    try:
        _run_trigger_frame_asset_retrieval_job(job)
    finally:
        _release_retrieval_ffmpeg_lock(lock_conn)


def _run_trigger_frame_asset_retrieval_job(job: TriggerFrameAssetRetrievalQueued) -> None:
    db = TransactionalSessionLocal()
    # Diagnostic-only: how late this retrieval is actually running compared to
    # its own requested window, and compared to the trigger that caused it -
    # lets us see retrieval/queue delay directly per job instead of having to
    # reconstruct it later from raw trigger_time/start_time/end_time rows.
    retrieval_started_at = _time_period_now()
    trigger_time_for_delay: datetime | None = None
    try:
        trigger_time_for_delay = _coerce_datetime_value(repositories.get_trigger(db, job.trigger_id).get("trigger_time"))
    except Exception:
        logger.exception("Could not load trigger_time for delay diagnostics trigger_id=%s", job.trigger_id)
    script_run_id = repositories.create_script_run_started(
        db,
        session_id=None,
        trigger_id=job.trigger_id,
        script_name="retrieve_video",
        model_name="dahua_rtsp_playback:trigger_frame_asset",
        status="running",
        command=SCRIPT_RUN_COMMAND_REDACTED,
        runner_payload={
            "frame_asset_id": job.frame_asset_id,
            "location_id": job.location_id,
            "start_time": job.requested_start_time.isoformat(),
            "end_time": job.requested_end_time.isoformat(),
            "retrieval_started_at": retrieval_started_at.isoformat(),
            "delay_seconds_since_window_start": (retrieval_started_at - job.requested_start_time).total_seconds(),
            "delay_seconds_since_window_end": (retrieval_started_at - job.requested_end_time).total_seconds(),
            "trigger_time": trigger_time_for_delay.isoformat() if trigger_time_for_delay else None,
            "delay_seconds_since_trigger_time": (
                (retrieval_started_at - trigger_time_for_delay).total_seconds()
                if trigger_time_for_delay is not None
                else None
            ),
        },
    )
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    try:
        if not is_spaces_configured():
            raise RuntimeError("Frame retrieval requires DigitalOcean Spaces.")

        output_dir = Path(job.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        duration_seconds = max(0.0, (job.requested_end_time - job.requested_start_time).total_seconds())
        offsets, planned_frame_count = _selected_trigger_frame_offsets(duration_seconds, db)
        frame_count = len(offsets)
        gap_seconds = max(0.04, offsets[1] - offsets[0] if len(offsets) > 1 else duration_seconds or 1.0)

        output_pattern = output_dir / f"trigger_{job.trigger_id}_asset_{job.frame_asset_id}_frame_%02d.jpg"
        command = _build_frame_batch_capture_command(
            job.rtsp_url,
            start_offset_seconds=offsets[0] if offsets else 0.0,
            gap_seconds=gap_seconds,
            frame_count=frame_count,
            output_pattern=output_pattern,
        )
        try:
            completed = retrieval_lease.run_capture(
                command,
                capture_output=True,
                text=True,
                timeout=max(1, int(settings.retrieval_ffmpeg_timeout_seconds)),
            )
            stdout_parts.append(completed.stdout or "")
            stderr_parts.append(completed.stderr or "")
        except subprocess.TimeoutExpired as exc:
            stdout_parts.append(str(exc.stdout or ""))
            stderr_parts.append(str(exc.stderr or f"ffmpeg timed out after {settings.retrieval_ffmpeg_timeout_seconds}s"))

        batch_paths = [
            output_dir / f"trigger_{job.trigger_id}_asset_{job.frame_asset_id}_frame_{index:02d}.jpg"
            for index in range(1, frame_count + 1)
        ]
        missing_batch_paths = [
            (index, offsets[index - 1], path)
            for index, path in enumerate(batch_paths, start=1)
            if not path.exists()
        ]
        if missing_batch_paths:
            stderr_parts.append(
                f"Batch frame capture produced {frame_count - len(missing_batch_paths)}/{frame_count} images; "
                "falling back to per-frame capture for missing images."
            )
            for index, offset_seconds, local_path in missing_batch_paths:
                fallback_command = _build_frame_capture_command(job.rtsp_url, offset_seconds, local_path)
                try:
                    completed = retrieval_lease.run_capture(
                        fallback_command,
                        capture_output=True,
                        text=True,
                        timeout=max(1, int(settings.retrieval_ffmpeg_timeout_seconds)),
                    )
                    stdout_parts.append(completed.stdout or "")
                    stderr_parts.append(completed.stderr or "")
                except subprocess.TimeoutExpired as exc:
                    stdout_parts.append(str(exc.stdout or ""))
                    stderr_parts.append(str(exc.stderr or f"ffmpeg timed out after {settings.retrieval_ffmpeg_timeout_seconds}s"))

        frame_rows: list[dict[str, Any]] = []
        for index, offset_seconds in enumerate(offsets, start=1):
            sample_time = job.requested_start_time + timedelta(seconds=offset_seconds)
            local_path = output_dir / f"trigger_{job.trigger_id}_asset_{job.frame_asset_id}_frame_{index:02d}.jpg"
            filename = (
                f"trigger_{job.trigger_id}_asset_{job.frame_asset_id}_"
                f"frame_{index:02d}_{sample_time.strftime('%Y%m%d_%H%M%S')}.jpg"
            )
            row: dict[str, Any] = {
                "frame_index": index,
                "sample_time": sample_time,
                "image_url": None,
                "status": "failed",
            }
            if local_path.exists():
                object_key = _trigger_frame_spaces_key(
                    location_id=job.location_id,
                    trigger_id=job.trigger_id,
                    section=job.section,
                    filename=filename,
                )
                upload_result = upload_private_file(local_path, object_key, content_type=guess_media_type(str(local_path)))
                row["image_url"] = str(upload_result.get("public_url") or _spaces_download_url_for_object_key(object_key))
                row["status"] = "ok"
            frame_rows.append(row)

        repositories.replace_trigger_frame_rows(
            db,
            frame_asset_id=job.frame_asset_id,
            trigger_id=job.trigger_id,
            frames=frame_rows,
        )
        ok_count = sum(1 for row in frame_rows if row.get("status") == "ok")
        final_status = "retrieved" if ok_count else "issue"
        if ok_count >= frame_count:
            error = None
        elif ok_count:
            error = (
                f"Retrieved {ok_count}/{frame_count} trigger frames. "
                "Check the retrieve_video script log for missing-frame ffmpeg errors."
            )
        else:
            error = "No trigger frames were retrieved."
        repositories.update_trigger_frame_asset_status(db, job.frame_asset_id, final_status, error=error)
        repositories.finish_script_run(
            db,
            script_run_id,
            status="success" if ok_count else "failed",
            stdout_log="\n".join(part for part in stdout_parts if part),
            stderr_log="\n".join(part for part in stderr_parts if part),
        )
    except Exception as exc:
        repositories.update_trigger_frame_asset_status(db, job.frame_asset_id, "issue", error=str(exc))
        repositories.finish_script_run(
            db,
            script_run_id,
            status="failed",
            stdout_log="\n".join(part for part in stdout_parts if part),
            stderr_log="\n".join(part for part in stderr_parts if part) or str(exc),
        )
        if isinstance(exc, retrieval_lease.RetrievalLeaseLost):
            raise
    finally:
        db.close()


def start_video_retrieval_job(job: VideoRetrievalQueued) -> None:
    # Holds the same lock _capture_snapshot_frame uses for the whole job, not
    # just around each individual ffmpeg call inside it - this job was
    # already exclusive within VideoRetrievalWorker's own single-slot queue,
    # so there's no extra serialization cost, and it guarantees an ad-hoc
    # direct capture (kiosk probe, carry-evidence re-check) can never overlap
    # with it either. Contention returns the job to its queue without waiting
    # for stale-job recovery or spending a capture attempt.
    lock_conn = _acquire_retrieval_ffmpeg_lock(wait_seconds=0)
    if lock_conn is None:
        raise RetrievalSlotBusy("Waiting for exclusive ffmpeg/NVR access; another retrieval owns the slot. No capture started.")
    try:
        if job.status == "not_retrieved" and job.section == "entrance" and job.retrieval_mode != "full_video":
            _run_trigger_frame_retrieval_job(
                video_asset_id=job.video_asset_id,
                trigger_id=job.trigger_id,
                location_id=job.location_id,
                section=job.section,
                start_time=job.requested_start_time,
                end_time=job.requested_end_time,
                rtsp_url=job.rtsp_url,
                output_path=job.output_path,
            )
            return
        _run_video_retrieval_job(
            video_asset_id=job.video_asset_id,
            session_id=job.session_id,
            trigger_id=job.trigger_id,
            location_id=job.location_id,
            section=job.section,
            start_time=job.requested_start_time,
            end_time=job.requested_end_time,
            delayed_seconds=job.delayed_seconds,
            adjusted_start_time=job.adjusted_start_time,
            adjusted_end_time=job.adjusted_end_time,
            output_path=job.output_path,
            rtsp_url=job.rtsp_url,
            dahua_host=job.dahua_host,
            dahua_username=job.dahua_username,
            rtsp_port=job.rtsp_port,
        )
    finally:
        _release_retrieval_ffmpeg_lock(lock_conn)


def start_entrance_analysis_job(job: EntranceAnalysisQueued) -> ScriptExecutionResult:
    db = TransactionalSessionLocal()
    try:
        result = run_entry_for_trigger(
            db,
            trigger_id=job.trigger_id,
            session_id=job.session_id,
            video_path=job.video_path,
            model_name=job.model_name,
        )
        if result.status == "failed":
            repositories.update_video_asset_status(db, job.video_asset_id, "issue")
        elif result.status == "pending":
            repositories.update_video_asset_status(db, job.video_asset_id, "ready")
        return result
    except Exception as exc:
        repositories.update_video_asset_status(db, job.video_asset_id, "issue")
        script_run_id = repositories.create_script_run_started(
            db,
            session_id=job.session_id,
            trigger_id=job.trigger_id,
            script_name="entry",
            model_name=job.model_name or "analysis_worker",
            command=SCRIPT_RUN_COMMAND_REDACTED,
        )
        repositories.finish_script_run(
            db,
            script_run_id,
            status="failed",
            stdout_log="",
            stderr_log=str(exc),
        )
        if section == "kiosk" and session_id is not None:
            repositories.update_session_fields(
                db,
                session_id=int(session_id),
                status="issue",
                issue_reason=str(exc),
            )
        raise
    finally:
        db.close()


def retrieve_entrance_video_window(
    db: Session,
    *,
    trigger_id: int,
    location_id: int,
    start_time: datetime,
    end_time: datetime,
) -> VideoRetrievalQueued:
    return _prepare_video_retrieval(
        db,
        section="entrance",
        location_id=location_id,
        session_id=None,
        trigger_id=trigger_id,
        alert_id=None,
        start_time=start_time,
        end_time=end_time,
    )


def retrieve_kiosk_video_window(
    db: Session,
    *,
    session_id: int,
    location_id: int,
    start_time: datetime,
    end_time: datetime,
) -> VideoRetrievalQueued:
    return _prepare_video_retrieval(
        db,
        section="kiosk",
        location_id=location_id,
        session_id=session_id,
        trigger_id=None,
        alert_id=None,
        start_time=start_time,
        end_time=end_time,
    )


def retrieve_alert_kiosk_video_window(
    db: Session,
    *,
    alert_id: int,
    location_id: int,
    start_time: datetime,
    end_time: datetime,
) -> VideoRetrievalQueued:
    return _prepare_video_retrieval(
        db,
        section="kiosk",
        location_id=location_id,
        session_id=None,
        trigger_id=None,
        alert_id=alert_id,
        start_time=start_time,
        end_time=end_time,
    )


def ensure_kiosk_video_assets_for_session(db: Session, session_id: int) -> list[int]:
    """Ensures a session has kiosk video queued, running the exact same
    group-based transaction matching (_kickoff_kiosk_pipeline_for_session)
    the automatic confidence-analysis kickoff uses. This is the shared entry
    point for every OTHER way a session's kiosk pipeline can be (re)started -
    the Retry button, a manual session end-time update, a manual customer
    exit, and manual session creation - so all of them now see the same
    grouped, pending/failed-aware matching instead of the older, paid-only
    _prepare_session_kiosk_pipeline this used to fall back to. That older
    function is unrelated legacy from before this one existed and is left in
    place only for _maybe_close_session_and_prepare_kiosk's own entrance-
    video-driven auto-close path, which this function does not touch.
    """
    session = repositories.get_session(db, session_id)
    existing_kiosk_videos = repositories.list_session_video_assets(
        db,
        session_id=session_id,
        section="kiosk",
    )
    if existing_kiosk_videos:
        return [int(row["video_asset_id"]) for row in existing_kiosk_videos if row.get("video_asset_id") is not None]

    # Old-shape short-circuit, kept for sessions closed before this function
    # was unified with _kickoff_kiosk_pipeline_for_session: an explicitly
    # empty selected_kiosk_windows alongside a recorded transaction_identification
    # means a prior run of the OLD pipeline already determined there was
    # nothing to queue for this session - nothing new to try here.
    summary = dict(session.get("result_summary") or {})
    pipeline = dict(summary.get("session_close_pipeline") or {})
    selected_windows = pipeline.get("selected_kiosk_windows")
    if isinstance(selected_windows, list) and not selected_windows and pipeline.get("transaction_identification"):
        return []

    session_start_time = session.get("start_time")
    session_end_time = session.get("end_time")
    if session_start_time is None or session_end_time is None:
        repositories.update_session_fields(
            db,
            session_id=session_id,
            status="issue",
            issue_reason="Kiosk retry failed because session start_time or end_time is missing.",
        )
        return []

    location_id = int(session["location_id"])
    exit_trigger_id = session.get("exit_trigger_id")
    exit_trigger_time: datetime | None = None
    if exit_trigger_id is not None:
        try:
            exit_trigger_time = _coerce_datetime_value(repositories.get_trigger(db, int(exit_trigger_id)).get("trigger_time"))
        except Exception:
            logger.exception("Could not load exit trigger time for kiosk window extension trigger_id=%s", exit_trigger_id)

    # Same paid + pending/failed candidate gathering every other caller of
    # _kickoff_kiosk_pipeline_for_session uses.
    transactions = repositories.list_paid_transactions_for_session_window(
        db, location_id=location_id, start_time=session_start_time, end_time=session_end_time
    )
    issue_transactions = repositories.list_non_paid_transactions_for_session_window(
        db, location_id=location_id, start_time=session_start_time, end_time=session_end_time
    )
    result = _kickoff_kiosk_pipeline_for_session(
        db,
        session_id=session_id,
        location_id=location_id,
        transactions=transactions,
        issue_transactions=issue_transactions,
        exit_trigger_time=exit_trigger_time,
    )
    video_asset_ids = [int(value) for value in (result.get("video_asset_ids") or [])]
    # need_review/skipped statuses are already set by _kickoff_kiosk_pipeline_for_session
    # itself - only the success case needs this function to move the session
    # off whatever status it was retried from.
    if result.get("status") == "queued":
        repositories.update_session_fields(db, session_id=session_id, status="pending", issue_reason=None)
    return video_asset_ids


def run_entry_for_trigger(
    db: Session,
    *,
    trigger_id: int,
    session_id: int | None = None,
    video_path: str,
    model_name: str | None = None,
    output_dir: str | None = None,
    gallery_state_path: str | None = None,
) -> ScriptExecutionResult:
    from . import session_analysis
    session_analysis.require_active()
    trigger = repositories.get_trigger(db, trigger_id)
    location_id = int(trigger["location_id"])
    if session_id is None:
        try:
            existing_session = repositories.get_session_by_entry_trigger_id(db, trigger_id)
            session_id = int(existing_session["id"])
        except ValueError:
            session_id = None
    if session_id is not None:
        session = repositories.get_session(db, session_id)
        location_id = int(session["location_id"])
    resolved_output_dir = (
        Path(output_dir)
        if output_dir
        else default_trigger_output_dir(location_id, trigger_id)
    )
    resolved_gallery_state = (
        Path(gallery_state_path)
        if gallery_state_path
        else trigger_gallery_state_path(location_id, trigger_id, "entrance")
    )
    if not _runpod_runner_enabled():
        raise RuntimeError(
            "Runpod entry analysis is not configured. Set THEFT_API_RUNPOD_ENTRY_ENDPOINT_ID "
            "and THEFT_API_RUNPOD_API_KEY in the API environment."
        )
    trigger_time = _coerce_datetime_value(trigger.get("trigger_time"))
    gallery_date = _to_time_period_local_naive(trigger_time).date() if trigger_time is not None else None
    gallery_period_code = _period_code_for_datetime(db, location_id, trigger_time)
    _hydrate_gallery_state_from_active_gallery(
        location_id,
        resolved_gallery_state,
        gallery_date=gallery_date,
        period_code=gallery_period_code,
    )
    video_asset_row = _lookup_video_asset_by_file_path(db, video_path)
    if video_asset_row is None:
        raise RuntimeError("Runpod entry analysis requires a matching video_asset row for the source video.")
    if _runpod_dispatch_busy(db):
        return ScriptExecutionResult(
            script_run_id=None,
            runner_job_id=None,
            script_name="entry",
            model_name=model_name,
            status="pending",
            command=["runpod_serverless", "entry"],
            stdout="",
            stderr="",
            message="Runpod analysis worker is busy. Entry job was not enqueued yet; retry after the current analysis finishes.",
        )
    repositories.update_video_asset_status(db, int(video_asset_row["id"]), "processing")
    video_asset_row, source_video_url = _ensure_source_video_ready_for_runner(
        db,
        video_asset_row=video_asset_row,
        location_id=location_id,
        session_id=session_id,
        trigger_id=trigger_id,
    )
    gallery_state_url = _upload_runner_input_file(
        resolved_gallery_state,
        kind="gallery_state",
        location_id=location_id,
        session_id=session_id,
        trigger_id=trigger_id,
        section="entrance",
    )[1]
    upload_target = _build_processed_video_upload_target(
        video_asset_row=video_asset_row,
        location_id=location_id,
        session_id=session_id,
        trigger_id=trigger_id,
        script_name="entry",
        source_video_path=video_path,
    )
    script_run_id = repositories.create_script_run_started(
        db,
        session_id=session_id,
        trigger_id=trigger_id,
        script_name="entry",
        model_name=model_name or "runpod_runner",
        status="running",
        command=SCRIPT_RUN_COMMAND_REDACTED,
    )
    enqueue_result = _enqueue_runpod_runner(
        kind="entry",
        payload={
            "kind": "entry",
            "video_url": source_video_url,
            "gallery_state_url": gallery_state_url,
            "processed_video_object_key": upload_target["object_key"],
            "callback_url": _build_runpod_webhook_url("entry"),
            "script_run_id": script_run_id,
            "session_id": session_id,
            "location_id": location_id,
            "model_name": model_name,
        },
    )
    repositories.assign_script_run_runner_job(
        db,
        script_run_id,
        runner_job_id=enqueue_result.job_id,
        runner_payload={
            "video_asset_id": int(video_asset_row["id"]),
            "location_id": location_id,
            "session_id": session_id,
            "trigger_id": trigger_id,
            "video_path": video_path,
            "output_dir": str(resolved_output_dir),
            "gallery_state_path": str(resolved_gallery_state),
            "processed_video_url": upload_target["video_url"],
        },
    )
    return ScriptExecutionResult(
        script_run_id=script_run_id,
        runner_job_id=enqueue_result.job_id,
        script_name="entry",
        model_name=model_name,
        status="running",
        command=["runpod_serverless", "entry"],
        stdout="",
        stderr="",
        message="Runpod entry job queued. FastAPI will update MySQL when the webhook completes.",
    )


def run_kiosk_for_session(
    db: Session,
    *,
    session_id: int,
    video_paths: list[str],
    model_name: str | None = None,
    output_dir: str | None = None,
    gallery_state_path: str | None = None,
) -> ScriptExecutionResult:
    from . import session_analysis
    session_analysis.require_active()
    # Dispatches every video passed in as ONE RunPod job (see KioskRunnerRequest
    # in tds_runner) instead of one job per video - a session can have more
    # than one kiosk video (one per non-overlapping paid-transaction window,
    # see _prepare_session_kiosk_pipeline), and batching them avoids paying a
    # separate RunPod cold-start and a separate Gemini call per video.
    if not video_paths:
        raise ValueError("No kiosk video paths were provided to analyze.")
    session = repositories.get_session(db, session_id)
    location_id = int(session["location_id"])
    workdir = build_session_workdir(location_id, session_id)
    resolved_output_dir = Path(output_dir) if output_dir else default_video_output_dir(location_id, session_id, video_paths[0])
    resolved_gallery_state = (
        Path(gallery_state_path)
        if gallery_state_path
        else build_private_gallery_state_path(location_id, session_id)
    )
    if not _runpod_runner_enabled():
        raise RuntimeError(
            "Runpod kiosk analysis is not configured. Set THEFT_API_RUNPOD_KIOSK_ENDPOINT_ID "
            "and THEFT_API_RUNPOD_API_KEY in the API environment."
        )
    _hydrate_gallery_state_from_session_customer_gallery(
        location_id=location_id,
        session_id=session_id,
        gallery_state_path=resolved_gallery_state,
    )
    video_asset_rows = []
    for video_path in video_paths:
        video_asset_row = _lookup_video_asset_by_file_path(db, video_path)
        if video_asset_row is None:
            raise RuntimeError(f"Runpod kiosk analysis requires a matching video_asset row for {video_path}.")
        video_asset_rows.append(video_asset_row)
    if _runpod_dispatch_busy(db):
        return ScriptExecutionResult(
            script_run_id=None,
            runner_job_id=None,
            script_name="kiosk",
            model_name=model_name,
            status="pending",
            command=["runpod_serverless", "kiosk"],
            stdout="",
            stderr="",
            message="Runpod analysis worker is busy. Kiosk job was not enqueued yet; retry after the current analysis finishes.",
        )
    for video_asset_row in video_asset_rows:
        repositories.update_video_asset_status(db, int(video_asset_row["id"]), "processing")

    videos_payload: list[dict[str, Any]] = []
    runner_videos: list[dict[str, Any]] = []
    for video_path, video_asset_row in zip(video_paths, video_asset_rows):
        video_asset_row, source_video_url = _ensure_source_video_ready_for_runner(
            db,
            video_asset_row=video_asset_row,
            location_id=location_id,
            session_id=session_id,
            trigger_id=None,
        )
        upload_target = _build_processed_video_upload_target(
            video_asset_row=video_asset_row,
            location_id=location_id,
            session_id=session_id,
            trigger_id=None,
            script_name="kiosk",
            source_video_path=video_path,
        )
        video_asset_id = int(video_asset_row["id"])
        videos_payload.append(
            {
                "video_asset_id": video_asset_id,
                "video_url": source_video_url,
                "processed_video_object_key": upload_target["object_key"],
            }
        )
        runner_videos.append(
            {
                "video_asset_id": video_asset_id,
                "video_path": video_path,
                "processed_video_url": upload_target["video_url"],
            }
        )

    gallery_state_url = _upload_runner_input_file(
        resolved_gallery_state,
        kind="gallery_state",
        location_id=location_id,
        session_id=session_id,
        trigger_id=None,
        section="kiosk",
    )[1]
    script_run_id = repositories.create_script_run_started(
        db,
        session_id=session_id,
        trigger_id=None,
        script_name="kiosk",
        model_name=model_name or "runpod_runner",
        status="running",
        command=SCRIPT_RUN_COMMAND_REDACTED,
    )
    enqueue_result = _enqueue_runpod_runner(
        kind="kiosk",
        payload={
            "kind": "kiosk",
            "videos": videos_payload,
            "gallery_state_url": gallery_state_url,
            "callback_url": _build_runpod_webhook_url("kiosk"),
            "script_run_id": script_run_id,
            "model_name": model_name,
        },
    )
    repositories.assign_script_run_runner_job(
        db,
        script_run_id,
        runner_job_id=enqueue_result.job_id,
        runner_payload={
            "video_asset_ids": [item["video_asset_id"] for item in runner_videos],
            "location_id": location_id,
            "session_id": session_id,
            "trigger_id": None,
            "videos": runner_videos,
            "output_dir": str(resolved_output_dir),
            "gallery_state_path": str(resolved_gallery_state),
        },
    )
    return ScriptExecutionResult(
        script_run_id=script_run_id,
        runner_job_id=enqueue_result.job_id,
        script_name="kiosk",
        model_name=model_name,
        status="running",
        command=["runpod_serverless", "kiosk"],
        stdout="",
        stderr="",
        message="Runpod kiosk job queued. FastAPI will update MySQL when the webhook completes.",
    )


def _resolve_kiosk_video_asset_for_analysis(db: Session, video_asset_id: int) -> tuple[int, KioskVideoAssetInput]:
    """Validates one kiosk video_asset and resolves its owning session, exactly
    as build_kiosk_analysis_job_from_video_asset used to for a single video -
    kept as its own function so build_kiosk_analysis_job_for_videos can call it
    once per video while batching them into one job for the same session."""
    video_asset = repositories.get_video_asset(db, video_asset_id)
    if str(video_asset.get("section") or "") != "kiosk":
        raise ValueError(f"Video asset {video_asset_id} is not a kiosk video.")
    video_path = str(video_asset.get("file_path") or "").strip()
    if not video_path:
        raise ValueError(f"Video asset {video_asset_id} does not have a file path.")
    session_links = [
        row
        for row in repositories.list_video_asset_session_links(db, video_asset_id)
        if str(row.get("section") or "").strip().lower() == "kiosk"
        and str(row.get("session_status") or "").strip().lower() == "pending"
    ]
    session_ids = [int(row["session_id"]) for row in session_links if row.get("session_id") is not None]
    session_id: int | None
    if not session_ids:
        raise ValueError(f"Video asset {video_asset_id} does not have a related session.")
    if len(dict.fromkeys(session_ids)) > 1:
        chosen_session_id, ownership_meta = _resolve_shared_kiosk_video_session(
            db,
            video_asset_id=video_asset_id,
            video_path=video_path,
            session_ids=session_ids,
        )
        repositories.update_video_asset(
            db,
            video_asset_id,
            {
                "video_url": video_asset.get("video_url"),
                "file_path": video_asset.get("file_path"),
                "captured_start_time": video_asset.get("captured_start_time"),
                "captured_end_time": video_asset.get("captured_end_time"),
                "retrieved_at": video_asset.get("retrieved_at"),
                "analyzed_at": video_asset.get("analyzed_at"),
                "retention_until": video_asset.get("retention_until"),
                "status": video_asset.get("status"),
                "metadata": _merge_metadata(video_asset.get("metadata"), {"kiosk_ownership_resolution": ownership_meta}),
            },
        )
        if chosen_session_id is None:
            raise ValueError(
                f"Video asset {video_asset_id} is linked to multiple pending sessions "
                f"{sorted(dict.fromkeys(session_ids))}, but ownership is ambiguous."
            )
        repositories.delete_session_video_asset_links_for_video_asset_except(
            db,
            video_asset_id=video_asset_id,
            keep_session_id=chosen_session_id,
            section="kiosk",
        )
        session_id = chosen_session_id
    else:
        session_id = int(session_ids[0])
    session = repositories.get_session(db, session_id)
    video_asset = _repair_video_asset_source_file_path_for_analysis(
        db,
        video_asset_row=video_asset,
        location_id=int(session["location_id"]),
        session_id=session_id,
        trigger_id=None,
    )
    video_path = str(video_asset.get("file_path") or "").strip()
    _ensure_analysis_uses_source_video(video_path, video_asset_id=video_asset_id)
    if str(session.get("status") or "").strip().lower() != "pending":
        raise ValueError(
            f"Video asset {video_asset_id} belongs to session {session_id} with status "
            f"{session.get('status')!r}, expected 'pending'."
        )
    return session_id, KioskVideoAssetInput(video_asset_id=video_asset_id, video_path=video_path)


def build_kiosk_analysis_job_for_videos(db: Session, video_asset_ids: list[int]) -> KioskAnalysisQueued:
    if not video_asset_ids:
        raise ValueError("No kiosk video assets were provided to analyze.")
    videos: list[KioskVideoAssetInput] = []
    session_id: int | None = None
    for video_asset_id in video_asset_ids:
        resolved_session_id, video_input = _resolve_kiosk_video_asset_for_analysis(db, video_asset_id)
        if session_id is None:
            session_id = resolved_session_id
        elif resolved_session_id != session_id:
            raise ValueError(
                f"Video asset {video_asset_id} belongs to session {resolved_session_id}, "
                f"not {session_id} - a batched kiosk job must cover exactly one session."
            )
        videos.append(video_input)
    assert session_id is not None
    session = repositories.get_session(db, session_id)
    return KioskAnalysisQueued(
        session_id=session_id,
        location_id=int(session["location_id"]),
        videos=videos,
        model_name=None,
    )


def start_kiosk_analysis_job(job: KioskAnalysisQueued) -> ScriptExecutionResult:
    db = TransactionalSessionLocal()
    try:
        result = run_kiosk_for_session(
            db,
            session_id=job.session_id,
            video_paths=[video.video_path for video in job.videos],
            model_name=job.model_name,
        )
        if result.status == "failed":
            for video in job.videos:
                repositories.update_video_asset_status(db, video.video_asset_id, "issue")
        elif result.status == "pending":
            for video in job.videos:
                repositories.update_video_asset_status(db, video.video_asset_id, "ready")
        return result
    except Exception as exc:
        for video in job.videos:
            repositories.update_video_asset_status(db, video.video_asset_id, "issue")
        script_run_id = repositories.create_script_run_started(
            db,
            session_id=job.session_id,
            trigger_id=None,
            script_name="kiosk",
            model_name=job.model_name or "analysis_worker",
            command=SCRIPT_RUN_COMMAND_REDACTED,
        )
        repositories.finish_script_run(
            db,
            script_run_id,
            status="failed",
            stdout_log="",
            stderr_log=str(exc),
        )
        raise
    finally:
        db.close()


def check_video_ready_policy(created_time: datetime, retries_used: int) -> dict:
    retry_limit = 3
    wait_minutes = 5
    ready_after = created_time + timedelta(minutes=wait_minutes * (retries_used + 1))
    should_mark_issue = retries_used >= retry_limit
    return {
        "retries_used": retries_used,
        "retry_limit": retry_limit,
        "wait_minutes_between_retries": wait_minutes,
        "next_retry_after": ready_after.astimezone(UTC).isoformat(),
        "should_mark_issue": should_mark_issue,
        "recommended_action": "mark_trigger_issue" if should_mark_issue else "retry_when_ready",
        "explanation": (
            "Video is still within retry budget. Wait the suggested interval and check again."
            if not should_mark_issue
            else "Retry limit reached. Mark the trigger as issue and stop downstream automation."
        ),
    }
