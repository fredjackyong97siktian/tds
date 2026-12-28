from __future__ import annotations

import logging
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from threading import Event, Lock

from ..config import settings
from ..db import TransactionalSessionLocal
from .. import repositories
from ..services import workflow_service
from ..services import confidence_media
from .run_retrieval_job import DEFERRED_EXIT_CODE


logger = logging.getLogger("tds.video_retrieval_worker")


@dataclass
class RunningJob:
    process: subprocess.Popen
    location_id: int
    asset_id: int
    asset_kind: str
    started_at: float = field(default_factory=time.monotonic)


class VideoRetrievalWorker:
    # Exactly one ffmpeg process runs at a time, full stop - frame retrieval
    # (quick per-trigger snapshots feeding grouping) and video retrieval (full
    # clips for L1 entrance/kiosk analysis) share this single slot rather than
    # each getting their own budget. Trigger frames are checked first each
    # cycle so a video backlog cannot starve grouping of its required frames.
    #
    # This used to submit jobs to a ThreadPoolExecutor - a stalled ffmpeg/RTSP
    # call (exactly the kind of thing an NVR under load can produce) occupied
    # that thread forever, with no way to force it out. There WAS already a
    # DB-level staleness reset (reset_stale_trigger_frame_asset_retrievals/
    # reset_stale_video_asset_retrievals), but it lived inside the same
    # "if available_slots <= 0: return" early-out as everything else, so it
    # never ran precisely when every slot was stuck and a reset was needed
    # most. Running each job as its own OS subprocess means it can always be
    # force-killed after a timeout, same fix already applied to the grouping
    # and theft-confidence workers.
    def __init__(self) -> None:
        self._max_workers = max(1, settings.retrieval_max_global_workers)
        self._stale_seconds = max(60, settings.retrieval_stale_seconds)
        self._running: dict[str, RunningJob] = {}
        self._lock = Lock()
        self._waiting_lock_owner: int | None = None
        self._stopping = Event()

    def run_forever(self) -> None:
        poll_seconds = max(1, settings.retrieval_poll_seconds)
        logger.info(
            "Video retrieval worker started with poll=%ss max_global=%s max_per_location=%s stale_timeout=%ss",
            poll_seconds,
            self._max_workers,
            settings.retrieval_max_per_location,
            self._stale_seconds,
        )
        try:
            while not self._stopping.is_set():
                try:
                    self._reap_finished_jobs()
                    self._kill_stale_jobs()
                    self._fill_available_slots()
                except Exception:
                    logger.exception("Video retrieval worker loop failed")
                self._stopping.wait(poll_seconds)
        finally:
            self._shutdown_jobs()

    def request_shutdown(self, *_args):
        self._stopping.set()

    def _shutdown_jobs(self):
        with self._lock:
            jobs = list(self._running.values())
        logger.info("Stopping retrieval worker and %s child job(s)", len(jobs))
        for job in jobs:
            if job.process.poll() is None:
                try:
                    job.process.terminate()
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 20
        for job in jobs:
            try:
                job.process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                job.process.kill()
                job.process.wait(timeout=2)
        with self._lock:
            self._running.clear()

    def _reap_finished_jobs(self) -> None:
        finished_ids: list[str] = []
        with self._lock:
            items = list(self._running.items())
        for running_key, job in items:
            exit_code = job.process.poll()
            if exit_code is None:
                continue
            if exit_code == 0:
                logger.info("Retrieval job completed for %s_id=%s location_id=%s", job.asset_kind, job.asset_id, job.location_id)
            elif exit_code == DEFERRED_EXIT_CODE:
                logger.info("Retrieval deferred/interrupted; %s_id=%s location_id=%s recovery recorded (see child job log)",
                            job.asset_kind, job.asset_id, job.location_id)
            else:
                self._record_frame_failure(job, f"Frame retrieval process exited with code {exit_code}.")
                logger.error(
                    "Retrieval job process exited non-zero for %s_id=%s location_id=%s exit_code=%s",
                    job.asset_kind,
                    job.asset_id,
                    job.location_id,
                    exit_code,
                )
            finished_ids.append(running_key)
        if not finished_ids:
            return
        with self._lock:
            for running_key in finished_ids:
                self._running.pop(running_key, None)

    def _record_frame_failure(self, job: RunningJob, error: str) -> None:
        if job.asset_kind != "frame":
            return
        db = TransactionalSessionLocal()
        try:
            repositories.fail_running_frame_retrieval(db, job.asset_id, error)
        finally:
            db.close()

    def _kill_stale_jobs(self) -> None:
        now = time.monotonic()
        with self._lock:
            items = list(self._running.items())
        for running_key, job in items:
            if now - job.started_at < self._stale_seconds:
                continue
            logger.error(
                "Retrieval job stuck for over %ss, killing %s_id=%s location_id=%s pid=%s",
                self._stale_seconds,
                job.asset_kind,
                job.asset_id,
                job.location_id,
                job.process.pid,
            )
            job.process.kill()
            job.process.wait()
            self._record_frame_failure(job, f"Frame retrieval timed out after {self._stale_seconds} seconds.")
            with self._lock:
                self._running.pop(running_key, None)

    def _fill_available_slots(self) -> None:
        if self._stopping.is_set():
            return
        db = TransactionalSessionLocal()
        try:
            confidence_media.finish_pending(db)
            if repositories.is_worker_paused(db, "retrieval"):
                return
            # Always run this, regardless of slot availability - it's exactly
            # when every slot looks busy that a stuck DB row most needs
            # resetting, and a subprocess kill above only clears this
            # worker's own bookkeeping, not a stale row some earlier crashed
            # process left behind.
            stale_count = repositories.reset_stale_trigger_frame_asset_retrievals(
                db,
                settings.retrieval_stale_seconds,
            )
            if stale_count:
                logger.warning("Reset %s stale trigger frame retrieval job(s)", stale_count)
            stale_video_count = repositories.reset_stale_video_asset_retrievals(
                db,
                settings.retrieval_stale_seconds,
            )
            if stale_video_count:
                logger.warning("Reset %s stale video asset retrieval job(s)", stale_video_count)

            with self._lock:
                running_jobs = list(self._running.values())
            available_slots = max(0, self._max_workers - len(running_jobs))
            if available_slots <= 0:
                return

            owner = workflow_service._retrieval_ffmpeg_lock_owner(db)
            if owner is not None:
                if owner != self._waiting_lock_owner:
                    logger.info("NVR/FFmpeg slot busy (MySQL connection_id=%s); leaving frame/video jobs queued", owner)
                self._waiting_lock_owner = owner
                return
            if self._waiting_lock_owner is not None:
                logger.info("NVR/FFmpeg slot released; resuming frame-priority retrieval queue")
                self._waiting_lock_owner = None

            running_by_location: dict[int, int] = {}
            for job in running_jobs:
                running_by_location[job.location_id] = running_by_location.get(job.location_id, 0) + 1

            # Include already-running rows from DB so a restarted worker does not double-book a location.
            for row in repositories.list_running_video_asset_retrievals(db):
                location_id = row.get("location_id")
                if location_id is None:
                    continue
                running_by_location[int(location_id)] = max(
                    running_by_location.get(int(location_id), 0),
                    1,
                )
            for row in repositories.list_running_trigger_frame_asset_retrievals(db):
                location_id = row.get("location_id")
                if location_id is None:
                    continue
                running_by_location[int(location_id)] = max(
                    running_by_location.get(int(location_id), 0),
                    1,
                )

            # Frames unblock scheduled grouping. Priority applies to the next
            # free slot; never interrupt a video that is already running.
            priority_candidates = repositories.list_pending_trigger_frame_asset_retrievals(
                db,
                limit=max(self._max_workers * 10, 20),
            )
            for candidate in priority_candidates:
                if available_slots <= 0 or self._stopping.is_set():
                    break
                location_id = candidate.get("location_id")
                if location_id is None:
                    continue
                location_id = int(location_id)
                if running_by_location.get(location_id, 0) >= max(1, settings.retrieval_max_per_location):
                    continue
                frame_asset_id = int(candidate["id"])
                running_key = f"frame:{frame_asset_id}"
                if running_key in self._running:
                    continue
                claimed = repositories.claim_trigger_frame_asset_for_retrieval(db, frame_asset_id)
                if not claimed:
                    continue

                process = subprocess.Popen(
                    [sys.executable, "-m", "app.workers.run_retrieval_job", "frame", str(frame_asset_id)],
                    start_new_session=True,
                )
                with self._lock:
                    self._running[running_key] = RunningJob(
                        process=process,
                        location_id=location_id,
                        asset_id=frame_asset_id,
                        asset_kind="frame_asset",
                    )
                running_by_location[location_id] = running_by_location.get(location_id, 0) + 1
                available_slots -= 1
                logger.info("Claimed frame retrieval job frame_asset_id=%s location_id=%s pid=%s", frame_asset_id, location_id, process.pid)

            # Videos use the remaining eligible slots after frame jobs.
            video_candidates = repositories.list_pending_video_asset_retrievals(
                db,
                limit=max(self._max_workers * 10, 20),
            )
            for candidate in video_candidates:
                if available_slots <= 0 or self._stopping.is_set():
                    break
                location_id = candidate.get("location_id")
                if location_id is None:
                    continue
                location_id = int(location_id)
                if running_by_location.get(location_id, 0) >= max(1, settings.retrieval_max_per_location):
                    continue
                video_asset_id = int(candidate["id"])
                running_key = f"video:{video_asset_id}"
                if running_key in self._running:
                    continue
                claimed = repositories.claim_video_asset_for_retrieval(db, video_asset_id)
                if not claimed:
                    continue

                process = subprocess.Popen(
                    [sys.executable, "-m", "app.workers.run_retrieval_job", "video", str(video_asset_id)],
                    start_new_session=True,
                )
                with self._lock:
                    self._running[running_key] = RunningJob(
                        process=process,
                        location_id=location_id,
                        asset_id=video_asset_id,
                        asset_kind="video_asset",
                    )
                running_by_location[location_id] = running_by_location.get(location_id, 0) + 1
                available_slots -= 1
                logger.info("Claimed retrieval job video_asset_id=%s location_id=%s pid=%s", video_asset_id, location_id, process.pid)
        finally:
            db.close()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    worker = VideoRetrievalWorker()
    signal.signal(signal.SIGTERM, worker.request_shutdown)
    signal.signal(signal.SIGINT, worker.request_shutdown)
    worker.run_forever()


if __name__ == "__main__":
    main()
