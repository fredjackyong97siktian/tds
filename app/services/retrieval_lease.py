"""Own the NVR lock on a dedicated heartbeat connection and fence local captures."""

from contextvars import ContextVar
import logging
import os
import signal
import subprocess
import sys
from threading import Event, RLock, Thread
import time

from sqlalchemy import text

from ..db import retrieval_lock_engine

logger = logging.getLogger("tds.retrieval_lease")
LOCK_NAME = "tds_retrieval_ffmpeg"
IDLE_TIMEOUT_SECONDS = 30 * 60
HEARTBEAT_SECONDS = 3
# Gives an old owner time to detect a DB restart and stop its capture before
# a new owner starts ffmpeg. Socket timeouts are 3s on this dedicated engine.
HANDOVER_SECONDS = 12
_current = ContextVar("retrieval_lease", default=None)


class RetrievalLeaseLost(RuntimeError):
    pass


def kill_capture(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=2)


class RetrievalLease:
    def __init__(self, *, wait_seconds, max_hold_seconds, engine=None,
                 heartbeat_seconds=HEARTBEAT_SECONDS, handover_seconds=HANDOVER_SECONDS):
        self.engine = engine if engine is not None else retrieval_lock_engine
        self.wait_seconds = max(0, wait_seconds)
        self.max_hold_seconds = max(1, max_hold_seconds)
        self.heartbeat_seconds = heartbeat_seconds
        self.handover_seconds = handover_seconds
        self.stop = Event()
        self.ready = Event()
        self.failed = Event()
        self.lock = RLock()
        self.processes = set()
        self.acquired = False
        self.owner_id = None
        self.error = None
        self.last_heartbeat = None
        self.token = None
        self.thread = Thread(target=self._maintain, name="nvr-lock-heartbeat", daemon=True)

    def _heartbeat(self, conn):
        row = conn.execute(text("select is_used_lock(:name) = connection_id() as owned"),
                           {"name": LOCK_NAME}).mappings().first()
        if not row or row.get("owned") != 1:
            raise RetrievalLeaseLost("The NVR lock session lost ownership; capture stopped.")
        self.last_heartbeat = time.monotonic()

    def _stop_captures(self):
        with self.lock:
            for process in list(self.processes):
                kill_capture(process)

    def _maintain(self):
        conn = None
        try:
            conn = self.engine.connect()
            conn.execute(text(f"set session wait_timeout = {IDLE_TIMEOUT_SECONDS}"))
            deadline = time.monotonic() + self.wait_seconds
            while not self.stop.is_set():
                row = conn.execute(text("select get_lock(:name, 0) as acquired"),
                                   {"name": LOCK_NAME}).mappings().first()
                if not row or row.get("acquired") is None:
                    raise RetrievalLeaseLost("MySQL could not acquire the shared NVR lock.")
                if row["acquired"] == 1:
                    self.acquired = True
                    break
                if time.monotonic() >= deadline:
                    return
                self.stop.wait(min(1, max(0, deadline - time.monotonic())))
            if not self.acquired:
                return
            self.owner_id = conn.execute(text("select connection_id() as owner_id")).mappings().first()["owner_id"]
            acquired_at = time.monotonic()
            self._heartbeat(conn)
            # Renew ownership throughout handover; never expire the lock while
            # a healthy capture is running merely because ffmpeg is long-lived.
            while not self.stop.is_set() and time.monotonic() - acquired_at < self.handover_seconds:
                self.stop.wait(max(0, min(self.heartbeat_seconds, self.handover_seconds - (time.monotonic() - acquired_at))))
                if not self.stop.is_set():
                    self._heartbeat(conn)
            if self.stop.is_set():
                return
            logger.info("NVR lock acquired connection_id=%s idle_expiry=%ss", self.owner_id, IDLE_TIMEOUT_SECONDS)
            self.ready.set()
            while not self.stop.wait(self.heartbeat_seconds):
                if time.monotonic() - acquired_at >= self.max_hold_seconds:
                    raise RetrievalLeaseLost("NVR retrieval exceeded its total lifetime; capture stopped and lock closed.")
                self._heartbeat(conn)
        except BaseException as exc:
            self.error = RetrievalLeaseLost(str(exc)) if isinstance(exc, RetrievalLeaseLost) else RetrievalLeaseLost(
                "NVR lock heartbeat failed; capture stopped to prevent overlapping retrievals.")
            self.failed.set()
            logger.warning("%s connection_id=%s", self.error, self.owner_id)
        finally:
            self.stop.set()
            try:
                self._stop_captures()
            except Exception:
                logger.exception("Could not reap a capture after stopping the NVR lease")
            try:
                if conn is not None:
                    # Physically disconnect even after failed SQL; never leave
                    # a named lock held by an idle pooled session.
                    try:
                        conn.invalidate()
                    except Exception:
                        logger.exception("Could not invalidate NVR lock session")
                    finally:
                        try:
                            conn.close()
                        except Exception:
                            logger.exception("Could not close NVR lock session")
            finally:
                self.ready.set()

    def acquire(self):
        self.thread.start()
        try:
            if not self.ready.wait(self.wait_seconds + self.handover_seconds + 15):
                raise RetrievalLeaseLost("NVR lock watchdog did not become ready; no capture started.")
            if self.error:
                raise self.error
            if not self.acquired or self.stop.is_set():
                self.close()
                return None
            self.token = _current.set(self)
            return self
        except BaseException:
            self.close()
            raise

    def check(self):
        if self.failed.is_set() or self.stop.is_set() or not self.thread.is_alive():
            raise self.error or RetrievalLeaseLost("NVR lock is no longer active; no new capture allowed.")
        if self.last_heartbeat is None or time.monotonic() - self.last_heartbeat > HANDOVER_SECONDS:
            self.failed.set()
            self._stop_captures()
            raise RetrievalLeaseLost("NVR lock heartbeat is stale; no new capture allowed.")

    def close(self):
        self.stop.set()
        self._stop_captures()
        if self.thread.ident is not None:
            self.thread.join(timeout=12)
        if self.token is not None:
            _current.reset(self.token)
            self.token = None


def acquire(*, wait_seconds, max_hold_seconds):
    if _current.get() is not None:
        raise RetrievalLeaseLost("Nested NVR capture locks are not supported.")
    return RetrievalLease(wait_seconds=wait_seconds, max_hold_seconds=max_hold_seconds).acquire()


def run_capture(command, *, capture_output=True, text=True, timeout):
    lease = _current.get()
    if lease is None:
        raise RetrievalLeaseLost("NVR capture requires an active guarded lock.")
    with lease.lock:
        lease.check()
        # The launcher sets Linux parent-death SIGKILL before exec(ffmpeg),
        # avoiding unsafe preexec_fn use in this multi-threaded process.
        process = subprocess.Popen(
            [sys.executable, "-m", "app.workers.run_guarded_capture", str(os.getpid()), *command],
            stdout=subprocess.PIPE if capture_output else None,
            stderr=subprocess.PIPE if capture_output else None,
            text=text, start_new_session=True,
        )
        lease.processes.add(process)
    try:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_capture(process)
            stdout, stderr = process.communicate(timeout=2)
            raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr) from None
        lease.check()
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    finally:
        try:
            kill_capture(process)
        finally:
            with lease.lock:
                lease.processes.discard(process)
