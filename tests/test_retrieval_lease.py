import os
import signal
import subprocess
import sys
from threading import Event, get_ident
import time
import unittest
from unittest.mock import Mock, patch

from sqlalchemy.pool import NullPool

from app.db import retrieval_lock_engine
from app.services import retrieval_lease as leases
from app.workers import run_guarded_capture as launcher


class FakeConnection:
    def __init__(self):
        self.queries = []
        self.threads = set()
        self.acquired = 1
        self.lost = Event()
        self.error = None
        self.closed = Event()
        self.invalidated = False
        self.events = []

    def execute(self, statement, params=None):
        sql = str(statement)
        self.queries.append(sql)
        self.threads.add(get_ident())
        if self.error:
            raise self.error
        if "get_lock" in sql:
            row = {"acquired": self.acquired}
        elif "is_used_lock" in sql:
            row = {"owned": int(not self.lost.is_set())}
        else:
            row = {"owner_id": 31}
        result = Mock()
        result.mappings.return_value.first.return_value = row
        return result

    def invalidate(self):
        self.events.append("disconnect")
        self.invalidated = True

    def close(self):
        self.closed.set()


class RetrievalLeaseTests(unittest.TestCase):
    def setUp(self):
        self.conn = FakeConnection()
        self.engine = Mock()
        self.engine.connect.return_value = self.conn

    def lease(self, **kwargs):
        guard = leases.RetrievalLease(wait_seconds=0, max_hold_seconds=10, engine=self.engine,
                                     heartbeat_seconds=0.01, handover_seconds=0, **kwargs)
        self.addCleanup(guard.close)
        return guard

    def test_lock_engine_never_pools_sessions(self):
        self.assertIsInstance(retrieval_lock_engine.pool, NullPool)

    def test_handover_exceeds_detection_and_cleanup_deadlines(self):
        self.assertGreater(leases.HANDOVER_SECONDS, leases.HEARTBEAT_SECONDS + 3 + 3 + 2)
        self.assertGreater(leases.IDLE_TIMEOUT_SECONDS, leases.HANDOVER_SECONDS)

    def test_handover_renews_lock_before_allowing_first_capture(self):
        guard = self.lease()
        guard.handover_seconds = 0.03
        started = time.monotonic()
        guard.acquire()
        self.assertGreaterEqual(time.monotonic() - started, 0.02)
        self.assertGreaterEqual(sum("is_used_lock" in query for query in self.conn.queries), 2)

    def test_heartbeat_and_idle_expiry_use_only_dedicated_watchdog_thread(self):
        guard = self.lease().acquire()
        self.assertIsNotNone(guard)
        self.assertEqual(leases.IDLE_TIMEOUT_SECONDS, 1800)
        self.assertTrue(any("set session wait_timeout = 1800" in query for query in self.conn.queries))
        time.sleep(0.025)
        self.assertGreaterEqual(sum("is_used_lock" in query for query in self.conn.queries), 2)
        guard.close()
        self.assertNotIn(get_ident(), self.conn.threads)
        self.assertEqual(len(self.conn.threads), 1)
        self.assertTrue(self.conn.invalidated)
        self.assertTrue(self.conn.closed.is_set())
        self.assertFalse(guard.thread.is_alive())

    def test_busy_slot_never_claims_or_starts_capture(self):
        self.conn.acquired = 0
        self.assertIsNone(self.lease().acquire())
        self.assertEqual(sum("get_lock" in query for query in self.conn.queries), 1)
        self.assertTrue(all("get_lock(:name, 0)" in query for query in self.conn.queries if "get_lock" in query))
        self.assertTrue(self.conn.invalidated)

    def test_null_lock_and_database_errors_fail_closed_and_disconnect(self):
        for acquired, error in [(None, None), (1, RuntimeError("unavailable"))]:
            with self.subTest(acquired=acquired, error=error):
                self.conn.acquired, self.conn.error = acquired, error
                with self.assertRaises(leases.RetrievalLeaseLost):
                    self.lease().acquire()
                self.assertTrue(self.conn.invalidated)

    def test_lost_ownership_stops_capture_before_disconnecting_and_blocks_new_capture(self):
        guard = self.lease().acquire()
        process = Mock(pid=99999)
        process.poll.return_value = None
        guard.processes.add(process)
        def kill(pid, sig):
            self.conn.events.append("kill")
            process.poll.return_value = -9
        with patch.object(leases.os, "killpg", side_effect=kill):
            self.conn.lost.set()
            self.assertTrue(self.conn.closed.wait(1))
        self.assertLess(self.conn.events.index("kill"), self.conn.events.index("disconnect"))
        with self.assertRaises(leases.RetrievalLeaseLost), patch.object(leases.subprocess, "Popen") as spawn:
            leases.run_capture(["ffmpeg"], timeout=1)
        spawn.assert_not_called()

    def test_database_restart_or_network_failure_stops_existing_capture(self):
        guard = self.lease().acquire()
        process = Mock(pid=99999)
        process.poll.return_value = None
        guard.processes.add(process)
        with patch.object(leases.os, "killpg", side_effect=lambda *_: process.poll.configure_mock(return_value=-9)) as kill:
            self.conn.error = ConnectionError("connection lost")
            self.assertTrue(self.conn.closed.wait(1))
        kill.assert_called_once_with(99999, signal.SIGKILL)
        self.assertTrue(guard.failed.is_set())

    def test_shutdown_stops_capture_and_watchdog_thread(self):
        guard = self.lease().acquire()
        process = Mock(pid=99999)
        process.poll.return_value = None
        guard.processes.add(process)
        with patch.object(leases.os, "killpg", side_effect=lambda *_: process.poll.configure_mock(return_value=-9)) as kill:
            guard.close()
        kill.assert_called_once()
        self.assertFalse(guard.thread.is_alive())
        self.assertIsNone(leases._current.get())

    def test_capture_requires_guard_and_uses_parent_death_launcher(self):
        with self.assertRaises(leases.RetrievalLeaseLost):
            leases.run_capture(["ffmpeg"], timeout=1)
        self.lease().acquire()
        process = Mock(pid=99999, returncode=0)
        process.communicate.return_value = ("out", "err")
        process.poll.return_value = 0
        with patch.object(leases.subprocess, "Popen", return_value=process) as spawn:
            result = leases.run_capture(["ffmpeg", "-version"], timeout=2)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(spawn.call_args.args[0], [sys.executable, "-m", "app.workers.run_guarded_capture", str(os.getpid()), "ffmpeg", "-version"])
        self.assertTrue(spawn.call_args.kwargs["start_new_session"])

    def test_capture_timeout_kills_process_group_before_raising(self):
        self.lease().acquire()
        process = Mock(pid=99999)
        process.poll.return_value = None
        process.communicate.side_effect = [subprocess.TimeoutExpired("capture", 1), ("partial", "timeout")]
        with patch.object(leases.subprocess, "Popen", return_value=process), \
             patch.object(leases.os, "killpg", side_effect=lambda *_: process.poll.configure_mock(return_value=-9)) as kill:
            with self.assertRaises(subprocess.TimeoutExpired):
                leases.run_capture(["ffmpeg"], timeout=1)
        kill.assert_called_once()

    def test_real_local_child_executes_under_guard_without_nvr_or_database(self):
        self.lease().acquire()
        result = leases.run_capture([sys.executable, "-c", "print('guarded child ok')"], timeout=5)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "guarded child ok")

    def test_interruption_during_capture_does_not_leave_an_orphan(self):
        self.lease().acquire()
        process = Mock(pid=99999)
        process.poll.return_value = None
        process.communicate.side_effect = SystemExit()
        with patch.object(leases.subprocess, "Popen", return_value=process), \
             patch.object(leases.os, "killpg", side_effect=lambda *_: process.poll.configure_mock(return_value=-9)) as kill:
            with self.assertRaises(SystemExit):
                leases.run_capture(["ffmpeg"], timeout=1)
        kill.assert_called_once()

    def test_hung_non_capture_work_cannot_keep_lock_alive_forever(self):
        guard = self.lease()
        guard.max_hold_seconds = 0.025
        guard.acquire()
        self.assertTrue(self.conn.closed.wait(1))
        self.assertTrue(guard.failed.is_set())

    def test_shutdown_during_acquisition_stops_watchdog(self):
        guard = self.lease()
        with patch.object(guard.ready, "wait", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                guard.acquire()
        self.assertFalse(guard.thread.is_alive())

    def test_linux_launcher_checks_parent_death_race_before_exec(self):
        for parent, expected_exec in [(123, True), (1, False)]:
            with self.subTest(parent=parent), patch.object(launcher.sys, "argv", ["launcher", "123", "ffmpeg", "-version"]), \
                 patch.object(launcher.sys, "platform", "linux"), patch.object(launcher.os, "getppid", return_value=parent), \
                 patch.object(launcher.ctypes, "CDLL") as libc, patch.object(launcher.os, "execvp") as execute:
                libc.return_value.prctl.return_value = 0
                launcher.main()
                libc.return_value.prctl.assert_called_once_with(1, signal.SIGKILL, 0, 0, 0)
                self.assertEqual(execute.called, expected_exec)

    def test_linux_launcher_cannot_start_capture_if_parent_death_protection_fails(self):
        with patch.object(launcher.sys, "argv", ["launcher", "123", "ffmpeg"]), \
             patch.object(launcher.sys, "platform", "linux"), patch.object(launcher.ctypes, "CDLL") as libc, \
             patch.object(launcher.os, "execvp") as execute:
            libc.return_value.prctl.return_value = -1
            self.assertEqual(launcher.main(), 1)
        execute.assert_not_called()
