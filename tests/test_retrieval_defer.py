from contextlib import ExitStack
import unittest
from unittest.mock import Mock, patch

from app import repositories
from app.workers import run_retrieval_job as runner


class RetrievalDeferralTests(unittest.TestCase):
    def test_deferral_returns_only_claimed_frame_to_queue_and_refunds_attempt(self):
        db = Mock()
        repositories.defer_retrieval_for_busy_slot(db, kind="frame", asset_id=11345)
        sql, params = db.execute.call_args.args
        self.assertIn("status = 'not_retrieved'", str(sql))
        self.assertIn("retry_count = greatest(retry_count - 1, 0)", str(sql))
        self.assertIn("status = 'retrieving'", str(sql))
        self.assertEqual(params, {"asset_id": 11345})
        db.commit.assert_called_once()

    def test_video_deferral_does_not_change_completed_rows(self):
        db = Mock()
        repositories.defer_retrieval_for_busy_slot(db, kind="video", asset_id=42)
        self.assertIn("status = 'retrieving'", str(db.execute.call_args.args[0]))
        self.assertNotIn("retry_count", str(db.execute.call_args.args[0]))

    def test_invalid_kind_never_updates_database(self):
        db = Mock()
        with self.assertRaises(ValueError):
            repositories.defer_retrieval_for_busy_slot(db, kind="other", asset_id=1)
        db.execute.assert_not_called()

    def test_subprocess_handles_contention_without_crashing_or_recording_failure(self):
        for kind in ["frame", "video"]:
            with self.subTest(kind=kind), ExitStack() as stack:
                db = Mock()
                stack.enter_context(patch.object(runner.sys, "argv", ["run_retrieval_job", kind, "11345"]))
                stack.enter_context(patch.object(runner, "TransactionalSessionLocal", return_value=db))
                stack.enter_context(patch.object(runner.workflow_service, "build_retrieval_job_from_trigger_frame_asset", return_value=Mock()))
                stack.enter_context(patch.object(runner.workflow_service, "build_retrieval_job_from_video_asset", return_value=Mock()))
                method = "start_trigger_frame_asset_retrieval_job" if kind == "frame" else "start_video_retrieval_job"
                stack.enter_context(patch.object(runner.workflow_service, method, side_effect=runner.workflow_service.RetrievalSlotBusy("Busy")))
                defer = stack.enter_context(patch.object(runner.repositories, "defer_retrieval_for_busy_slot"))
                create = stack.enter_context(patch.object(runner.repositories, "create_script_run"))
                self.assertEqual(runner.main(), runner.DEFERRED_EXIT_CODE)
                defer.assert_called_once_with(db, kind=kind, asset_id=11345)
                create.assert_not_called()
                db.rollback.assert_called_once()
                db.close.assert_called_once()

    def test_shutdown_interrupts_job_and_records_bounded_recovery(self):
        with patch.object(runner.sys, "argv", ["runner", "frame", "11345"]), \
             patch.object(runner, "TransactionalSessionLocal", return_value=Mock()) as session, \
             patch.object(runner.workflow_service, "build_retrieval_job_from_trigger_frame_asset", return_value=Mock()), \
             patch.object(runner.workflow_service, "start_trigger_frame_asset_retrieval_job", side_effect=runner.RetrievalShutdown()), \
             patch.object(runner.repositories, "requeue_interrupted_retrieval") as recover:
            self.assertEqual(runner.main(), runner.DEFERRED_EXIT_CODE)
        recover.assert_called_once_with(session.return_value, kind="frame", asset_id=11345)

    def test_interrupted_capture_preserves_retry_budget_and_marks_its_run(self):
        db = Mock()
        repositories.requeue_interrupted_retrieval(db, kind="frame", asset_id=11345)
        sql = str(db.execute.call_args_list[0].args[0])
        self.assertIn("retry_count >= :max_attempts", sql)
        self.assertNotIn("retry_count - 1", sql)
        self.assertIn("status = 'retrieving'", sql)
        run_sql, params = db.execute.call_args_list[1].args
        self.assertIn("status = 'running'", str(run_sql))
        self.assertEqual(params["asset_path"], "$.frame_asset_id")
