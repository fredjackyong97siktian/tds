import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

from app.services import workflow_service as workflow


class RetrievalLockTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.conn = Mock()

    def test_acquisition_uses_guarded_connection_and_bounded_total_lifetime(self):
        with patch.object(workflow.retrieval_lease, "acquire", return_value=self.conn) as acquire:
            self.assertIs(workflow._acquire_retrieval_ffmpeg_lock(wait_seconds=180), self.conn)
        acquire.assert_called_once_with(wait_seconds=180,
            max_hold_seconds=max(60, workflow.settings.retrieval_stale_seconds))

    def test_release_uses_same_connection_and_closes_it_even_on_error(self):
        self.conn.execute.side_effect = RuntimeError("database unavailable")
        with self.assertRaises(RuntimeError):
            workflow._release_retrieval_ffmpeg_lock(self.conn)
        self.assertIn("release_lock", str(self.conn.execute.call_args.args[0]))
        self.conn.invalidate.assert_called_once()
        self.conn.close.assert_called_once()

    def test_frame_worker_cannot_bypass_the_shared_slot(self):
        with patch.object(workflow, "_acquire_retrieval_ffmpeg_lock", return_value=None) as acquire, \
             patch.object(workflow, "_run_trigger_frame_asset_retrieval_job") as run:
            with self.assertRaisesRegex(workflow.RetrievalSlotBusy, "exclusive ffmpeg/NVR"):
                workflow.start_trigger_frame_asset_retrieval_job(Mock())
        run.assert_not_called()
        acquire.assert_called_once_with(wait_seconds=0)

    def test_frame_worker_releases_slot_even_if_retrieval_fails(self):
        job, lock = Mock(), Mock()
        with patch.object(workflow, "_acquire_retrieval_ffmpeg_lock", return_value=lock), \
             patch.object(workflow, "_release_retrieval_ffmpeg_lock") as release, \
             patch.object(workflow, "_run_trigger_frame_asset_retrieval_job", side_effect=RuntimeError("capture failed")) as run:
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                workflow.start_trigger_frame_asset_retrieval_job(job)
        run.assert_called_once_with(job)
        release.assert_called_once_with(lock)

    def test_video_worker_cannot_bypass_the_shared_slot(self):
        with patch.object(workflow, "_acquire_retrieval_ffmpeg_lock", return_value=None) as acquire, \
             patch.object(workflow, "_run_video_retrieval_job") as run:
            with self.assertRaisesRegex(workflow.RetrievalSlotBusy, "exclusive ffmpeg/NVR"):
                workflow.start_video_retrieval_job(Mock())
        run.assert_not_called()
        acquire.assert_called_once_with(wait_seconds=0)

    def test_owner_lookup_is_read_only_and_returns_connection_id(self):
        db = Mock()
        for owner in [None, 123]:
            db.execute.return_value.mappings.return_value.first.return_value = {"owner_connection_id": owner}
            self.assertEqual(workflow._retrieval_ffmpeg_lock_owner(db), owner)
        self.assertIn("is_used_lock", str(db.execute.call_args.args[0]))
        db.commit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
