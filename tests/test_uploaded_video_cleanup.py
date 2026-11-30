from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from app.services import workflow_service as workflow


class UploadedVideoCleanupTests(unittest.TestCase):
    def test_only_temporary_files_are_removed(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(workflow.settings, "video_storage_dir", Path(directory)):
            root = Path(directory)
            temporary = root / "tmp_video" / "locations" / "clip.mp4"
            temporary.parent.mkdir(parents=True)
            temporary.touch()
            retained = root / "locations" / "session_1" / "clip.mp4"
            retained.parent.mkdir(parents=True)
            retained.touch()
            link = temporary.parent / "link.mp4"
            link.symlink_to(retained)
            workflow._remove_uploaded_temp_video(link)
            workflow._remove_uploaded_temp_video(retained)
            workflow._remove_uploaded_temp_video(temporary)
            workflow._remove_uploaded_temp_video(temporary)
            self.assertFalse(temporary.exists())
            self.assertTrue(retained.exists())
            self.assertTrue(link.is_symlink())

    def run_retrieval(self, directory, *, upload_error=False, save_error=False, capture_returncode=0):
        path = Path(directory) / "tmp_video" / "locations" / "clip.mp4"
        path.parent.mkdir(parents=True)
        path.touch()
        with ExitStack() as stack:
            stack.enter_context(patch.object(workflow.settings, "video_storage_dir", Path(directory)))
            stack.enter_context(patch.object(workflow, "TransactionalSessionLocal", return_value=Mock()))
            stack.enter_context(patch.object(workflow.repositories, "get_video_asset", return_value={"id": 1, "section": "entrance"}))
            stack.enter_context(patch.object(workflow.repositories, "create_script_run_started", return_value=2))
            stack.enter_context(patch.object(workflow, "_build_retrieval_command", return_value=["ffmpeg"]))
            stack.enter_context(patch.object(workflow.retrieval_lease, "run_capture", return_value=Mock(returncode=capture_returncode, stdout="", stderr="")))
            stack.enter_context(patch.object(workflow, "_build_source_video_upload_target", return_value={"object_key": "source/clip.mp4", "video_url": "https://example.test/clip.mp4"}))
            upload = stack.enter_context(patch.object(workflow, "upload_private_file", return_value={}, side_effect=RuntimeError("upload failed") if upload_error else None))
            def save(db, asset_id, payload):
                self.assertTrue(path.exists(), "Must save the remote reference before deleting")
                if save_error and str(payload["file_path"]).startswith("spaces://"):
                    raise RuntimeError("database failed")
            stack.enter_context(patch.object(workflow.repositories, "update_video_asset", side_effect=save))
            stack.enter_context(patch.object(workflow.repositories, "finish_script_run"))
            workflow._run_video_retrieval_job(video_asset_id=1, session_id=None, trigger_id=1,
                location_id=2, section="entrance", start_time=datetime(2026, 11, 30),
                end_time=datetime(2026, 11, 30, 0, 1), delayed_seconds=0,
                adjusted_start_time=datetime(2026, 11, 30), adjusted_end_time=datetime(2026, 11, 30, 0, 1),
                output_path=str(path), rtsp_url="test", dahua_host="test", dahua_username="test", rtsp_port=554)
            if capture_returncode:
                upload.assert_not_called()
        return path.exists()

    def test_success_deletes_only_after_database_save(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(self.run_retrieval(directory))

    def test_cleanup_permission_failure_does_not_fail_the_upload(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(workflow.settings, "video_storage_dir", Path(directory)), \
             patch.object(Path, "unlink", side_effect=PermissionError("not writable")), \
             self.assertLogs(workflow.logger, level="WARNING"):
            workflow._remove_uploaded_temp_video(Path(directory) / "tmp_video" / "clip.mp4")

    def test_upload_database_and_capture_failures_keep_local_copy(self):
        for kwargs in ({"upload_error": True}, {"save_error": True}, {"capture_returncode": 1}):
            with self.subTest(**kwargs), tempfile.TemporaryDirectory() as directory:
                self.assertTrue(self.run_retrieval(directory, **kwargs))

    def test_runner_source_upload_cleans_up_after_save(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            path = Path(directory) / "tmp_video" / "clip.mp4"
            path.parent.mkdir()
            path.touch()
            stack.enter_context(patch.object(workflow.settings, "video_storage_dir", Path(directory)))
            stack.enter_context(patch.object(workflow, "_build_source_video_upload_target", return_value={"object_key": "source/clip.mp4", "video_url": "https://example.test/clip.mp4"}))
            stack.enter_context(patch.object(workflow, "upload_private_file", return_value={}))
            update = stack.enter_context(patch.object(workflow.repositories, "update_video_asset", side_effect=lambda *args: self.assertTrue(path.exists())))
            stack.enter_context(patch.object(workflow.repositories, "get_video_asset", return_value={"file_path": "spaces://source/clip.mp4"}))
            workflow._ensure_source_video_ready_for_runner(Mock(), video_asset_row={"id": 1, "file_path": str(path)}, location_id=2, session_id=None, trigger_id=1)
            update.assert_called_once()
            self.assertFalse(path.exists())
