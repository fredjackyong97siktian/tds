from contextlib import contextmanager
from io import BytesIO
import json
import hashlib
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from app import storage
from app.services import session_archive as archive


class MemorySpaces:
    def __init__(self):
        self.objects = {}
        self.uploads = 0
        self.corrupt = False

    def upload_file(self, path, bucket, key, ExtraArgs):
        assert ExtraArgs["ACL"] == "private"
        self.uploads += 1
        self.objects[key] = Path(path).read_bytes()

    def get_object(self, *, Bucket, Key):
        raw = self.objects[Key]
        return {"Body": BytesIO(b"corrupt" if self.corrupt else raw)}

    def download_file(self, bucket, key, path):
        Path(path).write_bytes(b"corrupt" if self.corrupt else self.objects[key])


class SessionArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.settings = patch.object(archive.settings, "video_storage_dir", self.root)
        self.settings.start()
        self.addCleanup(self.settings.stop)
        self.client = MemorySpaces()
        client_patch = patch.object(archive.spaces, "_spaces_client", return_value=self.client)
        client_patch.start()
        self.addCleanup(client_patch.stop)
        self.path = self.root / "locations/location_2/session_5/detection_analysis/run_7/frame_01.jpg"
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"exact-evidence")

    def test_upload_verify_delete_and_restore_exact_bytes_at_original_path(self):
        size = archive.archive_file(self.path)
        self.assertEqual(size, 14)
        self.assertFalse(self.path.exists())
        receipt = archive.receipt_for(self.path)
        self.assertIn("location_2/session_5/archive/", receipt["object_key"])
        self.assertTrue(archive.available(self.path))
        self.assertEqual(storage.resolve_private_path(str(self.path)).read_bytes(), b"exact-evidence")
        # A rehydrated copy can be evicted again without another upload.
        archive.archive_file(self.path)
        self.assertEqual(self.client.uploads, 1)

    def test_corrupt_upload_keeps_local_file_without_receipt(self):
        self.client.corrupt = True
        with self.assertRaises(ValueError):
            archive.archive_file(self.path)
        self.assertEqual(self.path.read_bytes(), b"exact-evidence")
        self.assertIsNone(archive.receipt_for(self.path))

    def test_failed_upload_or_receipt_write_keeps_local_copy(self):
        for target in ("upload_file", "receipt"):
            with self.subTest(target=target):
                context = (patch.object(self.client, "upload_file", side_effect=OSError("offline"))
                           if target == "upload_file" else patch.object(archive, "_write_receipt", side_effect=OSError("disk full")))
                with context, self.assertRaises(OSError):
                    archive.archive_file(self.path)
                self.assertTrue(self.path.exists())

    def test_corrupt_restore_never_publishes_bad_local_copy(self):
        archive.archive_file(self.path)
        self.client.corrupt = True
        with self.assertRaises(ValueError):
            archive.restore(self.path)
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.path.parent.glob(".restore-*")), [])

    def test_state_logs_and_unknown_owners_are_never_deleted(self):
        state = self.path.parent / "active_gallery_state.pkl"
        state.write_bytes(b"state")
        self.assertEqual(archive.archive_file(state), 0)
        self.assertTrue(state.exists())
        for path in (self.root / "external.jpg", self.root / "locations/location_2/trigger_5/frame.jpg"):
            with self.assertRaises(ValueError):
                archive.archive_file(path)
        link = self.path.parent / "link.jpg"
        link.symlink_to(self.path)
        with self.assertRaises(ValueError):
            archive.archive_file(link)

    def test_tampered_receipt_cannot_fetch_another_object(self):
        archive.archive_file(self.path)
        receipt_path = archive._receipt_path(self.path)
        receipt = json.loads(receipt_path.read_text())
        receipt["object_key"] = "another/session/private.jpg"
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaises(ValueError):
            archive.restore(self.path)

    def test_changed_file_is_kept(self):
        original = self.client.get_object
        def change(**kwargs):
            self.path.write_bytes(b"new contents while uploading")
            return original(**kwargs)
        with patch.object(self.client, "get_object", side_effect=change), self.assertRaises(RuntimeError):
            archive.archive_file(self.path)
        self.assertTrue(self.path.exists())

    def batch(self, status="not_detected", analysis=None, active=0, **kwargs):
        @contextmanager
        def lock(*args):
            yield True
        db = Mock()
        db.execute.return_value.mappings.return_value.first.return_value = {
            "location_id": 2, "status": status, "result_summary": {"detection_analysis": analysis or {}}}
        db.execute.return_value.scalar.return_value = active
        with patch("app.services.detection_analysis.session_lock", lock), \
             patch.object(archive.spaces, "is_spaces_configured", return_value=True), \
             patch.object(archive.time, "time", return_value=time.time() + 7200):
            return archive.run_archive(db, **kwargs)

    def test_batch_skips_active_sessions_and_supports_dry_run(self):
        for kwargs in ({"status": "pending"}, {"analysis": {"status": "queued"}}, {"active": 1}):
            self.assertEqual(self.batch(**kwargs)["files"], 0)
            self.assertTrue(self.path.exists())
        self.assertEqual(self.batch(dry_run=True)["files"], 1)
        self.assertTrue(self.path.exists())
        self.assertEqual(self.batch()["bytes_freed"], 14)
        self.assertFalse(self.path.exists())

    def test_theft_sessions_are_archived_without_deleting_remote_evidence(self):
        self.assertEqual(self.batch(status="detected")["files"], 1)
        self.assertTrue(self.client.objects)
        self.assertFalse(self.path.exists())

    def test_batch_respects_file_budget(self):
        self.assertEqual(self.batch(max_files=0)["files"], 0)
        self.assertTrue(self.path.exists())

    def test_detection_frames_remain_available_and_checksum_validated(self):
        from app.services import detection_frames
        archive.archive_file(self.path)
        payload = {"frame_snapshot_version": 1, "frames": [{"index": 1, "role": "entry",
            "sha256": hashlib.sha256(b"exact-evidence").hexdigest()}]}
        with patch.object(detection_frames, "_run", return_value=({"location_id": 2}, 7, payload)):
            result = detection_frames.list_frames(Mock(), 5, 7)
            self.assertTrue(result["frames"][0]["available"])
            self.assertFalse(self.path.exists(), "Listing must not download the archive")
            self.assertEqual(detection_frames.image_path(Mock(), 5, 7, 1).read_bytes(), b"exact-evidence")

    def test_gallery_and_video_use_private_signed_redirect_without_restoring(self):
        from app.routers import vector, videos
        archive.archive_file(self.path)
        with patch.object(archive.spaces, "generate_presigned_download_url", return_value="https://example.test/signed"), \
             patch.object(vector.vector_repositories, "get_customer_gallery_record", return_value={"metadata": {"image_path": str(self.path)}}), \
             patch.object(videos.repositories, "get_video_asset", return_value={"file_path": str(self.path)}):
            for response in (vector.get_customer_gallery_image(1, db=Mock()), videos.get_video_asset_content(1, db=Mock())):
                self.assertEqual(response.status_code, 307)
                self.assertEqual(response.headers["location"], "https://example.test/signed")
        self.assertFalse(self.path.exists())

    def test_retention_expiration_returns_missing_instead_of_restoring_guessed_data(self):
        from botocore.exceptions import ClientError
        archive.archive_file(self.path)
        with patch.object(self.client, "download_file", side_effect=ClientError({"Error": {"Code": "404"}}, "HeadObject")):
            self.assertEqual(archive.restore(self.path), self.path.resolve())
        self.assertFalse(archive.available(self.path))

    def test_remote_theft_evidence_keeps_the_existing_retention_owner(self):
        from app.services import media_retention
        archive.archive_file(self.path)
        key = archive.receipt_for(self.path)["object_key"]
        self.assertTrue(media_retention._owner_protected(key, {5}, set()))

    def test_legacy_nested_session_directories_can_be_archived_and_restored(self):
        path = self.root / "locations/location_2/sessions/session_5/raw/video.mp4"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"legacy")
        archive.archive_file(path)
        self.assertIn("/session_5/archive/source/", archive.receipt_for(path)["object_key"])
        self.assertEqual(archive.restore(path).read_bytes(), b"legacy")

    def test_source_video_url_for_archived_local_reference_is_signed(self):
        from app.services import workflow_service
        archive.archive_file(self.path)
        with patch.object(archive.spaces, "generate_presigned_download_url", return_value="https://example.test/private"):
            self.assertEqual(workflow_service.resolve_source_video_url(str(self.path)), "https://example.test/private")

    def test_restart_after_receipt_saved_reuses_the_verified_object(self):
        original = Path.unlink
        def interrupt(path, *args, **kwargs):
            if path == self.path.resolve():
                raise OSError("interrupted before local unlink")
            return original(path, *args, **kwargs)
        with patch.object(Path, "unlink", interrupt), self.assertRaises(OSError):
            archive.archive_file(self.path)
        self.assertTrue(self.path.exists())
        self.assertIsNotNone(archive.receipt_for(self.path))
        archive.archive_file(self.path)
        self.assertEqual(self.client.uploads, 1)
        self.assertFalse(self.path.exists())
