"""Verified, restartable offloading of completed-session media to Spaces.

Small local receipts preserve existing paths. State, logs and manifests stay local.
"""
from contextlib import contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import time

from sqlalchemy import text

from .. import repositories, spaces
from ..config import settings
from ..storage import build_spaces_object_key, guess_media_type

logger = logging.getLogger(__name__)
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".mp4", ".mov", ".mkv", ".avi", ".webm"}
TERMINAL = {"detected", "not_detected", "need_review", "issue", "whitelisted", "closed"}
MIN_AGE_SECONDS = 3600
MAX_FILES = 200
MAX_BYTES = 1024 * 1024 * 1024
RECEIPT_SUFFIX = ".spaces-archive.json"


def _owned_path(value):
    root = Path(settings.video_storage_dir).resolve() / "locations"
    path = Path(value)
    if path.is_symlink():
        raise ValueError("Cannot archive a symlink")
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError("Archive path is outside session storage")
    parts = path.relative_to(root).parts
    if len(parts) > 2 and parts[1] == "sessions":
        parts = (parts[0], *parts[2:])
    if len(parts) < 3 or not re.fullmatch(r"location_\d+", parts[0]) or not re.fullmatch(r"session_\d+", parts[1]):
        raise ValueError("Archive path is not a session file")
    return path, int(parts[0][9:]), int(parts[1][8:])


def _receipt_path(path):
    return path.with_name(path.name + RECEIPT_SUFFIX)


@contextmanager
def _file_lock(path):
    # Shared volume lock coordinates API hydration and the archive worker.
    import fcntl
    lock_root = Path(settings.video_storage_dir) / ".archive-locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    _, location_id, session_id = _owned_path(path)
    name = f"location_{location_id}_session_{session_id}"
    with (lock_root / name).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _key(path, digest):
    relative = path.relative_to(Path(settings.video_storage_dir).resolve() / "locations")
    parts = relative.parts
    if len(parts) > 2 and parts[1] == "sessions":
        parts = (parts[0], *parts[2:])
    # Preserve session ownership for the existing theft-aware retention cleaner.
    kind = "source" if path.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".webm"} else "media"
    return build_spaces_object_key(*parts[:2], "archive", kind, digest, *parts[2:])


def receipt_for(value):
    path, _, _ = _owned_path(value)
    receipt_path = _receipt_path(path)
    if not receipt_path.is_file() or receipt_path.is_symlink():
        return None
    receipt = json.loads(receipt_path.read_text())
    digest = receipt.get("sha256", "")
    if (receipt.get("version") != 1 or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or receipt.get("object_key") != _key(path, digest)
            or not isinstance(receipt.get("size"), int) or receipt["size"] <= 0):
        raise ValueError("Invalid session archive receipt")
    return receipt


def _digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_remote(client, key, size, digest):
    response = client.get_object(Bucket=settings.spaces_bucket, Key=key)
    body = response["Body"]
    actual, count = hashlib.sha256(), 0
    try:
        for chunk in iter(lambda: body.read(1024 * 1024), b""):
            count += len(chunk)
            if count > size:
                raise ValueError("Archived object size mismatch")
            actual.update(chunk)
    finally:
        body.close()
    if count != size or actual.hexdigest() != digest:
        raise ValueError("Archived object checksum mismatch")


def _write_receipt(path, receipt):
    target = _receipt_path(path)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".archive-")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(receipt, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        Path(temporary).unlink(missing_ok=True)


def archive_file(value, *, client=None):
    path, _, _ = _owned_path(value)
    if path.suffix.lower() not in SUFFIXES:
        return 0
    with _file_lock(path):
        if not path.is_file() or path.stat().st_size == 0:
            return 0
        before = path.stat()
        digest = _digest_file(path)
        existing = receipt_for(path)
        key = _key(path, digest)
        client = client or spaces._spaces_client()
        if not existing or existing["sha256"] != digest or existing["size"] != before.st_size:
            # Always private even if other application uploads use a public ACL.
            client.upload_file(str(path), settings.spaces_bucket, key,
                ExtraArgs={"ACL": "private", "ContentType": guess_media_type(str(path))})
        # Read back the bytes, not just metadata/ETag (multipart ETags are not hashes).
        _verify_remote(client, key, before.st_size, digest)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise RuntimeError("Session file changed during archive; keeping local copy")
        _write_receipt(path, {"version": 1, "object_key": key, "size": before.st_size,
                              "sha256": digest, "archived_at": time.time()})
        path.unlink()
        return before.st_size


def available(value):
    path = Path(value)
    return path.is_file() or receipt_for(path) is not None


def restore(value):
    """Restore a verified cache copy to the same private path for existing readers."""
    path, _, _ = _owned_path(value)
    if path.is_file():
        return path
    with _file_lock(path):
        if path.is_file():
            return path
        receipt = receipt_for(path)
        if not receipt:
            return path
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".restore-")
        os.close(fd)
        try:
            from botocore.exceptions import ClientError
            try:
                spaces._spaces_client().download_file(settings.spaces_bucket, receipt["object_key"], temporary)
            except ClientError as exc:
                if str(exc.response.get("Error", {}).get("Code")) in {"404", "NoSuchKey", "NotFound"}:
                    # The retention cleaner may have expired non-theft media.
                    _receipt_path(path).unlink(missing_ok=True)
                    return path
                raise
            candidate = Path(temporary)
            if candidate.stat().st_size != receipt["size"] or _digest_file(candidate) != receipt["sha256"]:
                raise ValueError("Restored session file failed verification")
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return path


def archived_url(value):
    receipt = receipt_for(value)
    return spaces.generate_presigned_download_url(receipt["object_key"]) if receipt else None


def restore_if_archived(value):
    """Leave remote URLs and non-session paths alone for legacy image readers."""
    path = Path(value)
    if path.exists():
        return path
    try:
        _owned_path(path)
    except ValueError:
        return path
    return restore(path)


def run_archive(db, *, dry_run=False, max_files=MAX_FILES, max_bytes=MAX_BYTES):
    if not spaces.is_spaces_configured():
        raise RuntimeError("Session archiving requires DigitalOcean Spaces")
    root = Path(settings.video_storage_dir).resolve() / "locations"
    stats = {"files": 0, "bytes_freed": 0, "errors": 0, "dry_run": dry_run}
    from .detection_analysis import session_lock
    directories = sorted([*root.glob("location_*/session_*"), *root.glob("location_*/sessions/session_*")])
    for directory in directories:
        if directory.is_symlink() or not directory.is_dir():
            continue
        try:
            _, location_id, session_id = _owned_path(directory / "placeholder")
            with session_lock(db, session_id) as acquired:
                if not acquired:
                    continue
                db.rollback()  # Refresh a repeatable-read snapshot after acquiring the lock.
                row = db.execute(text(f"select location_id,status,result_summary from {repositories._table('session')} where id=:id"),
                                 {"id": session_id}).mappings().first()
                if not row or int(row["location_id"]) != location_id or row["status"] not in TERMINAL:
                    continue
                summary = row.get("result_summary") or {}
                if isinstance(summary, str):
                    summary = json.loads(summary)
                if (summary.get("detection_analysis") or {}).get("status") in {"queued", "running"}:
                    continue
                active = db.execute(text(f"select count(*) from {repositories._table('script_run')} where session_id=:id and status in ('running','pending','queued')"),
                                    {"id": session_id}).scalar()
                if active:
                    continue
                for path in directory.rglob("*"):
                    if path.is_symlink() or path.suffix.lower() not in SUFFIXES or not path.is_file():
                        continue
                    if time.time() - path.stat().st_mtime < MIN_AGE_SECONDS:
                        continue
                    if stats["files"] >= max_files or stats["bytes_freed"] >= max_bytes:
                        return stats
                    try:
                        size = path.stat().st_size if dry_run else archive_file(path)
                        stats["files"] += 1
                        stats["bytes_freed"] += size
                    except Exception:
                        stats["errors"] += 1
                        logger.exception("Session archive kept local file path=%s", path)
        except Exception:
            db.rollback()
            stats["errors"] += 1
            logger.exception("Could not archive session directory=%s", directory)
    return stats
