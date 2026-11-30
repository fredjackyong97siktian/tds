# Completed Session Media Archive

The `theft-session-archive-worker` service frees local disk without expiring
session evidence. It uses the existing Spaces settings and shared media volume.
No database migration or paid AI request is needed.

## What Moves

- Images and videos inside `locations/location_<id>/session_<id>/`.
- The legacy `locations/location_<id>/sessions/session_<id>/` layout is supported.
- Detected theft cases are included: their evidence remains in Spaces.
- Small local JSON archive receipts record the exact object key, size and SHA-256.
- Gallery state (`.pkl`), logs, JSON manifests and other non-media files remain
  local. This is not a recursive deletion of session directories.
- Trigger directories and `tmp_video` are not part of this archive worker.
  Successfully uploaded temporary videos have their own immediate cleanup.

Only sessions in `detected`, `not_detected`, `need_review`, `issue`, `whitelisted`
or `closed` qualify. Queued/running detection, active Script Runs, symlinks and
files modified within the last hour are skipped. The worker takes the same
per-session lock as Detection Analysis and its retry action.

## Safety And Access

Each file is uploaded privately under the location/session prefix, with its
SHA-256 in the key. The uploaded bytes are read back and hashed. Only after
verification and a durable local archive receipt is the original removed.
Changed files or upload/verification/receipt-write failures keep the local copy.
Completed files can resume independently after restart; no whole-session success
flag is needed. Existing database file paths remain valid logical references.

Gallery and video API requests redirect to short-lived signed Spaces URLs.
Exact Detection Analysis frames and local analysis readers restore a verified
cache copy when needed, without resampling or another AI request. Restored media
can be evicted again by the archive worker after the one-hour quiet period.
Do not delete the small archive receipts: they are the mapping for old local
paths. Back them up together with the database and retained session state.

The existing monthly retention cleaner still owns expiry of non-theft evidence.
Archive object keys preserve the session owner so theft protection still applies.
Archiving itself never deletes objects from Spaces. Files expired by retention
are not regenerated. Sessions still processing may continue using local storage.

## Deployment

Deploy the new API and workers together: the new API knows how to read archive
receipts. Do not start this archive worker against an old API image.

Preview an eligible batch without uploading or deleting:

```bash
docker compose build
docker compose run --rm --no-deps theft-session-archive-worker python -m app.workers.session_archive_worker --dry-run
```

Start the updated services together:

```bash
docker compose up -d
docker compose logs --tail=100 -f theft-session-archive-worker
```

One archive batch runs every five minutes, with a budget of 200 files or 1 GiB
(checked between files; a single file can exceed the byte budget). Existing
completed-session media is processed automatically, gradually, not in one web
request. Logs report `files`, `bytes_freed`, and `errors` for each batch.
Checksum read-back consumes storage/network I/O; the initial backlog may take
multiple batches. No live server cleanup is performed merely by changing code.

Stop this service to pause archiving. Do not roll back the archive-aware API
after files have been offloaded without restoring their local copies first.
