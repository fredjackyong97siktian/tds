# NVR Retrieval Shutdown and Crash Recovery

All NVR captures (queued frames/videos, payment kiosk probes, identifier
frames, and snapshot probes) share `tds_retrieval_ffmpeg`.

## Lock lifecycle

- Each owner uses a dedicated, non-pooled MySQL connection. Only its watchdog
  thread accesses that connection; ordinary application sessions are unchanged.
- The connection has a session-only `wait_timeout=1800` (30 minutes) and 3-second socket
  deadlines. Ownership is checked every 3 seconds while healthy.
- A host/process crash stops those heartbeats. MySQL can expire its abandoned
  session approximately 30 minutes after its last activity, releasing the lock
  even when the separate database server did not restart.
- A new owner renews ownership during a 12-second handover before starting a
  capture, allowing a previous owner's watchdog to detect a DB restart and
  terminate its capture.
- Loss of ownership, a failed heartbeat, or exceeding `retrieval_stale_seconds`
  (default 900 seconds total lock lifetime) stops registered capture process
  groups and prevents that task from launching further captures.
- Release closes the physical connection, rather than returning a lock-holding
  session to the application pool. No `KILL CONNECTION` privilege is needed.

Captures run through a small Linux launcher that sets parent-death SIGKILL
before executing ffmpeg. Killing a retrieval job therefore also stops its
capture. The launcher checks the parent PID again to cover a startup race.

## Normal shutdown

The retrieval worker handles SIGTERM/SIGINT, stops claiming jobs, requests
termination of existing job processes, and waits up to 20 seconds before
force-killing unresponsive jobs. Job SIGTERM handling stops capture/heartbeat,
closes the lock connection, and records interrupted retrievals for bounded retry.
Compose enables an init process and a 40-second stop grace period.

An already-busy slot leaves jobs queued, without consuming frame retry counts.
Interrupted *started* jobs still count toward the existing two-attempt limit;
exhausted frame assets remain `issue` for an explicit retry rather than looping
forever. A hard crash can leave rows `retrieving` until the existing stale-row
recovery runs (default 900 seconds); lock expiry is independent of row recovery.

## Deployment and limits

No migration or global MySQL timeout change is required. Rebuild/recreate the
API and all TDS workers together so no old capture path remains in service.
Container restart alone does not apply the code or new Compose settings.

Existing abandoned connections created by the old version do not gain the new
session timeout retroactively. After stopping old TDS processes, clear their
confirmed stale connection once if needed. The new code never blindly kills
another connection based on its age or a `Sleep` state.

This is cooperative lock/liveness protection, not an NVR-enforced fencing token.
Its handover bounds assume a running OS scheduler and the configured socket
deadlines. Arbitrarily suspended processes or uninterruptible kernel I/O cannot
be given a strict distributed no-overlap guarantee by a MySQL named lock alone.

Tests cover simulated DB disconnect/restart, ownership loss, lock contention,
capture timeout/interruption, watchdog exit, parent-death launcher failure/race,
and worker shutdown. A real remote MySQL/Ubuntu reboot must be verified after
deployment; local tests do not exercise that infrastructure.
