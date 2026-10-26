# Selective Grouping Reruns

The retry confirmation accepts `start_stage`:

- `adjacent` (default): rerun Adjacent, Direct, then Expand.
- `direct`: keep Adjacent output, rerun Direct, then Expand.
- `expand`: keep Adjacent/Direct output and rerun Expand only.

Manual selections execute Direct when included even if the diagnostic
`grouping_direct_enabled` flag is off. Normal scheduled runs retain that setting.
Expand still makes no API requests if there are no eligible candidates.

Stage checkpoints live in the existing grouping batch `result_payload` JSON.
They are saved after Adjacent and before Expand, including if a later stage
fails. No database migration is required. Retried stages get new Script Runs
and costs; saved earlier-stage calls are not charged again. Expand-only runs
have a no-API summary Script Run plus Expand's own Script Run, if needed.

Older batches can reuse a successful Adjacent Script Run with the same trigger
set. Successful legacy summaries with group source metadata can seed Expand
by removing only prior Expand groups. If a checkpoint is missing or the linked
trigger set changed, the API rejects that selection and requests an Adjacent
rerun instead. The preview exposes unavailable choices with a reason.

Confidence Results for the batch are regenerated using the final combined
groups, following the existing confidence/media/detection workflow. Existing
Script Run history is retained. Reusing a stage does not assert that its old
answer is correct; choose Adjacent to reassess all groups.

Deploy both the API/grouping worker and frontend to enable the selector.
