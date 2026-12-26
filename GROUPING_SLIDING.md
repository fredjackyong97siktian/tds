# Jev Shared-State Grouping

## Architecture

The default grouping architecture is now:

```text
existing trigger selection / retrieval gating / cached non-customer exclusions
  -> Batched Adjacent only (Slide and Expand paused)
  -> existing membership persistence -> existing Confidence Analysis worker
```

Pipeline Settings > Grouping Architecture stores one validated JSON document in
`app_setting.grouping_matching_settings`. All grouping stages use its Jev model,
independent of legacy grouping-provider, carry, presence and Detection Analysis
settings. There is no automatic fallback to MiMo or to forced matches.

`SLIDE_ENABLED` and `EXPAND_ENABLED` in `grouping_matching_settings.py` are
currently false. Paused stages are omitted from new runs, rerun options and API
estimates; legacy Expand also returns before planning or creating a Script Run.
Historical results are unchanged. The implementations/settings remain available
for re-enabling; new unresolved triggers remain available for later grouping.

Defaults: 36 images/request, six triggers, two-trigger Sliding overlap, 30-minute
Sliding batch span and maximum visit duration, two neighbours on either side for
Expand, 24-hour comparison cache. Existing Frames Retrieved Per Trigger still
controls retrieval (default six); no historical frames are fabricated. A single
comparison must fit the configured image budget; otherwise the run stops with an
explicit error rather than silently dropping frames.

## Stages

Adjacent retains its existing identity-entry -> next two non-identity triggers
within 30 minutes candidate rules and the original A/B/both/none question wording.
It packs independent questions over deduplicated shared image state. Responses
are applied chronologically using the existing no-consumed-trigger rule. Jev's
selected option is accepted without a confidence cutoff; a selected `both` is
never silently converted into a different single exit. Global maximum visit
duration is also enforced.

Sliding is temporarily disabled (`SLIDE_ENABLED = False` in
`grouping_matching_settings.py`); its implementation remains available for rollback.
When enabled, Sliding replaces Direct's free-form whole-chunk group generation. It considers
unresolved, partially grouped and unknown-coverage triggers, regardless of entry
signal, in overlapping windows. Image count, trigger count and first-to-last time
span are enforced simultaneously. Each chronological pair is asked independently;
the model selects match, partial_match, no_match or uncertain. No graph connected
component is turned into a group. Smaller/time-limited windows reduce overlap so
the planner always advances. A cached pair is not purchased again at an overlapping
window or in Expand.

Expand is temporarily paused. When re-enabled, it uses the original eligible timeline, not the compacted unresolved list.
Only triggers without an accepted group initiate checks against the previous two and next
two triggers, including already-grouped and identity-bearing triggers. Matching
always uses chronological entry-before-exit order. Pair durations and period end
remain hard limits. Overlapping reference neighbourhoods share request images and
questions; no first-candidate or final-candidate forced match is performed.
Already-grouped neighbours remain valid candidates for overlapping customer events,
but two already-grouped triggers never initiate a new comparison with each other.

Slide accepts Jev's selected `match` or `partial_match` without a probability or
confidence cutoff, including its shared-event decisions. `no_match`, `uncertain`,
and shared-event conflicts remain unresolved. Recorded probabilities are retained.
Expand also follows the selected answer without probability or confidence cutoffs,
including shared-event verification. The legacy `pair_min_probability` field is
retained for saved-settings compatibility only and is not applied. Partial matches must identify an actual
earlier entry and later exit of the same person, not mere similarity.

## Shared Events And Coverage

A new pair sharing a trigger with an established group gets a separate narrow Jev
question: distinct visit, same visit, conflict or uncertain. It must identify
different customer events at every shared trigger before a separate group is
added. A same-visit answer can append another exit only to the same single entry;
it does not merge chains. If context will not fit the request limits, the new
claim remains unresolved. Existing accepted groups are not silently overwritten.

Auxiliary coverage and customer-count API questions are disabled. Matching still
runs, including shared-event conflict verification, but no separate questions ask
whether a trigger is fully covered or count the party. New customer counts remain
unknown/zero, not a guessed one. Previously recorded counts are not erased.

Coverage is now derived locally: a trigger without membership is unresolved;
one with membership is coverage_unknown. It is never declared fully covered just
because it has a group. This conservative unknown keeps it eligible for later
stages of the same run without an extra API check. Reruns recompute this local
state even when an old checkpoint stored fully_grouped. Ambiguous shared events
remain unresolved. Exact duplicate trigger-pair groups are not emitted, even if
a sequence contains several people.

Existing cross-period carry-forward selection remains unchanged: unused/open
triggers within its configured buffer are reused. The new coverage metadata is
used within the current batch; it does not reopen historical completed memberships
or create duplicate sessions in later periods automatically.

## Requests, Cache And Costs

The OpenRouter Decisions transport uses `state`, multiple named `questions`, and
typed Choice criteria. Images are inserted once into `state.images`; trigger
sequences reference those shared image fields in frame order. Instructions name
the exact trigger sequences each independent question judges. Question answers do
not depend on other answers from the same request. The existing logging/transport
retains every paid response and charges the stage Script Run before validation.

References checked during implementation:

- https://docs.typesafe.ai/concepts/state
- https://docs.typesafe.ai/api/system-one
- https://docs.typesafe.ai/primitives/choice
- https://docs.typesafe.ai/images

The upstream API also documents an asset-placeholder image format; this integration
keeps the project's existing OpenRouter nested `image_url` format. No new TypeSafe
key or provider migration is introduced. Image support is experimental upstream;
validate it on the actual cameras before relying on accuracy claims.

The common cache uses `app_setting` rows named `grouping_cmp_<sha256>`. Keys include
chronologically ordered trigger IDs/timestamps, prepared image-byte hashes/frame
order, configured model, prompt version, question/comparison type, relevant group
context and visit-duration policy. Results retain the actual returned model name.
Unpinned model aliases are scoped to one batch plus TTL; dated model IDs can reuse
the cache across batches. Changing images, prompt/model/settings or conflict
context invalidates applicable comparisons. Cache rows expire logically at read;
this feature does not purge old app-setting audit rows.

Adjacent A/B/both/none cache entries are not reused as any-person pairwise results.
In particular, Adjacent `none` is not treated as a whole-scene negative. Uncertain
and failed comparisons are not persisted as reusable negatives. They are retained
in memory to avoid an identical resend later in the same run; a new relation or
coverage context can ask a justified different verification question.

Context/payload-limit errors split multi-question requests into smaller batches.
Other API errors are recorded once and leave the comparison unresolved. A failed
stage can still have valid completed groups; it records partial-error diagnostics
without accusing anyone of theft. Batch success means the orchestration finished,
not that every trigger was matched or that every API call succeeded.

New Script Runs show grouping stages Adjacent, Expand and a
parent summary. Per-request details include IDs, timestamps/span, image/question
counts, model, results, usage, actual reported cost and duration. Stage/run totals
include requests, image submissions, matching questions, cache hits, failures,
uncertainty and coverage. Coverage/conflict questions are excluded from the
matching-attempt denominator. Missing provider usage is not invented.

## Deployment And Reruns

The existing `migrations/20261021_grouping_shared_memberships.sql` must already be
applied. The new pipeline refuses to run without `membership_key`; it never changes
the schema on startup. No additional schema migration is required. Deploy API,
grouping worker and dashboard together.

The default pipeline offers Adjacent-only reruns. Slide and Expand reruns are
temporarily rejected. When Expand is re-enabled, its reruns seed from Adjacent.
Earlier-stage groups/coverage are retained from versioned checkpoints. Changed
frames/settings or legacy checkpoints require restarting at Adjacent. Legacy
`direct` client input is also rejected while Slide is disabled. Expand reruns seed
from Adjacent, not a historical Slide checkpoint, so historical Slide output is
recomputed rather than silently retained.

Select `legacy` in Grouping Architecture for controlled A/B tests or rollback.
The old Adjacent/Direct/forward Expand code and its provider/duration settings
remain available. It is not used by the new architecture. Kiosk, transaction
assignment, confidence-factor and downstream detection models are unchanged.

## Historical Benchmark

No paid historical benchmark has been run automatically. The synthetic tests
exercise mechanics, not real-camera accuracy. Export manually verified visits and
saved old/new grouping outputs for the SAME trigger dataset, then compare offline:

```bash
python -m app.workers.benchmark_grouping --expected human_labels.json --legacy old_output.json --redesigned new_output.json
```

Each file contains a `groups` list with `entry` and `exit` IDs (or a saved
`grouping_summary`/`result_payload`). Optional truth `triggers` with entry-identity
fields enables missing-signal recovery measurement. The report includes exact
correct/incorrect/missing groups, unresolved rate, shared-trigger recovery and
actual saved usage when available. It never calls a model. Missing legacy usage
is null. Collect live stage logs on agreed historical examples before concluding
that token cost, elapsed time or grouping accuracy improved.
