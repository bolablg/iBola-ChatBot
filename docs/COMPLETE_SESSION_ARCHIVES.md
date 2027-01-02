# Complete private session archives

Production capture uses the Cloud Run service identity and a private Google Cloud
Storage bucket. Each session has one maintained JSON document:

```text
ibola/archives/v3/sessions/<opaque-conversation-id>.json
```

The document contains ordered turns, complete redacted questions and answers,
full retrieved chunks and nested metadata, search queries and retries, grading
and selected context, node durations, available model token usage, grounding
results, workflow diagnostics, cache origin snapshots, and release/model/prompt
provenance. Each turn includes its operational event timeline. Started turns
without a final result remain explicitly incomplete. Server delivery observations
do not prove that a visitor displayed or read an answer.

All three chat endpoints participate, including JSON, SSE, cache hits, short
session identifiers, deterministic responses, contact flows, errors and timeouts.
Contact and credential patterns are redacted recursively; safe unknown metadata
is retained. Raw credentials, request headers, IP addresses, browser fingerprints,
system prompts and internal model chain-of-thought are not collected. The
archive's stable HMAC identity key is separate from rotating transport keys.
Tracing and notification opt-out headers do not disable session archiving.

## Durability and recovery

The redacted request, search results, node outputs and final answer are merged
into the same GCS object. Each update uses the previous object generation as an
`if_generation_match` precondition. Concurrent Cloud Run instances therefore
retry a compare-and-swap instead of overwriting another turn. Replayed event IDs
are ignored, so a retry cannot duplicate a response.

The object is written directly to the archive bucket while the session is active.
It carries `last_activity_at`, `idle_deadline_at` and `status` metadata, so the
object is already durable if a Cloud Run instance is terminated. Five minutes of
inactivity makes the current object a complete session; no second export or
R2/Worker journal write is required.

The UI closes the embedded widget after five minutes without a trusted typing,
keyboard, click, wheel or touch interaction. A completed response starts a fresh
five-minute window; bounded in-flight generation suspends closure. Background
resume checks the actual deadline before allowing another message. Standalone
chat ends with a restart button. Reopening a timed-out widget creates a fresh
session ID. Browser tabs are not forcibly closed.

Real interactions send a bounded activity update at most once per minute, with
one trailing update when needed. The remaining idle duration preserves the
last interaction time instead of adding a minute at receipt. No recurring
keepalive runs during passive time. Lost activity requests can let the server
archive earlier than the browser deadline, but do not lose journaled turns.
Browser closure requires no final network request. If an API client resumes an
older session ID, the same JSON is replaced after its next idle period.

Each event has an immutable identity and digest. Exact retries return the same
receipt. GCS writes are bounded by a 25 MB per-session object limit and use the
service account mounted by Cloud Run; no SQLite, Durable Object or R2 rows are
created.

Journal admission failures produce a retryable HTTP 503 (or an SSE error
event if streaming has already started), rather than an answer without a durable
checkpoint. A process crash can leave a started turn
with its last completed checkpoint; it cannot recover work that never reached a
durable checkpoint. The archive is for analysis and does not replace the serving
conversation-history backend or implement visitor chat restoration.

GCS lifecycle and retention policy remain operator-controlled. Session archives do
not automatically expire, evict old turns or start replacement segments. The
bucket must be private and the Cloud Run service identity needs object read and
create/update permission for the archive prefix.

## Owner download and analysis

The bucket remains private. Owner listing and download should use a separate
operator identity; the Cloud Run service identity only needs access to the
archive prefix. No bucket credential is sent to the browser.

From an authenticated operator shell:

```bash
python scripts/export_session_archives.py --download --gcp-project intelytix \
  --input local/private-session-archives --output local/session-analysis
```

The batch command skips active and not-yet-materialized sessions. An explicit
`--conversation <opaque-id>` waits only briefly for publication and reports a
pending archive if that session has not reached its idle deadline.
Use `--conversation <opaque-id>` to download one completed session. The input folder keeps
the original session JSON files. The output contains `turns.jsonl` with full turn
records and `summary.json` with counts, incomplete/failed turns, latency
percentiles, runtime grounding outcomes, cache usage, retrieved-source frequency
and observed token counts. Grounding outcomes are not an independent accuracy
score, and unavailable token usage is not estimated. Files are written atomically
with owner-only permissions. Keep downloads and analysis outputs private.

`ARCHIVE_SESSION_ENABLED=true` and `ARCHIVE_STORAGE_BACKEND=gcs` activate the GCS
path. Production uses the `gs://ibola-sessions` bucket;
`ARCHIVE_CREDENTIALS_PATH` points at the existing mounted GCP service-account
secret; and `ARCHIVE_IDENTITY_KEY` remains in Secret Manager so raw session IDs
never become object names. The Worker transport secrets remain available only
for rollback. The older minimized v1 capture remains disabled.

## Deployment compatibility

Existing R2/Worker archives remain untouched. App rollback can set
`ARCHIVE_STORAGE_BACKEND=worker` while the GCS path is investigated, but new
production deployments should use GCS after the archive bucket and service
account permissions are verified.
