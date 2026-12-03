# Complete private session archives

Production capture uses the existing Cloudflare `ibola-state` Worker and private
Standard R2 bucket. Each session has one maintained JSON document:

```text
ibola/archives/v2/sessions/<opaque-conversation-id>.json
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

Before generation, the redacted request is accepted into a durable SQLite event
journal in the existing global capacity coordinator. Search results and node
outputs are checkpointed before downstream consumption. The final answer is
accepted into the journal before JSON delivery or the first SSE answer token.
JSON delivery and SSE completion also await their terminal journal receipts.
A cache entry without its retrieval snapshot is treated as a miss.

R2 is not called during an active chat. After five minutes without a new event
or accepted UI activity, a durable alarm uploads the complete journal prefix to
one session JSON. Normal completion uses one R2 PUT for the whole session.
Recovery from an uncertain PUT may require a HEAD and an identical conditional
replay. If new activity arrives, retries wait until the next idle deadline. R2 outages leave the journal and reservation intact for later recovery;
they do not delay answers after journal admission succeeds.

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
receipt; conflicting payloads, owners, sequence gaps and late generation results
are rejected. The session JSON is streamed from the journal, serialized by the
coordinator and conditionally replaced using the previous object's ETag.
Projection I/O is separate from transactional event admission. Every upload pins
its event ordinal, timestamp, digest, size and reservation, so concurrent new
turns cannot change an in-flight JSON or lose their future reservation. Alarms
replay durable work after interruptions and explicitly reschedule through
outages. A lost receipt does not release reserved bytes or discard payloads.

Journal admission failures produce a retryable HTTP 503 (or an SSE error
event if streaming has already started), rather than an answer without a durable
checkpoint. A process crash can leave a started turn
with its last completed checkpoint; it cannot recover work that never reached a
durable checkpoint. The archive is for analysis and does not replace the serving
conversation-history backend or implement visitor chat restoration.

The existing namespace IDs, `bucket-capacity-v1` singleton, legacy tables,
protected legacy byte floor and rolling API usage ledger are preserved. Session
archives do not automatically expire, evict old turns or start replacement
segments. The shared 5,000,000,000-byte R2 safeguard and operation budgets remain
in force. New admission also stops before the SQLite journal reaches 480 MB or
500,000 events. These finite safeguards require operator action when exhausted;
they do not silently delete history. Account-plan verification is an operational
check, not a calendar expiry that turns off capture later.

## Owner download and analysis

The bucket remains private with `r2.dev` disabled and no public custom domain.
Owner listing, health and download require a distinct owner-read key. Ingestion
credentials cannot browse sessions; owner credentials cannot ingest or bootstrap.
Keys live in Secret Manager and Worker secret bindings, never browser code.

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

`ARCHIVE_SESSION_ENABLED=true` activates v2. `ARCHIVE_AUTH_KEY`,
`ARCHIVE_IDENTITY_KEY` and `ARCHIVE_WORKER_VERSION` are supplied to Cloud Run from
Secret Manager. The normal home-repository release workflow preserves this
configuration. The older minimized v1 capture remains disabled.

## Deployment compatibility

The additive SQLite migration transfers each legacy pending reservation once.
Do not roll the Worker back to the pre-migration implementation: it does not
understand split pending and future reservations. App rollback can disable v2
capture while preserving the migrated Worker and all stored journals. Deploy
Worker fixes forward and update the pinned Worker version secret together with
the next app revision.
