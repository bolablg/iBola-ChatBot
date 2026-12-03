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
accepted and materialized in R2 before JSON delivery or the first SSE answer
token. A cache entry without its retrieval snapshot is treated as a miss.

Each event has an immutable identity and digest. Exact retries return the same
receipt; conflicting payloads, owners, sequence gaps and late generation results
are rejected. The session JSON is streamed from the journal, serialized by the
coordinator and conditionally replaced using the previous object's ETag. Alarms
replay durable work after interruptions and explicitly reschedule through
outages. A lost receipt does not release reserved bytes or discard payloads.

Storage admission or publication failures produce a retryable HTTP 503 (or an
SSE error event if streaming has already started) rather than an unarchived
answer. A process crash can leave a started turn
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

Use `--conversation <opaque-id>` to download one session. The input folder keeps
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
