# Anonymous conversation archives for retrieval analysis

The owner wants private R2 archives for occasional analysis of visitor questions,
final answers and retrieval behavior. Visitors do not log in or recover earlier
conversations from R2. This feature does not migrate the chatbot's serving
history or implement accounts, visitor archive browsing or chat restoration.

## Record contract

`app.services.chat_archive` defines versioned, immutable turn records and local
conversation reconstruction. It is a provider-independent component, not a
configured or active R2 writer. Runtime capture, authenticated R2 transport,
distributed capacity enforcement and hosted archive tests remain required.

Each record contains an opaque domain-separated HMAC conversation identifier,
a server-generated turn identifier, UTC-aware request/completion timestamps,
an enumerated endpoint and language, the question and final answer, observed
grounding/method and retry/cache flags, a measured response duration when
available, an error count and bounded retrieval references. Evidence references
must use an owned source inventory and a validated relative source filename.
Chunk indices are reconstructed only from that exact source and an integer
suffix. Scores must be finite; booleans cannot become numeric scores.
Identifiers, language, endpoint, agent and verifier labels cannot carry arbitrary
response strings. Extra fields are forbidden. Imported lead-capture records must also have empty question/answer text and a consistent omission marker.

Archive capture requires a session reference of 8 to 100 characters. The normal visitor widget generates longer references. Short API identifiers are rejected for archiving, without changing the chatbot API contract; replacing every occurrence of a one-character ID would corrupt ordinary text. No raw reference is added to archive metadata.

The record does not include source previews, internal prompts, rejected drafts,
arbitrary metadata, exception bodies, authorization values, visitor IP addresses,
user agents or browser fingerprints. Known credential, email, phone and IP
patterns are redacted from text and counted. Lead-capture text is omitted from
retrieval-analysis records. This is data minimization with pseudonymous IDs,
not a guarantee that free text contains no identifying information. The bucket
and exports must remain private. Redaction is not permission to publish them.

`response_prepared` means the server prepared an answer. `stream_completed` and
`stream_interrupted` are server observations. None proves a visitor received,
displayed or read an answer. Unavailable measurements remain unavailable.
Invalid types, encoding and oversized UTF-8 records fail explicitly rather
than silently truncating a conversation. Archive errors must be logged as
bounded reason codes, never by printing rejected content or validation details.

## Owner inspection

After downloading records privately, an owner can reconstruct one JSONL row per
conversation:

```bash
python scripts/inspect_chat_archives.py --input local/private-archive-input --output local/private-conversations.jsonl
```

The helper accepts turn JSON files or validated conversation JSON documents. It
uses no network or model calls. It bounds input size/count, rejects duplicate
JSON keys, validates all fields, sorts by recorded request time with an explicit
turn-ID tie-break, deduplicates identical repeated turn IDs and rejects conflicting
reuse, including across conversations. The output must be a new file and is
created with owner-only permissions. A nonzero exit is not a successful export;
an I/O failure can leave a partial output, which must not be treated as complete.
The initial local helper accepts at most 1,000 turns and 16 MB per invocation;
larger analysis sets should be selected into bounded batches.

## Storage implementation requirements

The existing Standard bucket is `ibola-state`. Read-only checks are recorded in
`local/focused-skills-r2-20261129/cf-readonly/`. Existing objects are unrelated to
this new archive format and must be preserved. R2's public development URL is
disabled and no custom domains are connected at the recorded check. The existing
Worker remains on version `23e76d98-c212-4018-a6ae-5c504679c107` at 100 percent.
No upload, deletion, backend rollout or Cloud Run change was made by those reads.

The actual archive backend must group objects by conversation and enforce the
5,000,000,000-byte ceiling through the existing shared bucket-capacity authority.
It must not reset namespaces or create a separate ledger that ignores existing
objects. Retention deletes the oldest eligible completed archives, protects
in-progress writes/accounting, and preserves unrelated data. When safe space
cannot be freed, report the archive-write failure honestly. The existing
serving-state protocol is not itself proof of archive retention behavior.

R2 bills storage and operations separately. The byte ceiling therefore does
not by itself cap request charges. Preserve the existing bounded usage policy
and verify the actual plan/configuration before activation. Source references:
[Workers API](https://developers.cloudflare.com/r2/api/workers/workers-api-reference/)
and [R2 pricing](https://developers.cloudflare.com/r2/pricing/).
