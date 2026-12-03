# Private conversation archive backend

The current complete-session implementation is v2. It maintains one JSON object
per conversation and a durable SQLite event journal in the existing coordinator.
See [complete session archives](../../docs/COMPLETE_SESSION_ARCHIVES.md) for its
record contents, durability contract, deployment configuration and owner commands.
V2 does not evict completed conversations, does not use a calendar activation
expiry, and has a separately authenticated streamed download for large sessions.
The v1 sections below document the preserved older format and accounting model;
their earlier inactive-deployment statements describe that historical candidate.

This is local source for the existing `ibola-state` Worker and private Standard
R2 bucket. It archives anonymous conversations for owner analysis. It does not
store visitor login accounts or supply chat restoration. No hosted change is
made by installing dependencies, compiling or running its local tests.

The configuration is deliberately inactive: account guard and activation epoch
are `UNVERIFIED`. Chatbot request capture and private transport are connected in
local source, disabled by default. Combined release acceptance and hosted
controls remain outstanding. This directory alone is not a release.

## Existing resources and accounting

Keep the Worker name, bucket, both Durable Object class names, their namespace
IDs, migration tag `v1`, and singleton name `bucket-capacity-v1`. Replacing this
with a newly named coordinator would discard the shared accounting authority.
`StateCoordinator` remains exported to preserve its namespace and data. Its old
serving-session RPCs are closed; the chatbot never deployed that old candidate.

The archive coordinator creates separate tables without dropping or resetting
legacy tables. Bootstrap privately lists existing object metadata in bounded
pages and atomically checkpoints each page's identities, sizes, etags and cursor.
It never reads or deletes legacy object contents. The protected floor is the
larger of observed bytes plus 1,024 bytes per object, or the existing legacy
occupied-plus-reserved charge. Legacy byte and API-counter inconsistencies hold
activation. Old unresolved reservations stay charged.

New archive occupied and reserved balances are separate from that immutable
floor. Their sum plus the floor cannot exceed 5,000,000,000 bytes. Turns use
immutable keys under `ibola/archives/v1/<conversation HMAC>/<turn UUID>.json`.
The owner sees conversations grouped by prefix and can privately download them
for `scripts/inspect_chat_archives.py`. No public record-read or listing route
exists. An identical operation returns its status; changed content or ownership
under the same turn ID is rejected.

## Retention and uncertainty

Register a turn before generation. Complete it with its final minimized record,
or abort it only when no PUT was submitted. Registrations have no automatic
expiry: a lost publisher cannot establish that it finished. After 30 minutes
without activity, a conversation with no open begins or pending writes becomes
eligible. Under pressure, the oldest eligible conversation is fenced and all
its acknowledged turns are deleted before admitting the new write. A subsequent
new turn may start a new retained segment under the same conversation prefix;
old turn IDs stay fenced. Retention intentionally means exports may no longer
contain the conversation's entire lifetime history.

Persist reservations and effect phases before R2 calls. A lost PUT receipt is
reconciled with a matching positive HEAD, never by repeating the PUT. A negative
HEAD leaves its reservation quarantined because the original write might still
arrive. A lost DELETE receipt retains occupied bytes; absence can finish that
deletion because its immutable object is fenced against recreation. A positive
HEAD does not justify resubmitting an uncertain DELETE. Crashes immediately
before an effect are conservatively treated like lost effect receipts.

Cleanup is bounded to 32 provider effects per call. Large conversations can take
multiple calls to retire; admission reports a hold while cleanup is incomplete.
If all space is active, pending, protected or uncertain, archiving pauses instead
of deleting unsafe data. Chat delivery must remain available. Quarantine requires
reviewed operator reconciliation after verified writer shutdown and draining;
there is no automatic refund, timeout-based release or destructive repair API.

## Cost and authentication boundaries

Reuse the existing `api_usage` rolling 35 UTC-day ledger, preserving old costs.
Durably charge every PUT/list and HEAD before its attempt. Unknown attempts are
not refunded. The local ceilings are 900,000 Class A and 9,000,000 Class B
operations per rolling window. DELETE is separately bounded by effect count.
Admitted authenticated coordinator calls are limited to 5,000 per UTC day.
At 500,000 operation rows or the conservative metadata bound, new admissions
stop; tombstones are not discarded to make IDs reusable. These are local
safeguards, not proof of remaining account-wide free allowance. A 5 GB byte cap
alone does not cap requests or charges from other clients.

Before activation, verify Workers Free, Standard R2, exclusive bucket writing,
remaining account usage and a current guard expiry. Workers Free hard failures
can pause archiving; they must not be presented as a saved archive. The previous
read-only subscription metadata check returned 403, so the actual account plan
is not yet verified. Do not enable a paid plan or create another paid service.

Requests use domain-separated HMAC-SHA256 over method, path, expected Worker
version, timestamp, deadline, nonce and exact body hash. The key is a canonical
32-byte base64 secret held only by servers. Bootstrap requires a distinct admin
key. Accepted nonces are durable, retained beyond their acceptance horizon and
protected against clock regression. Responses bind status, version, request MAC,
nonce and exact body hash. An unsigned, malformed or mismatched response is an
unknown outcome, including intermediary HTTP errors. The publisher must refuse
redirects and unexpected endpoints, and bound response reads before parsing.

Known credentials, contact and address patterns are rejected in text. The Python
publisher performs redaction and owned-source selection before serialization;
the Worker also validates field vocabulary, identity, bounded UTF-8 size,
duplicate keys and contact-flow omission. This is private minimized data, not a
guarantee that arbitrary visitor text contains no identifying information.

## Local checks

The lockfile uses the already available development toolchain. From this folder:

```bash
npm ci
npm run typecheck
WRANGLER_SEND_METRICS=false npm test
npm audit
```

The full `scripts/ci-local.sh` command also runs these backend controls. The
`archive-storage` GitHub job is required before staging merge, production PR
creation and deployment. It uses local fixtures, without Cloudflare credentials.
Neither that workflow nor a deployment has been run for this local candidate.

Miniflare tests use fictional data and local SQLite/R2. The test-only adapter
normalizes Miniflare's empty Standard storage-class label, exposes deliberate
failures and uses the documented storage-reset/restart APIs. None of that adapter
is exported by the production entrypoint. Tests are not hosted R2 evidence or
evidence that the account is on a free plan.

## Later deployment checklist

For a deployment authorized by the owner, verify these controls:

1. Keep project `intelytix`, Gemini, Secret Manager and the original Cloud Run
   release pipeline. Verify the existing Cloudflare account and namespace IDs.
2. Obtain account-plan and usage evidence. Keep all other bucket writers disabled.
   Confirm that the old serving-state candidate is absent from Cloud Run.
3. Review and deploy this Worker at 100 percent, retain both namespaces, and drain
   all old invocations. Pin the new actual version in the publisher. Mixed-version
   requests fail closed at both gateway and storage actor.
4. Configure distinct secrets, a reviewed activation epoch and a time-bounded
   account guard. Bootstrap the existing global coordinator; inspect its protected
   floor and held balances. Never substitute an empty namespace to obtain green
   health. If exclusive writing or accounting cannot be proved, stop activation.
5. Run owned synthetic hosted controls before enabling archive capture through
   the normal reviewed application release. Keep QA archiving, tracing and
   notifications disabled for model evaluations. Confirm the bucket stays private.

References: [R2 Workers API](https://developers.cloudflare.com/r2/api/workers/workers-api-reference/),
[SQLite storage](https://developers.cloudflare.com/durable-objects/api/sqlite-storage-api/),
[R2 pricing](https://developers.cloudflare.com/r2/pricing/).
