import { createHash } from "node:crypto";
import { ArchiveEnv, CAPACITY, MARGIN, MAX_ROWS, digest, hex, hexId, requireThat } from "./policy";
import { uniqueKeys } from "./record";

export const MAX_EVENT_BYTES = 1_000_000;
export const SESSION_PREFIX = "ibola/archives/v2/sessions/";
type Event = { schema_version: number; conversation_id: string; turn_id: string;
  event_id: string; index: number; kind: string; timestamp: string; payload: Record<string, unknown> };
type Session = { conversation: string; revision: number; materialized: number; charge: number;
  reserved: number; etag: string; pending: number; pending_digest: string; pending_size: number;
  touched: number; written: number };
type Turn = { turn: string; sequence: number; status: string; request: string; result: string; delivery: string };
export type SessionResult = { outcome: string; [key: string]: string | number | boolean | null | undefined };
type Accounting = {
  reserve(bytes: number): void;
  acknowledge(reserved: number, difference: number): void;
  effect<T>(a: number, b: number, action: () => Promise<T>): Promise<T>;
};
const encoder = new TextEncoder();
const kinds = new Set(["request", "search", "node", "result", "failure", "delivery", "cache", "usage"]);
const secretKey = /(?:authorization|cookie|password|secret|api.?key|access.?token|auth.?token|bearer.?token|refresh.?token|auth.?key|identity.?key|owner.?key|admin.?key|private.?key|credential)|^token$/i;
function safe(value: unknown, depth = 0): void {
  requireThat(depth <= 24, "event_nesting_limit");
  if (typeof value === "number") requireThat(Number.isFinite(value), "nonfinite_event_number");
  if (Array.isArray(value)) for (const item of value) safe(item, depth + 1);
  else if (value && typeof value === "object") for (const [name, item] of Object.entries(value)) {
    requireThat(!["__proto__", "constructor", "prototype"].includes(name), "unsafe_event_key");
    if (secretKey.test(name)) requireThat(item === "[redacted]", "unredacted_event_secret");
    safe(item, depth + 1);
  }
  else if (typeof value === "string") {
    requireThat(!/(?<!\w)["']?(?:[A-Z0-9_]*(?:owner.?key|admin.?key|auth.?key|identity.?key|private.?key|auth.?token|refresh.?token|api.?key|access.?token|password|secret|credential)[A-Z0-9_]*|token)["']?\s*[:=]\s*["']?[^\s"';,}]{8,}/i.test(value),"unredacted_event_secret");
    requireThat(!/\bBearer\s+[^\s,;"']+|-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{16,}|AIza[A-Za-z0-9_-]{25,})\b/i.test(value), "unredacted_event_secret");
  }
}
export function validateEvent(body: ArrayBuffer, conversation: string, turn: string, event: string): Event {
  requireThat(body.byteLength > 0 && body.byteLength <= MAX_EVENT_BYTES, "event_size_limit");
  const text = new TextDecoder("utf-8", { fatal: true }).decode(body);
  uniqueKeys(text);
  const value = JSON.parse(text) as Event;
  requireThat(value && typeof value === "object" && !Array.isArray(value) &&
    Object.keys(value).sort().join(",") === "conversation_id,event_id,index,kind,payload,schema_version,timestamp,turn_id", "event_fields");
  requireThat(value.schema_version === 2 && value.conversation_id === hexId(conversation) &&
    value.turn_id === hexId(turn, 32) && value.event_id === hexId(event, 32), "event_identity");
  requireThat(Number.isSafeInteger(value.index) && value.index >= 0 && kinds.has(value.kind), "event_order");
  requireThat(typeof value.timestamp === "string" && Number.isFinite(Date.parse(value.timestamp)), "event_time");
  requireThat(value.payload && typeof value.payload === "object" && !Array.isArray(value.payload), "event_payload");
  safe(value.payload);
  if (value.kind === "request") requireThat(value.index === 0 &&
    typeof value.payload.question === "string" && ["/ask", "/chat", "/ask-agentic"].includes(String(value.payload.endpoint)), "request_fields");
  return value;
}

/** Durable event journal and recoverable single-file session projection.
 * Uses the EXISTING global capacity actor and budget, never an alternate ledger.
 * Payloads remain in SQLite, including across missing R2 receipts and restarts.
 * Capacity exhaustion stops admission; complete sessions are never evicted. */
export class SessionArchives {
  constructor(private storage: DurableObjectStorage, private env: ArchiveEnv,
    private account: Accounting, private clock = Date.now) {}
  initialize(): void {
    this.storage.sql.exec(`CREATE TABLE IF NOT EXISTS session_v2 (
      conversation TEXT PRIMARY KEY,revision INTEGER NOT NULL DEFAULT 0,materialized INTEGER NOT NULL DEFAULT 0,
      charge INTEGER NOT NULL DEFAULT 0,reserved INTEGER NOT NULL DEFAULT 0,etag TEXT NOT NULL DEFAULT '',
      pending INTEGER NOT NULL DEFAULT 0,pending_digest TEXT NOT NULL DEFAULT '',pending_size INTEGER NOT NULL DEFAULT 0,
      touched INTEGER NOT NULL,written INTEGER NOT NULL DEFAULT 0)`);
    this.storage.sql.exec(`CREATE TABLE IF NOT EXISTS session_v2_turns (
      turn TEXT PRIMARY KEY,conversation TEXT NOT NULL,sequence INTEGER NOT NULL,status TEXT NOT NULL,
      request TEXT NOT NULL,result TEXT NOT NULL DEFAULT '',delivery TEXT NOT NULL DEFAULT '',
      UNIQUE(conversation,sequence))`);
    this.storage.sql.exec(`CREATE TABLE IF NOT EXISTS session_v2_events (
      event TEXT PRIMARY KEY,conversation TEXT NOT NULL,turn TEXT NOT NULL,ordinal INTEGER NOT NULL,
      event_index INTEGER NOT NULL,kind TEXT NOT NULL,digest TEXT NOT NULL,body TEXT NOT NULL,
      UNIQUE(conversation,ordinal),UNIQUE(turn,event_index))`);
    this.storage.sql.exec("CREATE INDEX IF NOT EXISTS session_v2_dirty ON session_v2(materialized,revision,touched)");
    this.storage.sql.exec("CREATE INDEX IF NOT EXISTS session_v2_event_turn ON session_v2_events(turn,event_index)");
  }
  private session(conversation: string): Session | undefined {
    return this.storage.sql.exec<Session>("SELECT * FROM session_v2 WHERE conversation=?", conversation).toArray()[0];
  }
  private async schedule(): Promise<void> {
    const current = await this.storage.getAlarm();
    if (current === null || current > this.clock() + 1500) await this.storage.setAlarm(this.clock() + 1500);
  }
  async accept(body: ArrayBuffer, conversation: string, turn: string, event: string): Promise<SessionResult> {
    const value = validateEvent(body, conversation, turn, event), hash = await digest(body);
    const old = this.storage.sql.exec<{digest: string; conversation: string; turn: string}>(
      "SELECT digest,conversation,turn FROM session_v2_events WHERE event=?", event).toArray()[0];
    if (old) {
      requireThat(old.digest === hash && old.conversation === conversation && old.turn === turn, "conflicting_event_identity");
      const s = this.session(conversation)!;
      await this.schedule();
      return { outcome: "accepted", digest: hash, revision: s.revision, materialized_revision: s.materialized };
    }
    const s = this.session(conversation);
    // Settle an uncertain replacement before admitting mutations of that session.
    if (s?.pending) {
      await this.flush(conversation);
      if (this.session(conversation)!.pending) return { outcome: "held", reason: "materialization_pending" };
    }
    const text = new TextDecoder().decode(body);
    this.storage.transactionSync(() => {
      const count = this.storage.sql.exec<{n: number}>("SELECT COUNT(*) n FROM session_v2_events").one().n;
      requireThat(count < MAX_ROWS && this.storage.sql.databaseSize < 480_000_000, "session_journal_capacity");
      let current = this.session(conversation);
      if (!current) {
        requireThat(value.kind === "request", "request_required");
        this.storage.sql.exec("INSERT INTO session_v2(conversation,touched) VALUES(?,?)", conversation, this.clock());
        current = this.session(conversation)!;
      }
      const prior = this.storage.sql.exec<Turn & {conversation: string}>("SELECT * FROM session_v2_turns WHERE turn=?", turn).toArray()[0];
      if (!prior) {
        requireThat(value.kind === "request", "request_required");
        const sequence = this.storage.sql.exec<{n: number}>(
          "SELECT COALESCE(MAX(sequence),0)+1 n FROM session_v2_turns WHERE conversation=?", conversation).one().n;
        this.storage.sql.exec("INSERT INTO session_v2_turns(turn,conversation,sequence,status,request) VALUES(?,?,?,'started',?)",
          turn, conversation, sequence, JSON.stringify(value.payload));
      } else {
        requireThat(prior.conversation === conversation && value.kind !== "request", "turn_identity_conflict");
        requireThat(prior.status === "started" || ["delivery","usage"].includes(value.kind), "turn_already_final");
      }
      const index = this.storage.sql.exec<{n: number}>(
        "SELECT COALESCE(MAX(event_index),-1)+1 n FROM session_v2_events WHERE turn=?", turn).one().n;
      requireThat(value.index === index, "event_sequence_gap");
      // Reserve the entire next replacement, including the previous version,
      // before acknowledging any payload. No capacity refund on uncertainty.
      const growth = body.byteLength * 3 + 4096;
      const reservation = (current.reserved || current.charge) + growth;
      this.account.reserve(reservation - current.reserved);
      const revision = current.revision + 1;
      this.storage.sql.exec("INSERT INTO session_v2_events VALUES(?,?,?,?,?,?,?,?)",
        event, conversation, turn, revision, value.index, value.kind, hash, text);
      this.storage.sql.exec("UPDATE session_v2 SET revision=?,reserved=?,touched=? WHERE conversation=?",
        revision, reservation, this.clock(), conversation);
      if (value.kind === "result" || value.kind === "failure") {
        const execution=value.payload.execution_metadata as Record<string,unknown>|undefined;
        const failed=value.kind==="failure" || ["error","timeout"].includes(String(execution?.initial_agent_type??value.payload.agent_type));
        this.storage.sql.exec("UPDATE session_v2_turns SET result=?,status=? WHERE turn=?", JSON.stringify(value.payload), failed?"failed":"completed", turn);
      }
      if (value.kind === "delivery") this.storage.sql.exec("UPDATE session_v2_turns SET delivery=? WHERE turn=?", JSON.stringify(value.payload), turn);
    });
    await this.schedule(); await this.storage.sync();
    const current = this.session(conversation)!;
    return { outcome: "accepted", digest: hash, revision: current.revision, materialized_revision: current.materialized };
  }
  private *parts(s: Session): Generator<string> {
    yield `{"schema_version":2,"redaction_version":2,"conversation_id":${JSON.stringify(s.conversation)},"revision":${s.revision},"updated_at":${JSON.stringify(new Date(s.touched).toISOString())},"turns":[`;
    let first = true;
    for (const t of this.storage.sql.exec<Turn>("SELECT * FROM session_v2_turns WHERE conversation=? ORDER BY sequence", s.conversation)) {
      if (!first) yield ","; first = false;
      const request = JSON.parse(t.request) as Record<string, unknown>;
      const result = t.result ? JSON.parse(t.result) as Record<string, unknown> : null;
      yield JSON.stringify({turn_id:t.turn,sequence:t.sequence,status:t.status,question:request.question,
        answer:result?.answer ?? null,request,response:result,delivery:t.delivery ? JSON.parse(t.delivery) : {observation:"unknown"}}).slice(0,-1);
      yield ',"events":[';
      let firstEvent = true;
      for (const e of this.storage.sql.exec<{body: string}>("SELECT body FROM session_v2_events WHERE turn=? ORDER BY event_index", t.turn)) {
        if (!firstEvent) yield ","; firstEvent = false; yield e.body;
      }
      yield "]}";
    }
    yield "]}";
  }
  private acknowledge(s: Session, object: R2Object): void {
    requireThat(object.key === SESSION_PREFIX + s.conversation + ".json" && object.size === s.pending_size &&
      object.customMetadata?.digest === s.pending_digest && object.customMetadata?.revision === String(s.pending) &&
      object.checksums.sha256 && hex(object.checksums.sha256)===s.pending_digest && object.storageClass==="Standard", "session_receipt_mismatch");
    this.storage.transactionSync(() => {
      const current = this.session(s.conversation)!;
      requireThat(current.revision === s.pending && current.pending === s.pending, "session_revision_changed");
      this.account.acknowledge(current.reserved, s.pending_size + MARGIN - current.charge);
      this.storage.sql.exec(`UPDATE session_v2 SET materialized=pending,charge=?,reserved=0,etag=?,pending=0,
        pending_digest='',pending_size=0,written=? WHERE conversation=?`,s.pending_size+MARGIN,object.etag,this.clock(),s.conversation);
    });
  }
  async flush(conversation: string): Promise<SessionResult> {
    let s = this.session(conversation);
    if (!s) return {outcome:"absent"};
    if (s.materialized === s.revision && !s.pending) return {outcome:"materialized",revision:s.revision,materialized_revision:s.materialized};
    if (this.clock() < s.written + 1100) {await this.schedule();return {outcome:"accepted",revision:s.revision,materialized_revision:s.materialized};}
    const key = SESSION_PREFIX + conversation + ".json";
    if (s.pending) {
      const observed = await this.account.effect(0,1,() => this.env.BLOBS.head(key));
      if (observed?.customMetadata?.digest === s.pending_digest && observed.customMetadata?.revision === String(s.pending)) {
        this.acknowledge(s,observed);await this.storage.sync();return this.flush(conversation);
      }
      requireThat((observed?.etag ?? "") === s.etag, "session_object_changed_externally");
    } else {
      const hash = createHash("sha256");let size = 0;
      for (const part of this.parts(s)) {const bytes=encoder.encode(part);size+=bytes.byteLength;hash.update(bytes);}
      requireThat(size+MARGIN <= s.reserved,"session_reservation_insufficient");
      this.storage.sql.exec("UPDATE session_v2 SET pending=revision,pending_digest=?,pending_size=? WHERE conversation=?",hash.digest("hex"),size,conversation);
      await this.storage.sync();s=this.session(conversation)!;
    }
    const pending = s;
    // A stale retry is fenced by the exact previous ETag. The replayable body
    // and digest are durable, so lost receipts cannot produce stale overwrites.
    const body = new FixedLengthStream(pending.pending_size);
    const writing = this.account.effect(1,0,() => this.env.BLOBS.put(key,body.readable,{
      onlyIf: pending.etag ? {etagMatches:pending.etag} : {etagDoesNotMatch:"*"},
      sha256:pending.pending_digest,storageClass:"Standard",httpMetadata:{contentType:"application/json",cacheControl:"no-store"},
      customMetadata:{conversation,digest:pending.pending_digest,revision:String(pending.pending)},
    }));
    const writer = body.writable.getWriter();
    // A provider failure before consuming the stream must also unblock its writer.
    const stopped = writing.then(() => {throw new Error("upload_ended");});
    void stopped.catch(() => undefined);
    try {
      for (const part of this.parts(pending)) await Promise.race([writer.write(encoder.encode(part)),stopped]);
      await Promise.race([writer.close(),stopped]);
      const object = await writing;
      if (object) this.acknowledge(pending,object);
    } catch {void writer.abort().catch(() => undefined);await writing.catch(() => undefined);}
    await this.schedule();await this.storage.sync();
    const current=this.session(conversation)!;
    return {outcome:current.materialized===current.revision?"materialized":"accepted",revision:current.revision,materialized_revision:current.materialized};
  }
  async recover(): Promise<void> {
    const dirty=this.storage.sql.exec<{conversation:string}>("SELECT conversation FROM session_v2 WHERE materialized<revision ORDER BY touched LIMIT 4").toArray();
    for (const row of dirty) {try {await this.flush(row.conversation);} catch { /* Retain data and reservations for the next alarm. */ }}
    if (dirty.length) await this.storage.setAlarm(this.clock()+15_000);
  }
  health(): SessionResult {
    const counts=this.storage.sql.exec<{sessions:number;pending:number;events:number}>(`SELECT COUNT(*) sessions,
      COALESCE(SUM(CASE WHEN materialized<revision THEN 1 ELSE 0 END),0) pending,
      (SELECT COUNT(*) FROM session_v2_events) events FROM session_v2`).one();
    return {outcome:"ready",...counts,capacity_bytes:CAPACITY,journal_bytes:this.storage.sql.databaseSize};
  }
  async read(conversation: string): Promise<SessionResult> {
    const state=await this.flush(conversation);
    if (state.outcome!=="materialized") return state;
    const s=this.session(conversation)!;
    const object=await this.account.effect(0,1,()=>this.env.BLOBS.get(SESSION_PREFIX+conversation+".json"));
    requireThat(object && object.size<=20_000_000 && object.etag===s.etag && object.customMetadata?.revision===String(s.revision),"session_read_unavailable");
    return {outcome:"materialized",document:await object.text(),revision:s.revision};
  }
  async downloadGrant(conversation: string): Promise<SessionResult> {
    const state=await this.flush(conversation);
    if (state.outcome!=="materialized") return state;
    const s=this.session(conversation)!;
    // Charge the gateway's single conditional GET before issuing its grant.
    // An interrupted gateway is conservatively charged, never refunded.
    await this.account.effect(0,1,async()=>undefined);
    return {outcome:"materialized",key:SESSION_PREFIX+conversation+".json",etag:s.etag,size:s.charge-MARGIN,revision:s.materialized};
  }
  list(after: string): SessionResult {
    if (after) hexId(after);
    const rows=this.storage.sql.exec<Session>("SELECT * FROM session_v2 WHERE conversation>? ORDER BY conversation LIMIT 51",after).toArray();
    return {outcome:"ready",listing:JSON.stringify(rows.slice(0,50).map(s=>({conversation_id:s.conversation,revision:s.revision,materialized_revision:s.materialized,object_key:SESSION_PREFIX+s.conversation+".json"}))),next_cursor:rows.length>50?rows[49].conversation:null};
  }
}
