import {
  ArchiveEnv, BUDGET_A, BUDGET_B, CAPACITY, DAY, Hold, MARGIN, MAX_CALLS_PER_DAY,
  MAX_EFFECTS, MAX_METADATA, MAX_ROWS, QUOTA_POLICY, QUIET_MS, WINDOW_DAYS,
  checkConfig, digest, hex, hexId, objectKey, requireThat,
} from "./policy";
import { validateTurn } from "./record";
import { SessionArchives } from "./sessions";

export type Action = "bootstrap" | "health" | "begin" | "abort" | "put" | "status" |
  "session_event" | "session_touch" | "session_event_status" | "session_flush" | "session_read" | "session_list" | "session_health" | "session_download";
export interface Call {
  action: Action; version: string; nonce: string; deadline: number;
  conversation?: string; turn?: string; event?: string; body?: ArrayBuffer;
}
export const LOCAL_SESSION_ACTIONS: ReadonlySet<Action> = new Set(["session_event","session_touch","session_event_status","session_health","session_list"]);
export type Result = { outcome: string; digest?: string; [key: string]: string | number | boolean | ReadableStream | null | undefined };
type Meta = { epoch: string; ready: number; cursor: string | null; floor: number; occupied: number; reserved: number; clock: number };
type Operation = { turn: string; conversation: string; phase: string; digest: string; size: number; charge: number; created: number };
type Conversation = { conversation: string; phase: string; touched: number };
type LegacyQuota = { occupied: number; reserved: number; start: number; end: number; a: number; b: number; policy: string };

/** One durable authority owns the entire bucket's byte and request budgets.
 * Old serving-state tables are preserved; no legacy object is ever deleted. */
export class ArchiveLedger {
  private effects = 0;
  private sessions: SessionArchives;
  constructor(private readonly storage: DurableObjectStorage,
    private readonly env: ArchiveEnv, private readonly clock = Date.now,
    private readonly limit = CAPACITY) {
    requireThat(Number.isSafeInteger(limit) && limit > 0 && limit <= CAPACITY, "invalid_capacity_limit");
    this.sessions = new SessionArchives(storage,env,{
      reserve: bytes => {
        const meta=this.meta();
        requireThat(meta.floor+meta.occupied+meta.reserved+bytes<=this.limit,"bucket_capacity_exhausted");
        this.storage.sql.exec("UPDATE archive_meta SET reserved=reserved+? WHERE singleton=1",bytes);
      },
      acknowledge: (reserved,difference) => this.storage.sql.exec(
        "UPDATE archive_meta SET reserved=reserved-?,occupied=occupied+? WHERE singleton=1",reserved,difference),
      effect: async (a,b,operation) => {
        requireThat(++this.effects<=MAX_EFFECTS,"effect_budget");
        this.storage.transactionSync(()=>this.spend(a,b));await this.storage.sync();return operation();
      },
    },clock);
  }
  initialize(force = false): void {
    // The production singleton was initialized by the migration deployment.
    // A marker lets hibernating constructors avoid any SQL startup work, which
    // is important on the Free plan where each DDL/index write is metered.
    if (!force && this.env.ARCHIVE_SCHEMA_INITIALIZED === "2") return;
    this.sessions.initialize();
    const objects = new Set(this.storage.sql.exec<{name:string}>(
      `SELECT name FROM sqlite_master WHERE name IN (
        'archive_meta','archive_inventory','archive_operations','archive_operation_owner',
        'archive_conversations','archive_nonces','archive_nonce_received','archive_daily','api_usage')`
    ).toArray().map(row=>row.name));
    if (["archive_meta","archive_inventory","archive_operations","archive_operation_owner",
      "archive_conversations","archive_nonces","archive_nonce_received","archive_daily","api_usage"]
      .every(name=>objects.has(name))) return;
    this.storage.sql.exec(`CREATE TABLE IF NOT EXISTS archive_meta (
      singleton INTEGER PRIMARY KEY CHECK(singleton=1), epoch TEXT NOT NULL,
      ready INTEGER NOT NULL CHECK(ready IN(0,1)), cursor TEXT,
      floor INTEGER NOT NULL CHECK(floor>=0), occupied INTEGER NOT NULL CHECK(occupied>=0),
      reserved INTEGER NOT NULL CHECK(reserved>=0), clock INTEGER NOT NULL,
      CHECK(floor+occupied+reserved<=5000000000))`);
    this.storage.sql.exec(`CREATE TABLE IF NOT EXISTS archive_inventory (
      key TEXT PRIMARY KEY, size INTEGER NOT NULL CHECK(size>=0), etag TEXT NOT NULL)`);
    this.storage.sql.exec(`CREATE TABLE IF NOT EXISTS archive_operations (
      turn TEXT PRIMARY KEY, conversation TEXT NOT NULL, phase TEXT NOT NULL
      CHECK(phase IN('begun','aborted','pending','stored','deleting','deleted')),
      digest TEXT NOT NULL, size INTEGER NOT NULL CHECK(size>=0 AND size<=128000),
      charge INTEGER NOT NULL CHECK(charge>=0), created INTEGER NOT NULL)`);
    this.storage.sql.exec("CREATE INDEX IF NOT EXISTS archive_operation_owner ON archive_operations(conversation,phase,created,turn)");
    this.storage.sql.exec(`CREATE TABLE IF NOT EXISTS archive_conversations (
      conversation TEXT PRIMARY KEY, phase TEXT NOT NULL CHECK(phase IN('active','deleting','evicted')), touched INTEGER NOT NULL)`);
    this.storage.sql.exec(`CREATE TABLE IF NOT EXISTS archive_nonces (nonce TEXT PRIMARY KEY, received INTEGER NOT NULL)`);
    // Nonce retention runs on every authenticated request. Keep expiry cleanup
    // on a range index instead of scanning the complete replay table.
    this.storage.sql.exec("CREATE INDEX IF NOT EXISTS archive_nonce_received ON archive_nonces(received)");
    this.storage.sql.exec(`CREATE TABLE IF NOT EXISTS archive_daily (day INTEGER PRIMARY KEY, calls INTEGER NOT NULL CHECK(calls>=0))`);
    // This is the existing rolling cost ledger, not an independently reset one.
    this.storage.sql.exec(`CREATE TABLE IF NOT EXISTS api_usage (
      day INTEGER PRIMARY KEY CHECK(day>=0 AND day%86400000=0),
      a INTEGER NOT NULL CHECK(a>=0), b INTEGER NOT NULL CHECK(b>=0))`);
  }
  private meta(): Meta {
    const row = this.storage.sql.exec<Meta>("SELECT * FROM archive_meta WHERE singleton=1").toArray()[0];
    requireThat(row && row.epoch === this.env.ARCHIVE_EPOCH, "activation_epoch_mismatch");
    return row;
  }
  private table(name: string): boolean {
    return !!this.storage.sql.exec("SELECT name FROM sqlite_master WHERE type='table' AND name=?", name).toArray()[0];
  }
  private legacy(): LegacyQuota | undefined {
    if (!this.table("quota")) {
      requireThat(!this.table("objects") && !this.table("read_grants"), "legacy_quota_missing");
      return undefined;
    }
    const row = this.storage.sql.exec<LegacyQuota>("SELECT * FROM quota WHERE singleton=1").toArray()[0];
    requireThat(row && row.policy === QUOTA_POLICY, "unverified_legacy_quota");
    requireThat([row.occupied,row.reserved,row.a,row.b,row.start,row.end].every(v => Number.isSafeInteger(v) && v >= 0), "invalid_legacy_quota");
    if (this.table("objects")) {
      const charged = this.storage.sql.exec<{ occupied: number; reserved: number }>(
        `SELECT COALESCE(SUM(CASE WHEN phase IN('uploaded','retired','deleting') THEN charge ELSE 0 END),0) occupied,
         COALESCE(SUM(CASE WHEN phase='pending' THEN charge ELSE 0 END),0) reserved FROM objects`).one();
      requireThat(charged.occupied === row.occupied && charged.reserved === row.reserved, "legacy_bytes_inconsistent");
    }
    return row;
  }
  private bounds(): void {
    requireThat(this.storage.sql.databaseSize < MAX_METADATA - 4_000_000, "metadata_capacity_exhausted");
  }
  private admit(call: Call): void {
    const now = this.clock(); checkConfig(this.env, call.version, now);
    hexId(call.nonce);
    requireThat(Number.isSafeInteger(call.deadline) && call.deadline > now && call.deadline <= now + 5000, "invalid_deadline");
    this.storage.transactionSync(() => {
      this.bounds();
      const old = this.storage.sql.exec<Meta>("SELECT * FROM archive_meta WHERE singleton=1").toArray()[0];
      if (!old) this.storage.sql.exec("INSERT INTO archive_meta VALUES(1,?,0,NULL,0,0,0,?)", this.env.ARCHIVE_EPOCH, now);
      const meta = this.meta(); requireThat(now >= meta.clock, "clock_regressed");
      this.storage.sql.exec("UPDATE archive_meta SET clock=? WHERE singleton=1", now);
      this.storage.sql.exec("DELETE FROM archive_nonces WHERE received<?", now - 70_000);
      requireThat(!this.storage.sql.exec("SELECT nonce FROM archive_nonces WHERE nonce=?", call.nonce).toArray()[0], "nonce_replay");
      this.storage.sql.exec("INSERT INTO archive_nonces VALUES(?,?)", call.nonce, now);
      const day = Math.floor(now / DAY) * DAY;
      const row = this.storage.sql.exec<{ calls: number }>("SELECT calls FROM archive_daily WHERE day=?", day).toArray()[0];
      requireThat((row?.calls ?? 0) < MAX_CALLS_PER_DAY, "daily_call_budget_exhausted");
      this.storage.sql.exec("INSERT INTO archive_daily VALUES(?,1) ON CONFLICT(day) DO UPDATE SET calls=calls+1", day);
      this.storage.sql.exec("DELETE FROM archive_daily WHERE day<?", day - 2*DAY);
    });
  }
  private spend(a: number, b: number): void {
    const day = Math.floor(this.clock() / DAY) * DAY, start = day - (WINDOW_DAYS - 1) * DAY, end = day + DAY;
    const old = this.legacy();
    if (old) {
      requireThat(old.end <= end && old.end-old.start === WINDOW_DAYS*DAY && old.end%DAY === 0, "legacy_quota_window_invalid");
      const prior = this.storage.sql.exec<{ a: number; b: number }>(
        "SELECT COALESCE(SUM(a),0) a,COALESCE(SUM(b),0) b FROM api_usage WHERE day>=? AND day<?", old.start, old.end).one();
      requireThat(prior.a === old.a && prior.b === old.b, "legacy_api_accounting_inconsistent");
    }
    requireThat(!this.storage.sql.exec("SELECT day FROM api_usage WHERE day>=? LIMIT 1", end).toArray()[0], "quota_clock_regressed");
    const used = this.storage.sql.exec<{ a: number; b: number }>(
      "SELECT COALESCE(SUM(a),0) a,COALESCE(SUM(b),0) b FROM api_usage WHERE day>=?", start).one();
    requireThat(used.a + a <= BUDGET_A && used.b + b <= BUDGET_B, "request_budget_exhausted");
    this.storage.sql.exec("INSERT INTO api_usage VALUES(?,?,?) ON CONFLICT(day) DO UPDATE SET a=a+excluded.a,b=b+excluded.b", day,a,b);
    this.storage.sql.exec("DELETE FROM api_usage WHERE day<?", start);
    if (old) this.storage.sql.exec("UPDATE quota SET start=?,end=?,a=?,b=? WHERE singleton=1", start,end,used.a+a,used.b+b);
  }
  private async effect<T>(call: Call, a: number, b: number, operation: () => Promise<T>): Promise<T> {
    requireThat(++this.effects <= MAX_EFFECTS && this.clock() < call.deadline, "effect_budget_or_deadline");
    this.storage.transactionSync(() => this.spend(a,b));
    await this.storage.sync();
    requireThat(this.clock() < call.deadline, "deadline_expired");
    return operation();
  }
  private op(turn: string): Operation | undefined {
    return this.storage.sql.exec<Operation>("SELECT * FROM archive_operations WHERE turn=?", turn).toArray()[0];
  }
  private owner(call: Call): Operation | undefined {
    const op = this.op(hexId(call.turn!,32));
    if (op) requireThat(op.conversation === hexId(call.conversation!), "operation_owner_mismatch");
    return op;
  }
  private summary(op?: Operation): Result {
    return op ? { outcome: op.phase === "pending" || op.phase === "deleting" ? "uncertain" : op.phase,
      ...(op.digest ? { digest: op.digest } : {}) } : { outcome: "absent" };
  }
  private validateObject(op: Operation, object: R2Object): void {
    requireThat(object.key === objectKey(op.conversation,op.turn) && object.size === op.size &&
      object.checksums.sha256 && hex(object.checksums.sha256) === op.digest &&
      object.customMetadata?.turn === op.turn && object.customMetadata?.conversation === op.conversation &&
      object.customMetadata?.digest === op.digest && object.storageClass === "Standard", "object_acknowledgement_invalid");
  }
  private acknowledge(op: Operation, object: R2Object): Operation {
    this.validateObject(op,object);
    this.storage.transactionSync(() => {
      const current = this.op(op.turn)!;
      if (current.phase !== "pending") return;
      this.storage.sql.exec("UPDATE archive_meta SET reserved=reserved-?,occupied=occupied+? WHERE singleton=1",op.charge,op.charge);
      this.storage.sql.exec("UPDATE archive_operations SET phase='stored' WHERE turn=?",op.turn);
      this.storage.sql.exec("UPDATE archive_conversations SET touched=? WHERE conversation=?",this.clock(),op.conversation);
    });
    return this.op(op.turn)!;
  }
  private finishDelete(op: Operation): void {
    this.storage.transactionSync(() => {
      if (this.op(op.turn)!.phase !== "deleting") return;
      this.storage.sql.exec("UPDATE archive_meta SET occupied=occupied-? WHERE singleton=1",op.charge);
      this.storage.sql.exec("UPDATE archive_operations SET phase='deleted' WHERE turn=?",op.turn);
      if (!this.storage.sql.exec("SELECT turn FROM archive_operations WHERE conversation=? AND phase IN('begun','pending','stored','deleting') LIMIT 1",op.conversation).toArray()[0]) {
        this.storage.sql.exec("UPDATE archive_conversations SET phase='evicted' WHERE conversation=?",op.conversation);
      }
    });
  }
  private async reconcile(call: Call, op: Operation): Promise<Operation> {
    if (!["pending","deleting"].includes(op.phase)) return op;
    const observed = await this.effect(call,0,1,() => this.env.BLOBS.head(objectKey(op.conversation,op.turn)));
    if (observed && op.phase === "pending") this.acknowledge(op,observed);
    if (!observed && op.phase === "deleting") this.finishDelete(op);
    // A negative HEAD never proves a submitted PUT cannot arrive later.
    await this.storage.sync(); return this.op(op.turn)!;
  }
  private async bootstrap(call: Call): Promise<Result> {
    const meta = this.meta();
    if (meta.ready) return { outcome: "ready", protected_bytes: meta.floor };
    const page = await this.effect(call,1,0,() => this.env.BLOBS.list({limit:1000,...(meta.cursor ? {cursor:meta.cursor} : {})}));
    this.storage.transactionSync(() => {
      this.bounds(); requireThat(this.meta().cursor === meta.cursor, "bootstrap_cursor_changed");
      for (const object of page.objects) {
        requireThat(object.storageClass === "Standard" && object.key.length <= 1024 &&
          Number.isSafeInteger(object.size) && object.size >= 0, "invalid_bootstrap_object");
        const prior = this.storage.sql.exec<{ size: number; etag: string }>("SELECT size,etag FROM archive_inventory WHERE key=?",object.key).toArray()[0];
        if (prior) requireThat(prior.size === object.size && prior.etag === object.etag, "bootstrap_object_changed");
        else this.storage.sql.exec("INSERT INTO archive_inventory VALUES(?,?,?)",object.key,object.size,object.etag);
      }
      const totals = this.storage.sql.exec<{ bytes: number; n: number }>("SELECT COALESCE(SUM(size+1024),0) bytes,COUNT(*) n FROM archive_inventory").one();
      requireThat(totals.n <= MAX_ROWS && totals.bytes <= this.limit, "bootstrap_capacity_exceeded");
      if (page.truncated) {
        requireThat(page.cursor && page.cursor !== meta.cursor, "invalid_bootstrap_cursor");
        this.storage.sql.exec("UPDATE archive_meta SET cursor=? WHERE singleton=1",page.cursor);
      } else {
        const legacy = this.legacy();
        const floor = Math.max(totals.bytes, legacy ? legacy.occupied+legacy.reserved : 0);
        requireThat(floor <= this.limit, "legacy_capacity_exceeded");
        this.storage.sql.exec("UPDATE archive_meta SET floor=?,ready=1,cursor=NULL WHERE singleton=1",floor);
      }
    });
    await this.storage.sync();
    return { outcome: this.meta().ready ? "ready" : "bootstrapping", protected_bytes: this.meta().floor };
  }
  private begin(call: Call): Result {
    const old = this.owner(call); if (old) return this.summary(old);
    this.storage.transactionSync(() => {
      this.bounds();
      const count = this.storage.sql.exec<{ n: number }>("SELECT COUNT(*) n FROM archive_operations").one().n;
      requireThat(count < MAX_ROWS, "operation_metadata_full");
      const conversation = this.storage.sql.exec<Conversation>("SELECT * FROM archive_conversations WHERE conversation=?",call.conversation!).toArray()[0];
      requireThat(conversation?.phase !== "deleting", "conversation_retiring");
      this.storage.sql.exec("INSERT INTO archive_conversations VALUES(?,'active',?) ON CONFLICT(conversation) DO UPDATE SET phase='active',touched=excluded.touched",call.conversation!,this.clock());
      this.storage.sql.exec("INSERT INTO archive_operations VALUES(?,?,'begun','',0,0,?)",call.turn!,call.conversation!,this.clock());
    });
    return { outcome: "begun" };
  }
  private async evictOne(call: Call): Promise<boolean> {
    // Finish already-fenced conversations before choosing another. Open begins
    // have no automatic expiry: a crashed publisher cannot prove inactivity.
    let conversation = this.storage.sql.exec<Conversation>(
      "SELECT * FROM archive_conversations WHERE phase='deleting' ORDER BY touched,conversation LIMIT 1").toArray()[0];
    if (!conversation) conversation = this.storage.sql.exec<Conversation>(
      `SELECT c.* FROM archive_conversations c WHERE c.phase='active' AND c.touched<=?
       AND NOT EXISTS(SELECT 1 FROM archive_operations o WHERE o.conversation=c.conversation AND o.phase IN('begun','pending'))
       AND EXISTS(SELECT 1 FROM archive_operations o WHERE o.conversation=c.conversation AND o.phase='stored')
       ORDER BY c.touched,c.conversation LIMIT 1`,this.clock()-QUIET_MS).toArray()[0];
    if (!conversation) return false;
    this.storage.transactionSync(() => this.storage.sql.exec("UPDATE archive_conversations SET phase='deleting' WHERE conversation=?",conversation!.conversation));
    await this.storage.sync();
    const uncertain = this.storage.sql.exec<Operation>("SELECT * FROM archive_operations WHERE conversation=? AND phase='deleting' ORDER BY created,turn LIMIT 1",conversation.conversation).toArray()[0];
    if (uncertain) {
      const status = await this.reconcile(call,uncertain);
      // Never replay an uncertain DELETE, including when HEAD still sees it.
      if (status.phase !== "deleted") return false;
      return true;
    }
    const candidate = this.storage.sql.exec<Operation>("SELECT * FROM archive_operations WHERE conversation=? AND phase='stored' ORDER BY created,turn LIMIT 1",conversation.conversation).toArray()[0];
    if (!candidate) {
      this.storage.sql.exec("UPDATE archive_conversations SET phase='evicted' WHERE conversation=?",conversation.conversation);
      await this.storage.sync(); return true;
    }
    this.storage.sql.exec("UPDATE archive_operations SET phase='deleting' WHERE turn=?",candidate.turn);
    await this.storage.sync();
    try { await this.effect(call,0,0,() => this.env.BLOBS.delete(objectKey(candidate.conversation,candidate.turn))); }
    catch { return false; }
    this.finishDelete(candidate); await this.storage.sync(); return true;
  }
  private async put(call: Call): Promise<Result> {
    requireThat(call.body instanceof ArrayBuffer, "missing_record");
    validateTurn(call.body,call.conversation!,call.turn!);
    const hash = await digest(call.body); let op = this.owner(call);
    requireThat(op, "begin_required");
    if (op.digest) requireThat(op.digest === hash && op.size === call.body.byteLength, "operation_identity_reused");
    if (op.phase !== "begun") {
      return this.summary(await this.reconcile(call,op));
    }
    const charge = call.body.byteLength+MARGIN;
    if (!op.digest) {
      this.storage.sql.exec("UPDATE archive_operations SET digest=?,size=?,charge=? WHERE turn=?",hash,call.body.byteLength,charge,op.turn);
      await this.storage.sync(); op=this.owner(call)!;
    }
    while (this.meta().floor+this.meta().occupied+this.meta().reserved+charge > this.limit ||
      this.storage.sql.exec("SELECT conversation FROM archive_conversations WHERE phase='deleting' LIMIT 1").toArray()[0]) {
      if (this.effects >= MAX_EFFECTS-1 || !(await this.evictOne(call))) return { outcome: "held" };
    }
    this.storage.transactionSync(() => {
      const current = this.owner(call)!;
      requireThat(current.phase === "begun", "operation_phase_changed");
      this.storage.sql.exec("UPDATE archive_meta SET reserved=reserved+? WHERE singleton=1",charge);
      this.storage.sql.exec("UPDATE archive_operations SET phase='pending',digest=?,size=?,charge=? WHERE turn=?",hash,call.body!.byteLength,charge,op!.turn);
    });
    await this.storage.sync(); op = this.owner(call)!;
    try {
      const observed = await this.effect(call,1,0,() => this.env.BLOBS.put(objectKey(op!.conversation,op!.turn),call.body!,{
        onlyIf: new Headers({"If-None-Match":"*"}),sha256:hash,storageClass:"Standard",
        httpMetadata:{contentType:"application/json",cacheControl:"no-store"},
        customMetadata:{conversation:op!.conversation,turn:op!.turn,digest:hash},
      }));
      if (observed) this.acknowledge(op,observed);
      else return this.summary(await this.reconcile(call,op));
    } catch { return { outcome: "uncertain" }; }
    await this.storage.sync(); return this.summary(this.owner(call));
  }
  private missingSchema(error: unknown): boolean {
    return this.env.ARCHIVE_SCHEMA_INITIALIZED === "2" && error instanceof Error &&
      /no such table:/.test(error.message);
  }
  /** Only effectful operations share the projection queue. Local admission is transactional. */
  async handle(call: Call): Promise<Result> {
    try { return await this.handleOnce(call); }
    catch (error) {
      if (!this.missingSchema(error)) throw error;
      this.initialize(true);
      return this.handleOnce(call);
    }
  }
  private async handleOnce(call: Call): Promise<Result> {
    if (!LOCAL_SESSION_ACTIONS.has(call.action)) this.effects=0; this.admit(call); await this.storage.sync();
    if (call.action === "bootstrap") return this.bootstrap(call);
    const meta = this.meta();
    if (call.action === "health") return { outcome: meta.ready ? "ready" : "bootstrapping", protected_bytes:meta.floor,occupied_bytes:meta.occupied,reserved_bytes:meta.reserved,capacity_bytes:CAPACITY };
    if (call.action.startsWith("session_")) {
      requireThat(meta.ready===1,"bootstrap_required");
      if (call.action==="session_health") return {...this.sessions.health(),occupied_bytes:meta.occupied,reserved_bytes:meta.reserved,protected_bytes:meta.floor};
      if (call.action==="session_list") {
        const value=JSON.parse(new TextDecoder().decode(call.body)) as {after?:string};
        requireThat(typeof value.after==="string" && Object.keys(value).length===1,"invalid_session_cursor");
        return this.sessions.list(value.after);
      }
      hexId(call.conversation!);
      if (call.action==="session_touch") {
        const value=JSON.parse(new TextDecoder().decode(call.body)) as {remaining_ms:number};
        requireThat(Object.keys(value).length===1,"invalid_idle_activity");
        return this.sessions.touch(call.conversation!,value.remaining_ms);
      }
      if (call.action==="session_flush") return this.sessions.flush(call.conversation!);
      if (call.action==="session_read") return this.sessions.read(call.conversation!);
      if (call.action==="session_download") return this.sessions.download(call.conversation!);
      hexId(call.turn!,32);hexId(call.event!,32);
      if (call.action==="session_event_status") {
        const row=this.storage.sql.exec<{digest:string;conversation:string;turn:string;ordinal:number}>("SELECT digest,conversation,turn,ordinal FROM session_v2_events WHERE event=?",call.event!).toArray()[0];
        requireThat(!row || (row.conversation===call.conversation && row.turn===call.turn),"event_owner_mismatch");
        await this.storage.sync();
        return row?{outcome:"accepted",digest:row.digest,revision:row.ordinal}:{outcome:"absent"};
      }
      return this.sessions.accept(call.body!,call.conversation!,call.turn!,call.event!);
    }
    requireThat(meta.ready === 1, "bootstrap_required"); hexId(call.conversation!);hexId(call.turn!,32);
    let result: Result;
    switch (call.action) {
      case "begin": result=this.begin(call);break;
      case "put": return this.put(call);
      case "abort": {
        const op=this.owner(call);
        if (op?.phase === "begun") this.storage.transactionSync(() => {
          this.storage.sql.exec("UPDATE archive_operations SET phase='aborted' WHERE turn=?",op.turn);
          this.storage.sql.exec("UPDATE archive_conversations SET touched=? WHERE conversation=?",this.clock(),op.conversation);
        });
        result=this.summary(this.owner(call));break;
      }
      case "status": {
        const op=this.owner(call); return op ? this.summary(await this.reconcile(call,op)) : this.summary();
      }
      default: throw new Hold("invalid_action");
    }
    await this.storage.sync(); return result;
  }
  async scheduleSessionRecovery(): Promise<void> {await this.sessions.schedule(this.clock()+60_000);}
  async recoverSessions(): Promise<void> {
    this.effects=0;
    checkConfig(this.env,this.env.CF_VERSION_METADATA.id,this.clock());
    if (this.meta().ready) await this.sessions.recover();
  }
}
