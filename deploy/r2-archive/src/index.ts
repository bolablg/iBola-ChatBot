import { DurableObject } from "cloudflare:workers";
import { Identity, respond, respondStream, signingKey, verifyRequest } from "./auth";
import { ArchiveLedger, LOCAL_SESSION_ACTIONS, type Call, type Result } from "./ledger";
import { ArchiveEnv, Hold, MAX_TURN, checkConfig, digest, integer, requireThat } from "./policy";
import { MAX_EVENT_BYTES } from "./sessions";

export interface Env extends ArchiveEnv {
  CAPACITY: DurableObjectNamespace<CapacityCoordinator>;
  AUTH_KEY: string;
  ADMIN_KEY: string;
  OWNER_KEY: string;
  SESSION_AUTH_KEY?: string;
}

/** Same class and singleton name as the previous deployment. Keep namespace IDs
 * and the original v1 migration. Never initialize an alternate empty authority. */
export class CapacityCoordinator extends DurableObject<ArchiveEnv> {
  protected ledger: ArchiveLedger;
  private serial: Promise<void> = Promise.resolve();
  constructor(ctx: DurableObjectState, env: ArchiveEnv) {
    super(ctx,env); this.ledger=new ArchiveLedger(ctx.storage,env);
    ctx.blockConcurrencyWhile(async () => this.ledger.initialize());
  }
  async handle(call: Call): Promise<Result> {
    const execute=async () => {
      try { return await this.ledger.handle(call); }
      catch(error) { return call.action.startsWith("session_") && error instanceof Hold ?
        {outcome:"held",reason:error.code} : { outcome:"uncertain" }; }
    };
    if (LOCAL_SESSION_ACTIONS.has(call.action)) return execute();
    const operation=this.serial.then(execute);
    this.serial=operation.then(()=>undefined,()=>undefined);
    return operation;
  }
  async alarm(): Promise<void> {
    const operation=this.serial.then(async()=>{
      try {await this.ledger.recoverSessions();}
      catch {await this.ledger.scheduleSessionRecovery();}
    });
    this.serial=operation.then(()=>undefined,()=>undefined);
    await operation;
  }
}

/** Preserve the old class/namespace and its contents, without keeping unused
 * serving-session RPCs active. This app does not read visitor history from R2. */
export class StateCoordinator extends DurableObject<ArchiveEnv> {
  async fetch(): Promise<Response> { return new Response(null,{status:404}); }
}

function closed(): Response {
  return new Response(null,{status:404,headers:{"Cache-Control":"no-store"}});
}

async function readBody(request: Request, deadline: number, maximum=MAX_TURN): Promise<ArrayBuffer> {
  const length=request.headers.get("Content-Length");
  if (length !== null) requireThat(integer(length) <= maximum,"body_too_large");
  if (!request.body) return new ArrayBuffer(0);
  const reader=request.body.getReader(); const chunks: Uint8Array[]=[];
  let total=0,timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const timeout=new Promise<never>((_resolve,reject) => {
      timer=setTimeout(() => reject(new Error("body_deadline")),Math.max(0,deadline-Date.now()));
    });
    while (true) {
      const item=await Promise.race([reader.read(),timeout]);
      if (item.done) break;
      total+=item.value.byteLength; requireThat(total<=maximum,"body_too_large"); chunks.push(item.value);
    }
    if (length !== null) requireThat(total===integer(length),"body_length_mismatch");
    const body=new Uint8Array(total);let position=0;
    for (const chunk of chunks) {body.set(chunk,position);position+=chunk.byteLength;}
    return body.buffer;
  } finally {
    if (timer !== undefined) clearTimeout(timer);
    void reader.cancel().catch(() => undefined);reader.releaseLock();
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url=new URL(request.url);
    if (url.protocol!=="https:" || url.search || url.hash) return closed();
    const route=/^\/v1\/archives\/([a-f0-9]{64})\/([a-f0-9]{32})(?:\/(begin|status))?$/.exec(url.pathname);
    const bootstrap=url.pathname==="/v1/archive-bootstrap" && request.method==="POST";
    const health=url.pathname==="/v1/archive-health" && request.method==="GET";
    const eventRoute=/^\/v2\/archive\/events\/([a-f0-9]{64})\/([a-f0-9]{32})\/([a-f0-9]{32})(\/status)?$/.exec(url.pathname);
    const sessionRoute=/^\/v2\/archive\/sessions\/([a-f0-9]{64})(\/(?:flush|download|activity))?$/.exec(url.pathname);
    const ownerList=url.pathname==="/v2/archive/sessions" && request.method==="POST";
    const ownerHealth=url.pathname==="/v2/archive/health" && request.method==="GET";
    const ownerRead=!!sessionRoute && !sessionRoute[2] && request.method==="GET";
    const ownerDownload=sessionRoute?.[2]==="/download" && request.method==="GET";
    let action: Call["action"];
    if (ownerList) action="session_list";
    else if (ownerDownload) action="session_download";
    else if (ownerHealth) action="session_health";
    else if (ownerRead) action="session_read";
    else if (sessionRoute?.[2]==="/activity" && request.method==="POST") action="session_touch";
    else if (sessionRoute?.[2]==="/flush" && request.method==="POST") action="session_flush";
    else if (eventRoute?.[4] && request.method==="GET") action="session_event_status";
    else if (eventRoute && !eventRoute[4] && request.method==="PUT") action="session_event";
    else if (bootstrap) action="bootstrap";
    else if (health) action="health";
    else if (route?.[3]==="begin" && request.method==="POST") action="begin";
    else if (route?.[3]==="begin" && request.method==="DELETE") action="abort";
    else if (route?.[3]==="status" && request.method==="GET") action="status";
    else if (route && !route[3] && request.method==="PUT") action="put";
    else return closed();
    let identity: Identity,key: CryptoKey;
    try {
      const header=(name: string): string => {
        const value=request.headers.get(name);requireThat(value!==null,"missing_authentication");return value;
      };
      identity={version:header("X-Archive-Version"),method:request.method,path:url.pathname,
        timestamp:header("X-Archive-Timestamp"),deadline:header("X-Archive-Deadline"),
        nonce:header("X-Archive-Nonce"),bodyHash:header("X-Archive-Content-Sha256"),signature:header("X-Archive-Signature")};
      checkConfig(env,identity.version,Date.now());
      const ingest=action.startsWith("session_") ? env.SESSION_AUTH_KEY??env.AUTH_KEY : env.AUTH_KEY;
      if (bootstrap) requireThat(env.ADMIN_KEY !== env.AUTH_KEY && env.ADMIN_KEY!==env.SESSION_AUTH_KEY,"admin_key_must_be_distinct");
      if (ownerRead || ownerDownload || ownerList || ownerHealth) requireThat(env.OWNER_KEY!==env.AUTH_KEY && env.OWNER_KEY!==env.SESSION_AUTH_KEY && env.OWNER_KEY!==env.ADMIN_KEY,"owner_key_must_be_distinct");
      key=await signingKey(bootstrap ? env.ADMIN_KEY : ownerRead || ownerDownload || ownerList || ownerHealth ? env.OWNER_KEY : ingest);
      if (!(await verifyRequest(key,identity,Date.now()))) return closed();
    } catch {return closed();}
    try {
      requireThat(!request.headers.has("Content-Encoding"),"unsupported_encoding");
      if (["put","session_event","session_touch","session_list"].includes(action)) requireThat(request.headers.get("Content-Type")==="application/json","unsupported_content_type");
      const body=await readBody(request,integer(identity.deadline),action.startsWith("session_")?MAX_EVENT_BYTES:MAX_TURN);
      requireThat(await digest(body)===identity.bodyHash && (["put","session_event","session_touch","session_list"].includes(action) || !body.byteLength),"body_mismatch");
      const left=integer(identity.deadline)-Date.now();
      requireThat(left>0,"deadline_expired");
      const actor=env.CAPACITY.getByName("bucket-capacity-v1",{retry:{maxRetries:0,timeoutMs:Math.min(5000,left)}});
      const result=await actor.handle({action,version:identity.version,nonce:identity.nonce,
        deadline:integer(identity.deadline),conversation:eventRoute?.[1]??sessionRoute?.[1]??route?.[1],
        turn:eventRoute?.[2]??route?.[2],event:eventRoute?.[3],body});
      if (ownerDownload && result.outcome==="materialized") {
        requireThat(result.stream instanceof ReadableStream && typeof result.digest==="string" && typeof result.size==="number","download_stream_unavailable");
        return respondStream(key,identity,{body:result.stream,digest:result.digest,size:result.size});
      }
      return respond(key,identity,(["uncertain","held"].includes(result.outcome) || (ownerDownload && result.outcome!=="materialized"))?503:200,result);
    } catch {return respond(key,identity,503,{outcome:"uncertain"});}
  },
};
