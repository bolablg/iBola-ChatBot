import { DurableObject } from "cloudflare:workers";
import { Identity, respond, signingKey, verifyRequest } from "./auth";
import { ArchiveLedger, type Call, type Result } from "./ledger";
import { ArchiveEnv, MAX_TURN, checkConfig, digest, integer, requireThat } from "./policy";

export interface Env extends ArchiveEnv {
  CAPACITY: DurableObjectNamespace<CapacityCoordinator>;
  AUTH_KEY: string;
  ADMIN_KEY: string;
}

/** Same class and singleton name as the previous deployment. Keep namespace IDs
 * and the original v1 migration. Never initialize an alternate empty authority. */
export class CapacityCoordinator extends DurableObject<ArchiveEnv> {
  protected ledger: ArchiveLedger;
  constructor(ctx: DurableObjectState, env: ArchiveEnv) {
    super(ctx,env); this.ledger=new ArchiveLedger(ctx.storage,env);
    ctx.blockConcurrencyWhile(async () => this.ledger.initialize());
  }
  async handle(call: Call): Promise<Result> {
    return this.ctx.blockConcurrencyWhile(async () => {
      try { return await this.ledger.handle(call); }
      catch { return { outcome:"uncertain" }; }
    });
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

async function readBody(request: Request, deadline: number): Promise<ArrayBuffer> {
  const length=request.headers.get("Content-Length");
  if (length !== null) requireThat(integer(length) <= MAX_TURN,"body_too_large");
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
      total+=item.value.byteLength; requireThat(total<=MAX_TURN,"body_too_large"); chunks.push(item.value);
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
    let action: Call["action"];
    if (bootstrap) action="bootstrap";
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
      if (bootstrap) requireThat(env.ADMIN_KEY !== env.AUTH_KEY,"admin_key_must_be_distinct");
      key=await signingKey(bootstrap ? env.ADMIN_KEY : env.AUTH_KEY);
      if (!(await verifyRequest(key,identity,Date.now()))) return closed();
    } catch {return closed();}
    try {
      requireThat(!request.headers.has("Content-Encoding"),"unsupported_encoding");
      if (action==="put") requireThat(request.headers.get("Content-Type")==="application/json","unsupported_content_type");
      const body=await readBody(request,integer(identity.deadline));
      requireThat(await digest(body)===identity.bodyHash && (action==="put" || !body.byteLength),"body_mismatch");
      const left=integer(identity.deadline)-Date.now();
      requireThat(left>0,"deadline_expired");
      const actor=env.CAPACITY.getByName("bucket-capacity-v1",{retry:{maxRetries:0,timeoutMs:Math.min(5000,left)}});
      const result=await actor.handle({action,version:identity.version,nonce:identity.nonce,
        deadline:integer(identity.deadline),conversation:route?.[1],turn:route?.[2],body});
      return respond(key,identity,["uncertain","held"].includes(result.outcome)?503:200,result);
    } catch {return respond(key,identity,503,{outcome:"uncertain"});}
  },
};
