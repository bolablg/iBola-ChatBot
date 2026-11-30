import { env, runInDurableObject, reset, abortAllDurableObjects } from "cloudflare:test";
import { beforeEach,describe,expect,it } from "vitest";
import { VERSION } from "./fixture-worker";
import { CAPACITY,DAY,MARGIN,QUIET_MS,BUDGET_A,objectKey,digest } from "../src/policy";
import type { Call } from "../src/ledger";

const nonce=()=>Array.from(crypto.getRandomValues(new Uint8Array(32)),b=>b.toString(16).padStart(2,"0")).join("");
const turn=()=>crypto.randomUUID().replaceAll("-","");
const conversation=()=>nonce();
const actor=()=>env.CAPACITY.getByName(crypto.randomUUID());
const bytes=(text:string)=>new TextEncoder().encode(text).buffer;
type Stub=ReturnType<typeof actor>;
function record(owner:string,id:string,question="What can the candidate do?"):ArrayBuffer {
  return bytes(JSON.stringify({schema_version:1,conversation_id:owner,turn_id:id,
    started_at:"2026-11-30T00:00:00Z",completed_at:"2026-11-30T00:00:01Z",endpoint:"/chat",
    question,answer:"They design data models.",language:"en",agent_type:"professional",
    grounding_checked:true,verification_method:"llm_claim_grounding",retryable:false,cached:false,
    response_time_ms:1000,delivery_observation:"response_prepared",workflow_error_count:0,
    question_redactions:0,answer_redactions:0,text_omitted_reason:null,omitted_evidence_count:0,
    evidence:[{source:"skills.txt",chunk_index:1,retrieval_rank:1,retrieval_score:0.2}]}));
}
async function call(stub:Stub,action:Call["action"],owner?:string,id?:string,body?:ArrayBuffer,now=Date.now(),freshNonce=nonce()) {
  return stub.handle({action,conversation:owner,turn:id,body,version:VERSION,nonce:freshNonce,deadline:now+4900});
}
async function boot(stub:Stub) { return call(stub,"bootstrap"); }
async function write(stub:Stub,owner:string,id:string,now=Date.now(),body=record(owner,id)) {
  expect((await call(stub,"begin",owner,id,undefined,now)).outcome).toBe("begun");
  return call(stub,"put",owner,id,body,now);
}
async function meta(stub:Stub) {
  return runInDurableObject(stub,(_instance,state)=>state.storage.sql.exec<{floor:number;occupied:number;reserved:number;ready:number}>("SELECT floor,occupied,reserved,ready FROM archive_meta").one());
}
async function count(stub:Stub,key:string) {
  return runInDurableObject(stub,(_instance,state)=>{
    const row=state.storage.sql.exec<{value:string}>("SELECT value FROM fixture_control WHERE name=?",key).toArray()[0];
    return row ? Number(JSON.parse(row.value)) : 0;
  });
}

describe("durable anonymous conversation archive",()=>{
  beforeEach(async()=>{await reset();});
  it("accounts existing objects before admission and preserves them",async()=>{
    const stub=actor(),key="unrelated-legacy/"+nonce();
    await env.BLOBS.put(key,bytes("old-data"),{storageClass:"Standard"});
    expect((await call(stub,"begin",conversation(),turn())).outcome).toBe("uncertain");
    expect((await boot(stub)).outcome).toBe("ready");
    expect((await meta(stub)).floor).toBeGreaterThanOrEqual(8+MARGIN);
    expect(await env.BLOBS.head(key)).not.toBeNull();
    expect((await write(stub,conversation(),turn())).outcome).toBe("stored");
    expect(await env.BLOBS.head(key)).not.toBeNull();
  });
  it("stores immutable grouped JSON and acknowledges only its exact digest",async()=>{
    const stub=actor();await boot(stub);
    const owner=conversation(),id=turn(),body=record(owner,id);
    expect(await write(stub,owner,id,Date.now(),body)).toEqual({outcome:"stored",digest:await digest(body)});
    expect((await env.BLOBS.get(objectKey(owner,id)))!.size).toBe(body.byteLength);
    expect((await call(stub,"put",owner,id,body)).outcome).toBe("stored");
    expect(await count(stub,"put_calls")).toBe(1);
    expect((await call(stub,"put",owner,id,record(owner,id,"different"))).outcome).toBe("uncertain");
    const q=await meta(stub);expect(q.occupied).toBe(body.byteLength+MARGIN);expect(q.reserved).toBe(0);
  });
  it("fences ownership and requires a prior active begin",async()=>{
    const stub=actor();await boot(stub);
    const owner=conversation(),id=turn();
    expect((await call(stub,"put",owner,id,record(owner,id))).outcome).toBe("uncertain");
    await call(stub,"begin",owner,id);
    expect((await call(stub,"put",conversation(),id,record(conversation(),id))).outcome).toBe("uncertain");
    expect(await count(stub,"put_calls")).toBe(0);
    expect((await call(stub,"abort",owner,id)).outcome).toBe("aborted");
    expect((await call(stub,"put",owner,id,record(owner,id))).outcome).toBe("aborted");
  });
  it.each(["before","after"])("reconciles an uncertain PUT %s the provider effect without resubmitting",async(when)=>{
    const stub=actor();await boot(stub);
    const owner=conversation(),id=turn(),body=record(owner,id);
    await stub.controls({fault:"put:"+when});
    expect((await write(stub,owner,id)).outcome).toBe("uncertain");
    expect((await meta(stub)).reserved).toBe(body.byteLength+MARGIN);
    await stub.reopenLedger();
    expect((await call(stub,"status",owner,id)).outcome).toBe(when==="after"?"stored":"uncertain");
    await call(stub,"put",owner,id,body);
    expect(await count(stub,"put_calls")).toBe(1);
    const q=await meta(stub);expect(q.reserved).toBe(when==="before"?body.byteLength+MARGIN:0);
    expect(q.occupied+q.reserved).toBe(body.byteLength+MARGIN);
  });
  it("serializes concurrent publishers without exceeding occupied plus reserved capacity",async()=>{
    const stub=actor();await boot(stub);
    const owner=conversation(),a=turn(),b=turn(),charge=record(owner,a).byteLength+MARGIN;
    await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec("UPDATE archive_meta SET floor=?",CAPACITY-charge));
    await Promise.all([call(stub,"begin",owner,a),call(stub,"begin",owner,b)]);
    const results=await Promise.all([call(stub,"put",owner,a,record(owner,a)),call(stub,"put",owner,b,record(owner,b))]);
    expect(results.filter(r=>r.outcome==="stored")).toHaveLength(1);
    expect(results.filter(r=>r.outcome==="held")).toHaveLength(1);
    const q=await meta(stub);expect(q.floor+q.occupied+q.reserved).toBe(CAPACITY);
    expect(await count(stub,"put_calls")).toBe(1);
  });
  it("evicts the oldest completed conversation, preserves active and legacy data, and permits a new retained segment",async()=>{
    const stub=actor();await boot(stub);
    const first=conversation(),second=conversation(),fresh=conversation(),a=turn(),b=turn(),c=turn();
    let now=Date.now();await stub.controls({clock:now});
    await write(stub,first,a,now);now+=1000;await stub.controls({clock:now});await write(stub,second,b,now);
    const charge=record(fresh,c).byteLength+MARGIN;
    await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec("UPDATE archive_meta SET floor=?",CAPACITY-2*charge));
    now+=QUIET_MS+1000;await stub.controls({clock:now});
    expect((await write(stub,fresh,c,now)).outcome).toBe("stored");
    expect(await env.BLOBS.head(objectKey(first,a))).toBeNull();
    expect(await env.BLOBS.head(objectKey(second,b))).not.toBeNull();
    expect((await call(stub,"put",first,a,record(first,a),now)).outcome).toBe("deleted");
    expect((await call(stub,"begin",first,turn(),undefined,now)).outcome).toBe("begun");
    expect((await meta(stub)).floor).toBe(CAPACITY-2*charge);
  });
  it("protects open begins even after long generation or publisher loss",async()=>{
    const stub=actor();await boot(stub);
    const owner=conversation(),id=turn();let now=Date.now();await stub.controls({clock:now});await write(stub,owner,id,now);
    await call(stub,"begin",owner,turn(),undefined,now);
    const charge=record(owner,id).byteLength+MARGIN;
    await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec("UPDATE archive_meta SET floor=?",CAPACITY-charge));
    now+=QUIET_MS+1000;await stub.controls({clock:now});
    expect((await write(stub,conversation(),turn(),now)).outcome).toBe("held");
    expect(await env.BLOBS.head(objectKey(owner,id))).not.toBeNull();
  });
  it.each(["before","after"])("never repeats an uncertain DELETE %s the effect or frees bytes from a positive HEAD",async(when)=>{
    const stub=actor();await boot(stub);let now=Date.now();await stub.controls({clock:now});
    const owner=conversation(),id=turn();await write(stub,owner,id,now);
    const charge=record(owner,id).byteLength+MARGIN;
    await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec("UPDATE archive_meta SET floor=?",CAPACITY-charge));
    now+=QUIET_MS+1000;await stub.controls({clock:now,fault:"delete:"+when});
    const nextOwner=conversation(),nextId=turn();expect((await write(stub,nextOwner,nextId,now)).outcome).toBe("held");
    await stub.reopenLedger();
    const result=await call(stub,"put",nextOwner,nextId,record(nextOwner,nextId),now);
    expect(result.outcome).toBe(when==="after"?"stored":"held");
    expect(await count(stub,"delete_calls")).toBe(1);
    const q=await meta(stub);expect(q.floor+q.occupied+q.reserved).toBe(CAPACITY);
  });
  it("rejects nonce replay and clock regression before any second effect",async()=>{
    const stub=actor();await boot(stub);const n=nonce(),now=Date.now();await stub.controls({clock:now});
    expect((await call(stub,"health",undefined,undefined,undefined,now,n)).outcome).toBe("ready");
    expect((await call(stub,"health",undefined,undefined,undefined,now,n)).outcome).toBe("uncertain");
    await stub.controls({clock:now-1});
    expect((await call(stub,"health",undefined,undefined,undefined,now-1)).outcome).toBe("uncertain");
  });
  it("retains existing request costs and stops before a further R2 attempt",async()=>{
    const stub=actor();await boot(stub);
    await runInDurableObject(stub,(_i,state)=>{
      const day=Math.floor(Date.now()/DAY)*DAY;
      state.storage.sql.exec("INSERT INTO api_usage VALUES(?,?,0) ON CONFLICT(day) DO UPDATE SET a=?",day,BUDGET_A,BUDGET_A);
    });
    const owner=conversation(),id=turn();expect((await write(stub,owner,id)).outcome).toBe("uncertain");
    expect(await count(stub,"put_calls")).toBe(0);
    expect((await meta(stub)).reserved).toBe(record(owner,id).byteLength+MARGIN);
  });

  it("checkpoints paginated bootstrap accounting and never doubles a retried page",async()=>{
    const stub=actor(),prefix="legacy-page/"+nonce();
    for(let i=0;i<3;i++) await env.BLOBS.put(prefix+"/"+i,bytes("old"),{storageClass:"Standard"});
    await stub.controls({page_size:1,fault:"list:after"});
    expect((await boot(stub)).outcome).toBe("uncertain");
    expect((await meta(stub)).ready).toBe(0);
    await stub.reopenLedger();
    let result=await boot(stub);
    for(let i=0;i<10 && result.outcome==="bootstrapping";i++) result=await boot(stub);
    expect(result.outcome).toBe("ready");
    const q=await meta(stub);expect(q.floor).toBe(3*(3+MARGIN));
    expect((await boot(stub)).protected_bytes).toBe(q.floor);
    expect(await count(stub,"list_calls")).toBe(4);
  });
  it("preserves the prior rolling usage ledger and its unresolved legacy byte floor",async()=>{
    const stub=actor(),now=Date.now(),day=Math.floor(now/DAY)*DAY;
    // Fictional legacy accounting matches the deployed table/phase semantics.
    await runInDurableObject(stub,(_i,state)=>{
      state.storage.sql.exec("CREATE TABLE quota(singleton INTEGER PRIMARY KEY,occupied INTEGER,reserved INTEGER,start INTEGER,end INTEGER,a INTEGER,b INTEGER,policy TEXT)");
      state.storage.sql.exec("CREATE TABLE objects(phase TEXT,charge INTEGER)");
      state.storage.sql.exec("INSERT INTO objects VALUES('pending',5000),('uploaded',3000)");
      state.storage.sql.exec("INSERT INTO quota VALUES(1,3000,5000,?,?,17,23,'rolling-35-utc-days-v1')",day-34*DAY,day+DAY);
      state.storage.sql.exec("INSERT INTO api_usage VALUES(?,17,23)",day);
    });
    await stub.controls({clock:now});expect((await boot(stub)).outcome).toBe("ready");
    expect((await meta(stub)).floor).toBe(8000);
    await write(stub,conversation(),turn(),now);
    const counters=await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec<{a:number;b:number;occupied:number;reserved:number}>("SELECT a,b,occupied,reserved FROM quota").one());
    expect(counters).toEqual({a:19,b:23,occupied:3000,reserved:5000});
  });
  it("holds inconsistent legacy counters instead of resetting them",async()=>{
    const stub=actor(),day=Math.floor(Date.now()/DAY)*DAY;
    await runInDurableObject(stub,(_i,state)=>{
      state.storage.sql.exec("CREATE TABLE quota(singleton INTEGER PRIMARY KEY,occupied INTEGER,reserved INTEGER,start INTEGER,end INTEGER,a INTEGER,b INTEGER,policy TEXT)");
      state.storage.sql.exec("INSERT INTO quota VALUES(1,0,0,?,?,90,0,'rolling-35-utc-days-v1')",day-34*DAY,day+DAY);
    });
    expect((await boot(stub)).outcome).toBe("uncertain");
    expect(await count(stub,"list_calls")).toBe(0);
    expect((await meta(stub)).ready).toBe(0);
  });
  it("keeps whole-conversation retirement ahead of new writes",async()=>{
    const stub=actor();await boot(stub);const owner=conversation(),a=turn(),b=turn();
    let now=Date.now();await stub.controls({clock:now});await write(stub,owner,a,now);await write(stub,owner,b,now);
    const fresh=conversation(),id=turn(),charge=record(fresh,id).byteLength+MARGIN;
    await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec("UPDATE archive_meta SET floor=?",CAPACITY-2*charge));
    now+=QUIET_MS+1000;await stub.controls({clock:now});
    expect((await write(stub,fresh,id,now)).outcome).toBe("stored");
    expect(await env.BLOBS.head(objectKey(owner,a))).toBeNull();
    expect(await env.BLOBS.head(objectKey(owner,b))).toBeNull();
    expect((await meta(stub)).occupied).toBe(charge);
  });
  it("persists acknowledgements and replay protection across an actual isolate restart",async()=>{
    const stub=actor();await boot(stub);const owner=conversation(),id=turn(),used=nonce();
    await write(stub,owner,id);await call(stub,"health",undefined,undefined,undefined,Date.now(),used);
    const savedId=stub.id;
    await abortAllDurableObjects();
    const restarted=env.CAPACITY.get(savedId);
    expect((await call(restarted,"status",owner,id)).outcome).toBe("stored");
    expect((await call(restarted,"health",undefined,undefined,undefined,Date.now(),used)).outcome).toBe("uncertain");
    expect(await count(restarted,"put_calls")).toBe(1);
  });
  it("bounds daily platform calls without issuing another R2 effect",async()=>{
    const stub=actor();await boot(stub);const day=Math.floor(Date.now()/DAY)*DAY;
    await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec("UPDATE archive_daily SET calls=5000 WHERE day=?",day));
    expect((await call(stub,"begin",conversation(),turn())).outcome).toBe("uncertain");
    expect(await count(stub,"put_calls")).toBe(0);
  });
  it("does not admit archives with an incompatible actor version",async()=>{
    const stub=actor();
    expect((await stub.handle({action:"bootstrap",version:"00000000-0000-4000-8000-000000000002",nonce:nonce(),deadline:Date.now()+4900})).outcome).toBe("uncertain");
    expect(await count(stub,"list_calls")).toBe(0);
  });
});
