import {env,reset,runInDurableObject,abortAllDurableObjects} from "cloudflare:test";
import {beforeEach,describe,expect,it} from "vitest";
import {VERSION} from "./fixture-worker";
import {CAPACITY,MARGIN,MAX_ROWS,SESSION_IDLE_MS} from "../src/policy";
import {SESSION_PREFIX,validateEvent} from "../src/sessions";
import type {Call} from "../src/ledger";

const id=()=>crypto.randomUUID().replaceAll("-","");
const opaque=()=>id()+id();
const bytes=(value:unknown)=>new TextEncoder().encode(JSON.stringify(value)).buffer;
const actor=()=>env.CAPACITY.getByName(crypto.randomUUID());
type Stub=ReturnType<typeof actor>;
function event(conversation:string,turn:string,index:number,kind="request",payload:object={question:"What can this candidate do?",endpoint:"/ask-agentic"}) {
  return {schema_version:2,conversation_id:conversation,turn_id:turn,event_id:id(),index,kind,
    timestamp:"2026-12-03T20:00:00Z",payload};
}
async function call(stub:Stub,action:Call["action"],conversation?:string,turn?:string,body?:ArrayBuffer,event?:string) {
  return stub.handle({action,conversation,turn,event,body,version:VERSION,nonce:opaque(),deadline:(await stub.now())+4900});
}
async function submit(stub:Stub,value:ReturnType<typeof event>) {
  return call(stub,"session_event",value.conversation_id,value.turn_id,bytes(value),value.event_id);
}
async function flushIdle(stub:Stub,conversation:string) {
  await stub.advanceClock(SESSION_IDLE_MS+1);
  return call(stub,"session_flush",conversation);
}
async function document(conversation:string) {
  const object=await env.BLOBS.get(SESSION_PREFIX+conversation+".json");expect(object).not.toBeNull();
  return JSON.parse(await object!.text());
}
describe("complete session JSON archives",()=>{
  beforeEach(async()=>{await reset();});
  it("counts only committed new events across concurrent admissions, retries and restarts",async()=>{
    const stub=actor(),conversation=opaque(),a=event(conversation,id(),0),b=event(conversation,id(),0);
    await call(stub,"bootstrap");expect((await call(stub,"session_health")).events).toBe(0);
    expect((await Promise.all([submit(stub,a),submit(stub,b)])).every(result=>result.outcome==="accepted")).toBe(true);
    expect((await call(stub,"session_health")).events).toBe(2);
    const retry=await submit(stub,a);expect(retry.outcome).toBe("accepted");
    expect((await submit(stub,a)).revision).toBe(retry.revision);
    expect((await submit(stub,{...a,payload:{question:"changed",endpoint:"/chat"}})).outcome).toBe("held");
    expect((await submit(stub,event(conversation,a.turn_id,2,"search",{}))).outcome).toBe("held");
    await runInDurableObject(stub,(_i,state)=>{
      expect(()=>state.storage.transactionSync(()=>{
        state.storage.sql.exec(`INSERT INTO session_v2_events
          SELECT ?,conversation,turn,ordinal+100,event_index+100,kind,digest,body
          FROM session_v2_events WHERE event=?`,id(),a.event_id);
        throw new Error("rollback_fixture");
      })).toThrow("rollback_fixture");
    });
    await stub.reopenLedger();expect((await call(stub,"session_health")).events).toBe(2);
    await submit(stub,event(conversation,a.turn_id,1,"search",{}));
    expect((await call(stub,"session_health")).events).toBe(3);
  });
  it("rearms a missing alarm on an exact event retry",async()=>{
    const stub=actor(),conversation=opaque(),first=event(conversation,id(),0);await call(stub,"bootstrap");
    await submit(stub,first);
    await runInDurableObject(stub,(_i,state)=>state.storage.deleteAlarm());
    expect(await runInDurableObject(stub,(_i,state)=>state.storage.getAlarm())).toBeNull();
    expect((await submit(stub,first)).outcome).toBe("accepted");
    expect(await runInDurableObject(stub,(_i,state)=>state.storage.getAlarm())).not.toBeNull();
  });
  it("backfills an existing journal once and keeps legacy SQL writes counted",async()=>{
    const stub=actor(),conversation=opaque(),first=event(conversation,id(),0);
    await call(stub,"bootstrap");await submit(stub,first);
    await submit(stub,event(conversation,first.turn_id,1,"search",{}));
    await runInDurableObject(stub,(_i,state)=>{
      state.storage.sql.exec("DROP TRIGGER session_v2_events_insert_count");
      state.storage.sql.exec("DROP TRIGGER session_v2_events_delete_count");
      state.storage.sql.exec("DROP TABLE session_v2_stats");
    });
    await stub.reopenLedger();await stub.reopenLedger();
    expect((await call(stub,"session_health")).events).toBe(2);
    expect((await submit(stub,first)).revision).toBe(1);
    await runInDurableObject(stub,(_i,state)=>{
      const copied=id();
      state.storage.sql.exec(`INSERT INTO session_v2_events
        SELECT ?,conversation,turn,ordinal+100,event_index+100,kind,digest,body
        FROM session_v2_events WHERE event=?`,copied,first.event_id);
      expect(state.storage.sql.exec<{events:number}>("SELECT events FROM session_v2_stats WHERE singleton=1").one().events).toBe(3);
      state.storage.sql.exec("DELETE FROM session_v2_events WHERE event=?",copied);
    });
    await submit(stub,event(conversation,first.turn_id,2,"search",{}));
    expect((await call(stub,"session_health")).events).toBe(3);
  });
  it("uses the durable count at journal capacity and still accepts exact retries",async()=>{
    const stub=actor(),conversation=opaque(),first=event(conversation,id(),0);await call(stub,"bootstrap");
    await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec("UPDATE session_v2_stats SET events=? WHERE singleton=1",MAX_ROWS-1));
    await stub.reopenLedger();
    expect((await submit(stub,first)).outcome).toBe("accepted");
    expect((await call(stub,"session_health")).events).toBe(MAX_ROWS);
    expect((await submit(stub,event(conversation,first.turn_id,1,"search",{}))).outcome).toBe("held");
    const retry=await submit(stub,first);expect(retry.outcome).toBe("accepted");expect(retry.revision).toBe(1);
    expect((await call(stub,"session_health")).events).toBe(MAX_ROWS);
  });
  it("materializes complete questions, answers, full retrieval and nested metadata into ONE file",async()=>{
    const stub=actor(),conversation=opaque(),turn=id();await call(stub,"bootstrap");
    const request=event(conversation,turn,0);
    const search=event(conversation,turn,1,"search",{query:"candidate architecture",documents:[
      {page_content:"Full first chunk, not a preview.",metadata:{source:"fictional.txt",retrieval_score:0.78,custom:{nested:[1,"two"]}}},
      {page_content:"A chunk later rejected by grading.",metadata:{source:"other.txt",retrieval_score:0.11}}]});
    for (const value of [request,search,event(conversation,turn,2,"node",{node:"grade_documents",state:{graded_documents:[search.payload]}}),
      event(conversation,turn,3,"result",{answer:"They design data models.",grounding_checked:true,provenance:{model:"fixture",code_revision:"abc"}}),
      event(conversation,turn,4,"delivery",{observation:"stream_completed"})]) expect((await submit(stub,value)).outcome).toBe("accepted");
    expect((await flushIdle(stub,conversation)).outcome).toBe("materialized");
    const saved=await document(conversation);expect(saved.revision).toBe(5);expect(saved.turns).toHaveLength(1);
    expect(saved.turns[0].question).toBe("What can this candidate do?");expect(saved.turns[0].answer).toBe("They design data models.");
    expect(saved.turns[0].events[1].payload).toEqual(search.payload);expect(saved.turns[0].delivery.observation).toBe("stream_completed");
    expect((await env.BLOBS.list()).objects).toHaveLength(1);
    const q=await call(stub,"session_health");expect(q.reserved_bytes).toBe(0);
    const object=await env.BLOBS.head(SESSION_PREFIX+conversation+".json");expect(q.occupied_bytes).toBe(object!.size+MARGIN);
  });
  it("serializes concurrent turns and preserves the full session across replacements and restarts",async()=>{
    const stub=actor(),conversation=opaque(),a=id(),b=id();await call(stub,"bootstrap");
    expect((await Promise.all([submit(stub,event(conversation,a,0)),submit(stub,event(conversation,b,0))])).every(x=>x.outcome==="accepted")).toBe(true);
    await submit(stub,event(conversation,a,1,"result",{answer:"First answer."}));
    await flushIdle(stub,conversation);
    await stub.reopenLedger();
    await submit(stub,event(conversation,b,1,"result",{answer:"Second answer."}));
    expect((await flushIdle(stub,conversation)).outcome).toBe("materialized");
    const saved=await document(conversation);expect(saved.turns.map((t:{sequence:number})=>t.sequence)).toEqual([1,2]);
    expect(new Set(saved.turns.map((t:{answer:string})=>t.answer))).toEqual(new Set(["First answer.","Second answer."]));
    expect((await env.BLOBS.list()).objects).toHaveLength(1);
    expect((await call(stub,"session_health")).reserved_bytes).toBe(0);
  });
  it.each(["before","after"])("recovers a lost PUT receipt %s the effect with its exact durable payload",async(when)=>{
    const stub=actor(),conversation=opaque(),turn=id();await call(stub,"bootstrap");
    await submit(stub,event(conversation,turn,0));await stub.controls({fault:"put:"+when});
    expect((await flushIdle(stub,conversation)).outcome).toBe("accepted");
    expect((await call(stub,"session_health")).reserved_bytes).toBeGreaterThan(0);
    await stub.reopenLedger();expect((await flushIdle(stub,conversation)).outcome).toBe("materialized");
    expect((await document(conversation)).turns[0].question).toBe("What can this candidate do?");
    expect((await call(stub,"session_health")).reserved_bytes).toBe(0);
    const puts=await runInDurableObject(stub,(_i,state)=>JSON.parse(state.storage.sql.exec<{value:string}>("SELECT value FROM fixture_control WHERE name='put_calls'").one().value));
    expect(puts).toBe(when==="after"?1:2);
  });
  it("recovers accepted requests after actor shutdown without another visitor request",async()=>{
    const stub=actor(),conversation=opaque(),turn=id();await call(stub,"bootstrap");await submit(stub,event(conversation,turn,0));
    await stub.advanceClock(SESSION_IDLE_MS+1);
    const saved=stub.id;await abortAllDurableObjects();
    const restarted=env.CAPACITY.get(saved);
    await runInDurableObject(restarted,async(instance)=>{await instance.alarm();});
    expect((await document(conversation)).turns[0].status).toBe("started");
  });
  it("deduplicates exact event retries and fences conflicting payloads, sequence gaps, owners and late results",async()=>{
    const stub=actor(),conversation=opaque(),turn=id();await call(stub,"bootstrap");const first=event(conversation,turn,0);
    expect((await submit(stub,first)).outcome).toBe("accepted");expect((await submit(stub,first)).outcome).toBe("accepted");
    expect((await submit(stub,{...first,payload:{question:"changed",endpoint:"/chat"}})).outcome).toBe("held");
    expect((await submit(stub,event(opaque(),turn,1,"result",{answer:"wrong owner"}))).outcome).toBe("held");
    expect((await submit(stub,event(conversation,turn,3,"result",{answer:"gap"}))).outcome).toBe("held");
    await submit(stub,event(conversation,turn,1,"failure",{reason:"timeout",answer:null}));
    expect((await submit(stub,event(conversation,turn,2,"result",{answer:"late answer"}))).outcome).toBe("held");
    await submit(stub,event(conversation,turn,2,"delivery",{observation:"stream_interrupted"}));
    await flushIdle(stub,conversation);expect((await document(conversation)).turns[0].answer).toBeNull();
  });
  it("never evicts a complete session or drops a pending reservation to admit another session",async()=>{
    const stub=actor(),conversation=opaque();await call(stub,"bootstrap");await submit(stub,event(conversation,id(),0));await flushIdle(stub,conversation);
    await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec("UPDATE archive_meta SET floor=?-occupied-reserved",CAPACITY));
    const other=opaque();expect((await submit(stub,event(other,id(),0))).outcome).toBe("held");
    expect(await env.BLOBS.head(SESSION_PREFIX+conversation+".json")).not.toBeNull();
    expect((await call(stub,"session_health")).sessions).toBe(1);
  });
  it("keeps a large Unicode chunk intact and charges its encoded byte size",async()=>{
    const stub=actor(),conversation=opaque(),turn=id();await call(stub,"bootstrap");await submit(stub,event(conversation,turn,0));
    const text="Full chunk é漢. ".repeat(10_000);await submit(stub,event(conversation,turn,1,"search",{documents:[{page_content:text,metadata:{rank:1}}]}));
    await flushIdle(stub,conversation);expect((await document(conversation)).turns[0].events[1].payload.documents[0].page_content).toBe(text);
  });
  it("does not call R2 during active turns, owner reads, or an early alarm",async()=>{
    const stub=actor(),conversation=opaque(),turn=id();await call(stub,"bootstrap");
    await stub.controls({clock:Date.now()});
    const first=event(conversation,turn,0);await submit(stub,first);
    await submit(stub,event(conversation,turn,1,"result",{answer:"Complete answer"}));
    await submit(stub,event(conversation,turn,2,"delivery",{observation:"response_prepared"}));
    const alarm=await runInDurableObject(stub,(_i,state)=>state.storage.getAlarm());
    expect(alarm).toBeGreaterThan(Date.now()+SESSION_IDLE_MS-1000);
    await stub.advanceClock(SESSION_IDLE_MS-1);
    expect((await submit(stub,first)).revision).toBe(1);
    expect((await call(stub,"session_flush",conversation)).reason).toBe("session_active");
    expect((await call(stub,"session_read",conversation)).reason).toBe("session_active");
    expect((await call(stub,"session_download",conversation)).reason).toBe("session_active");
    await runInDurableObject(stub,async instance=>{await instance.alarm();});
    expect(await env.BLOBS.head(SESSION_PREFIX+conversation+".json")).toBeNull();
    const calls=await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec("SELECT name FROM fixture_control WHERE name IN('put_calls','head_calls')").toArray());
    expect(calls).toHaveLength(0);
    await stub.advanceClock(2);
    expect((await call(stub,"session_flush",conversation)).outcome).toBe("materialized");
    const old=await env.BLOBS.head(SESSION_PREFIX+conversation+".json");
    await submit(stub,event(conversation,id(),0));
    expect((await call(stub,"session_download",conversation)).reason).toBe("session_active");
    expect((await env.BLOBS.head(SESSION_PREFIX+conversation+".json"))!.etag).toBe(old!.etag);
    await flushIdle(stub,conversation);
    expect((await document(conversation)).turns).toHaveLength(2);
    expect((await env.BLOBS.list()).objects).toHaveLength(1);
  });
  it("admits same-session events while PUT is blocked, pins all fields, and retains future reserve",async()=>{
    const stub=actor(),conversation=opaque(),turn=id(),later=id();await call(stub,"bootstrap");
    await submit(stub,event(conversation,turn,0));await stub.advanceClock(SESSION_IDLE_MS+1);
    await stub.blockNextPut();const flushing=call(stub,"session_flush",conversation);
    await stub.waitForBlockedPut();
    const old=await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec<{pending_reserved:number;pending_size:number}>("SELECT * FROM session_v2").one());
    const result=event(conversation,turn,1,"result",{answer:"Later answer"});
    expect((await submit(stub,result)).revision).toBe(2);
    const delivery=event(conversation,turn,2,"delivery",{observation:"response_prepared"}),next=event(conversation,later,0);
    await submit(stub,delivery);await submit(stub,next);
    expect((await call(stub,"session_event_status",conversation,turn,undefined,result.event_id)).revision).toBe(2);
    expect((await call(stub,"session_health")).events).toBe(4);
    const during=await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec<{reserved:number;pending_reserved:number}>("SELECT * FROM session_v2").one());
    const expected=old.pending_size+MARGIN+[result,delivery,next].reduce((n,value)=>n+bytes(value).byteLength*3+4096,0);
    expect(during.reserved).toBe(expected);
    expect((await call(stub,"session_health")).reserved_bytes).toBe(old.pending_reserved+expected);
    expect(await stub.effectCount()).toBe(1);
    expect(during.pending_reserved).toBe(old.pending_reserved);
    await stub.releasePut();expect((await flushing).materialized_revision).toBe(1);
    const pinned=await document(conversation);expect(pinned.revision).toBe(1);expect(pinned.turns).toHaveLength(1);
    expect(pinned.turns[0].status).toBe("started");expect(pinned.turns[0].answer).toBeNull();
    expect(pinned.turns[0].delivery).toEqual({observation:"unknown"});expect(pinned.turns[0].events).toHaveLength(1);
    const health=await call(stub,"session_health");expect(health.reserved_bytes).toBe(during.reserved);
    expect(health.occupied_bytes).toBe(old.pending_size+MARGIN);
    await flushIdle(stub,conversation);const latest=await document(conversation);
    expect(latest.turns).toHaveLength(2);expect(latest.turns[0].answer).toBe("Later answer");
    expect((await call(stub,"session_health")).reserved_bytes).toBe(0);
  });
  it.each(["before","after"])("recovers lost %s PUT receipts after newer ingress without publishing it early",async when=>{
    const stub=actor(),conversation=opaque(),turn=id();await call(stub,"bootstrap");
    await submit(stub,event(conversation,turn,0));await stub.controls({fault:"put:"+when});
    await flushIdle(stub,conversation);
    await submit(stub,event(conversation,turn,1,"result",{answer:"Newer answer"}));
    const reserved=(await call(stub,"session_health")).reserved_bytes;
    await stub.reopenLedger();
    expect((await call(stub,"session_flush",conversation)).reason).toBe("session_active");
    expect(await stub.effectCount()).toBe(0);
    await stub.advanceClock(SESSION_IDLE_MS+1);
    expect((await call(stub,"session_flush",conversation)).materialized_revision).toBe(1);
    expect((await document(conversation)).turns[0].answer).toBeNull();
    expect((await call(stub,"session_health")).reserved_bytes).toBeLessThan(reserved as number);
    await stub.advanceClock(1101);
    await call(stub,"session_flush",conversation);expect((await document(conversation)).turns[0].answer).toBe("Newer answer");
    expect((await call(stub,"session_health")).reserved_bytes).toBe(0);
  });
  it("migrates a legacy pending job exactly once and replays the same digest",async()=>{
    const stub=actor(),conversation=opaque(),turn=id();await call(stub,"bootstrap");
    await submit(stub,event(conversation,turn,0));await stub.controls({fault:"put:before"});await flushIdle(stub,conversation);
    const before=await call(stub,"session_health");
    await runInDurableObject(stub,(_i,state)=>{
      state.storage.sql.exec("UPDATE session_v2 SET reserved=pending_reserved");
      for (const column of ["pending_reserved","pending_touched","retry_at"]) state.storage.sql.exec("ALTER TABLE session_v2 DROP COLUMN "+column);
    });
    await stub.reopenLedger();await stub.reopenLedger();
    expect((await call(stub,"session_health")).reserved_bytes).toBe(before.reserved_bytes);
    expect((await call(stub,"session_flush",conversation)).outcome).toBe("materialized");
    expect((await document(conversation)).turns[0].question).toBe("What can this candidate do?");
    expect((await call(stub,"session_health")).reserved_bytes).toBe(0);
  });
  it("processes only one due session per alarm and preserves an earlier deadline",async()=>{
    const stub=actor(),a=opaque(),b=opaque();await call(stub,"bootstrap");await stub.controls({clock:Date.now()});
    await submit(stub,event(a,id(),0));
    const first=await runInDurableObject(stub,(_i,state)=>state.storage.getAlarm());
    await stub.advanceClock(1000);await submit(stub,event(b,id(),0));
    expect(await runInDurableObject(stub,(_i,state)=>state.storage.getAlarm())).toBe(first);
    await stub.advanceClock(SESSION_IDLE_MS+1);
    await runInDurableObject(stub,async(instance,state)=>{await state.storage.deleteAlarm();await instance.alarm();});
    expect((await env.BLOBS.list()).objects).toHaveLength(1);
    expect(await runInDurableObject(stub,(_i,state)=>state.storage.getAlarm())).not.toBeNull();
    await runInDurableObject(stub,async(instance,state)=>{await state.storage.deleteAlarm();await instance.alarm();});
    expect((await env.BLOBS.list()).objects).toHaveLength(2);
  });
  it("defers a pinned PUT when activity arrives during its accounting sync",async()=>{
    const stub=actor(),conversation=opaque(),turn=id();await call(stub,"bootstrap");await submit(stub,event(conversation,turn,0));
    await stub.advanceClock(SESSION_IDLE_MS+1);await stub.blockNextRead();
    const flushing=call(stub,"session_flush",conversation);await stub.waitForBlockedPut();
    await submit(stub,event(conversation,turn,1,"result",{answer:"Newer answer"}));await stub.releasePut();
    expect((await flushing).reason).toBe("session_active");
    const puts=await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec("SELECT name FROM fixture_control WHERE name='put_calls'").toArray());
    expect(puts).toHaveLength(0);
    expect((await call(stub,"session_health")).reserved_bytes).toBeGreaterThan(0);
    await stub.advanceClock(SESSION_IDLE_MS+1);await call(stub,"session_flush",conversation);
    expect((await document(conversation)).revision).toBe(1);
    await stub.advanceClock(1101);await call(stub,"session_flush",conversation);
    expect((await document(conversation)).turns[0].answer).toBe("Newer answer");
  });
  it("rechecks inactivity after accounting sync before an owner GET",async()=>{
    const stub=actor(),conversation=opaque();await call(stub,"bootstrap");await submit(stub,event(conversation,id(),0));
    await flushIdle(stub,conversation);await stub.blockNextRead();
    const reading=call(stub,"session_download",conversation);await stub.waitForBlockedPut();
    await submit(stub,event(conversation,id(),0));await stub.releasePut();
    expect((await reading).reason).toBe("session_active");
    const gets=await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec("SELECT name FROM fixture_control WHERE name='get_calls'").toArray());
    expect(gets).toHaveLength(0);
  });
  it("touches only existing unexpired sessions without content revisions or R2",async()=>{
    const stub=actor(),conversation=opaque();await call(stub,"bootstrap");
    expect((await call(stub,"session_touch",conversation,undefined,bytes({remaining_ms:SESSION_IDLE_MS}))).outcome).toBe("absent");
    await submit(stub,event(conversation,id(),0));await stub.advanceClock(120_000);
    expect((await call(stub,"session_touch",conversation,undefined,bytes({remaining_ms:240_000}))).outcome).toBe("accepted");
    expect((await call(stub,"session_health")).events).toBe(1);
    await stub.advanceClock(240_001);
    expect((await call(stub,"session_touch",conversation,undefined,bytes({remaining_ms:SESSION_IDLE_MS}))).outcome).toBe("expired");
    expect((await call(stub,"session_flush",conversation)).outcome).toBe("materialized");
  });
  it("rejects duplicate JSON keys, credentials and unsafe metadata without durable admission",()=>{
    const conversation=opaque(),turn=id(),value=event(conversation,turn,0);const raw=JSON.stringify(value).replace('"schema_version":2','"schema_version":2,"schema_version":2');
    expect(()=>validateEvent(new TextEncoder().encode(raw).buffer,conversation,turn,value.event_id)).toThrow("duplicate_record_key");
    value.payload={question:"Bearer a-fictional-secret",endpoint:"/ask"};expect(()=>validateEvent(bytes(value),conversation,turn,value.event_id)).toThrow("unredacted_event_secret");
  });
});
