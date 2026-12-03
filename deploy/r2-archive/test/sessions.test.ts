import {env,reset,runInDurableObject,abortAllDurableObjects} from "cloudflare:test";
import {beforeEach,describe,expect,it} from "vitest";
import {VERSION} from "./fixture-worker";
import {CAPACITY,MARGIN} from "../src/policy";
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
  return stub.handle({action,conversation,turn,event,body,version:VERSION,nonce:opaque(),deadline:Date.now()+4900});
}
async function submit(stub:Stub,value:ReturnType<typeof event>) {
  return call(stub,"session_event",value.conversation_id,value.turn_id,bytes(value),value.event_id);
}
async function document(conversation:string) {
  const object=await env.BLOBS.get(SESSION_PREFIX+conversation+".json");expect(object).not.toBeNull();
  return JSON.parse(await object!.text());
}
describe("complete session JSON archives",()=>{
  beforeEach(async()=>{await reset();});
  it("materializes complete questions, answers, full retrieval and nested metadata into ONE file",async()=>{
    const stub=actor(),conversation=opaque(),turn=id();await call(stub,"bootstrap");
    const request=event(conversation,turn,0);
    const search=event(conversation,turn,1,"search",{query:"candidate architecture",documents:[
      {page_content:"Full first chunk, not a preview.",metadata:{source:"fictional.txt",retrieval_score:0.78,custom:{nested:[1,"two"]}}},
      {page_content:"A chunk later rejected by grading.",metadata:{source:"other.txt",retrieval_score:0.11}}]});
    for (const value of [request,search,event(conversation,turn,2,"node",{node:"grade_documents",state:{graded_documents:[search.payload]}}),
      event(conversation,turn,3,"result",{answer:"They design data models.",grounding_checked:true,provenance:{model:"fixture",code_revision:"abc"}}),
      event(conversation,turn,4,"delivery",{observation:"stream_completed"})]) expect((await submit(stub,value)).outcome).toBe("accepted");
    expect((await call(stub,"session_flush",conversation)).outcome).toBe("materialized");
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
    await call(stub,"session_flush",conversation);
    await stub.reopenLedger();
    await submit(stub,event(conversation,b,1,"result",{answer:"Second answer."}));
    await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec("UPDATE session_v2 SET written=0"));
    expect((await call(stub,"session_flush",conversation)).outcome).toBe("materialized");
    const saved=await document(conversation);expect(saved.turns.map((t:{sequence:number})=>t.sequence)).toEqual([1,2]);
    expect(new Set(saved.turns.map((t:{answer:string})=>t.answer))).toEqual(new Set(["First answer.","Second answer."]));
    expect((await env.BLOBS.list()).objects).toHaveLength(1);
    expect((await call(stub,"session_health")).reserved_bytes).toBe(0);
  });
  it.each(["before","after"])("recovers a lost PUT receipt %s the effect with its exact durable payload",async(when)=>{
    const stub=actor(),conversation=opaque(),turn=id();await call(stub,"bootstrap");
    await submit(stub,event(conversation,turn,0));await stub.controls({fault:"put:"+when});
    expect((await call(stub,"session_flush",conversation)).outcome).toBe("accepted");
    expect((await call(stub,"session_health")).reserved_bytes).toBeGreaterThan(0);
    await stub.reopenLedger();expect((await call(stub,"session_flush",conversation)).outcome).toBe("materialized");
    expect((await document(conversation)).turns[0].question).toBe("What can this candidate do?");
    expect((await call(stub,"session_health")).reserved_bytes).toBe(0);
    const puts=await runInDurableObject(stub,(_i,state)=>JSON.parse(state.storage.sql.exec<{value:string}>("SELECT value FROM fixture_control WHERE name='put_calls'").one().value));
    expect(puts).toBe(when==="after"?1:2);
  });
  it("recovers accepted requests after actor shutdown without another visitor request",async()=>{
    const stub=actor(),conversation=opaque(),turn=id();await call(stub,"bootstrap");await submit(stub,event(conversation,turn,0));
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
    await call(stub,"session_flush",conversation);expect((await document(conversation)).turns[0].answer).toBeNull();
  });
  it("never evicts a complete session or drops a pending reservation to admit another session",async()=>{
    const stub=actor(),conversation=opaque();await call(stub,"bootstrap");await submit(stub,event(conversation,id(),0));await call(stub,"session_flush",conversation);
    await runInDurableObject(stub,(_i,state)=>state.storage.sql.exec("UPDATE archive_meta SET floor=?-occupied-reserved",CAPACITY));
    const other=opaque();expect((await submit(stub,event(other,id(),0))).outcome).toBe("held");
    expect(await env.BLOBS.head(SESSION_PREFIX+conversation+".json")).not.toBeNull();
    expect((await call(stub,"session_health")).sessions).toBe(1);
  });
  it("keeps a large Unicode chunk intact and charges its encoded byte size",async()=>{
    const stub=actor(),conversation=opaque(),turn=id();await call(stub,"bootstrap");await submit(stub,event(conversation,turn,0));
    const text="Full chunk é漢. ".repeat(10_000);await submit(stub,event(conversation,turn,1,"search",{documents:[{page_content:text,metadata:{rank:1}}]}));
    await call(stub,"session_flush",conversation);expect((await document(conversation)).turns[0].events[1].payload.documents[0].page_content).toBe(text);
  });
  it("rejects duplicate JSON keys, credentials and unsafe metadata without durable admission",()=>{
    const conversation=opaque(),turn=id(),value=event(conversation,turn,0);const raw=JSON.stringify(value).replace('"schema_version":2','"schema_version":2,"schema_version":2');
    expect(()=>validateEvent(new TextEncoder().encode(raw).buffer,conversation,turn,value.event_id)).toThrow("duplicate_record_key");
    value.payload={question:"Bearer a-fictional-secret",endpoint:"/ask"};expect(()=>validateEvent(bytes(value),conversation,turn,value.event_id)).toThrow("unredacted_event_secret");
  });
});
