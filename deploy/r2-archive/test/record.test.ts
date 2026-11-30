import { describe,expect,it } from "vitest";
import { validateTurn } from "../src/record";
import pythonRecord from "./python-record.json";
const bytes=(s:string)=>new TextEncoder().encode(s).buffer;
const validate=(data:object)=>validateTurn(bytes(JSON.stringify(data)),pythonRecord.conversation_id,pythonRecord.turn_id);
describe("cross-language minimized record boundary",()=>{
  it("accepts the actual Python schema output, including a finite negative score",()=>{
    expect(()=>validate(pythonRecord)).not.toThrow();
    expect(()=>validate({...pythonRecord,evidence:[{...pythonRecord.evidence[0],retrieval_score:-0.2}]})).not.toThrow();
  });
  it.each([
    "alice@example.invalid","+1 (312) 555-1212","phone: 3125551212",
    "Bearer fictional-credential-value","sk-proj-abcdefghijklmnopqrstuvwx",
    "AIza"+"a".repeat(35),"API_KEY=abcdefghijklmnopqrstuvwx","192.0.2.25","2001:db8::1",
    "-----BEGIN PRIVATE KEY-----\nfictional-material\n-----END PRIVATE KEY-----",
  ])("rejects known unredacted text %s",secret=>{
    expect(()=>validate({...pythonRecord,question:secret})).toThrow("unminimized_record_text");
    expect(()=>validate({...pythonRecord,answer:secret})).toThrow("unminimized_record_text");
  });
  it.each([
    {schema_version:true},{conversation_id:"a".repeat(64)},{turn_id:"b".repeat(32)},
    {request_info:{ip:"fictional"}},{language:"Bearer token"},{grounding_checked:"true"},
    {agent_type:"lead_capture"},{text_omitted_reason:"contact_flow"},
    {evidence:[{...pythonRecord.evidence[0],source:"../private.txt"}]},
    {evidence:[{...pythonRecord.evidence[0],retrieval_rank:0}]},
    {evidence:[{...pythonRecord.evidence[0],content_preview:"RAW PRIVATE CONTEXT"}]},
    {question:"\ud800"},
  ])("rejects invalid or extra record fields %#",change=>{
    expect(()=>validate({...pythonRecord,...change})).toThrow();
  });
  it("rejects duplicate keys at either envelope or nested evidence level",()=>{
    const original=JSON.stringify(pythonRecord);
    const top=original.slice(0,-1)+',"schema_version":1}';
    const nested=original.replace('"chunk_index":1','"chunk_index":1,"chunk_index":1');
    for(const data of [top,nested]) expect(()=>validateTurn(bytes(data),pythonRecord.conversation_id,pythonRecord.turn_id)).toThrow("duplicate_record_key");
  });
  it("preserves ordinary time punctuation and escaped quotes",()=>{
    expect(()=>validate({...pythonRecord,question:'What happens at 12:30? A \\"quoted\\" value, [not a field].'})).not.toThrow();
  });
});
