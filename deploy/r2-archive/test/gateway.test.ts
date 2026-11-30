import { env as nativeEnv, reset } from "cloudflare:test";
import { beforeEach,describe,expect,it } from "vitest";
import gateway from "../src/index";
import { Identity,respond,signRequest,signingKey,verifyRequest } from "../src/auth";
import { digest,hex,MAX_TURN } from "../src/policy";
import { VERSION } from "./fixture-worker";
import vectors from "./independent-vectors.json";

const encoder=new TextEncoder();
const bytes=(s:string)=>encoder.encode(s).buffer;
const env={...nativeEnv,CF_VERSION_METADATA:{id:VERSION,tag:"local-test",timestamp:"2026-11-30T00:00:00Z"}};
async function request(path:string,method="GET",body=new ArrayBuffer(0),admin=false,changes:Partial<Identity>={}) {
  const id:Identity={version:VERSION,method,path,timestamp:String(Date.now()),deadline:String(Date.now()+4900),
    nonce:hex(crypto.getRandomValues(new Uint8Array(32)).buffer),bodyHash:await digest(body),signature:"",...changes};
  id.signature=await signRequest(await signingKey(admin?env.ADMIN_KEY:env.AUTH_KEY),id);
  const headers={"X-Archive-Version":id.version,"X-Archive-Timestamp":id.timestamp,"X-Archive-Deadline":id.deadline,
    "X-Archive-Nonce":id.nonce,"X-Archive-Content-Sha256":id.bodyHash,"X-Archive-Signature":id.signature,"Content-Type":"application/json"};
  return {id,request:new Request("https://fictional.invalid"+path,{method,headers,...(method==="GET"?{}:{body})})};
}
async function verified(response:Response,id:Identity) {
  const body=await response.arrayBuffer();
  expect(response.headers.get("X-Archive-Version")).toBe(id.version);
  expect(response.headers.get("X-Archive-Nonce")).toBe(id.nonce);
  const signature=response.headers.get("X-Archive-Signature")!;
  expect(signature).toMatch(/^[a-f0-9]{64}$/);
  const canonical=bytes(["ibola-private-archive-response-v1",id.version,id.signature,id.nonce,String(response.status),await digest(body)].join("\n"));
  expect(await crypto.subtle.verify("HMAC",await signingKey(env.AUTH_KEY),
    Uint8Array.from(signature.match(/../g)!,s=>parseInt(s,16)),canonical)).toBe(true);
  expect(response.headers.get("Cache-Control")).toBe("no-store");
  return JSON.parse(new TextDecoder().decode(body));
}
describe("private authenticated archive gateway",()=>{
  beforeEach(async()=>{await reset();});
  it("matches independently computed Python request and response MACs",async()=>{
    const id:Identity={...vectors.request,signature:vectors.signature};
    const key=await signingKey(env.AUTH_KEY);
    expect(await signRequest(key,id)).toBe(vectors.signature);
    expect(await verifyRequest(key,id,Number(id.timestamp)+100)).toBe(true);
    const response=await respond(key,id,200,JSON.parse(vectors.response_body));
    expect(await response.text()).toBe(vectors.response_body);
    expect(response.headers.get("X-Archive-Signature")).toBe(vectors.response_signature);
  });
  it("closes unauthenticated reads, legacy routes and archive browsing",async()=>{
    for(const path of ["/v1/archive-health","/v1/archive-bootstrap","/archives","/v1/old/ibola_sessions/"+"a".repeat(64)]) {
      expect((await gateway.fetch(new Request("https://fictional.invalid"+path),env)).status).toBe(404);
    }
  });
  it("requires the distinct administrator key for bootstrap",async()=>{
    const ordinary=await request("/v1/archive-bootstrap","POST");
    expect((await gateway.fetch(ordinary.request,env)).status).toBe(404);
    const admin=await request("/v1/archive-bootstrap","POST",new ArrayBuffer(0),true);
    expect((await gateway.fetch(admin.request,env)).status).toBe(200);
    const health=await request("/v1/archive-health");
    expect((await verified(await gateway.fetch(health.request,env),health.id)).outcome).toBe("ready");
  });
  it("rejects changed bytes, stale signatures, query strings and version skew",async()=>{
    const wrongBody=await request("/v1/archive-bootstrap","POST",bytes("changed"),true,{bodyHash:"0".repeat(64)});
    expect((await gateway.fetch(wrongBody.request,env)).status).toBe(503);
    const stale=await request("/v1/archive-health","GET",new ArrayBuffer(0),false,{timestamp:String(Date.now()-60_000),deadline:String(Date.now()-55_000)});
    expect((await gateway.fetch(stale.request,env)).status).toBe(404);
    const query=await request("/v1/archive-health?token=fictional");
    expect((await gateway.fetch(query.request,env)).status).toBe(404);
    const skew=await request("/v1/archive-health","GET",new ArrayBuffer(0),false,{version:"00000000-0000-4000-8000-000000000002"});
    expect((await gateway.fetch(skew.request,env)).status).toBe(404);
  });
  it("does not accept a replay after a successful signed health request",async()=>{
    const initial=await request("/v1/archive-health");
    expect((await verified(await gateway.fetch(initial.request,env),initial.id)).outcome).toBe("bootstrapping");
    expect((await verified(await gateway.fetch(initial.request,env),initial.id)).outcome).toBe("uncertain");
  });
  it("holds invalid account guards and oversized requests before storage mutation",async()=>{
    const request1=await request("/v1/archive-health");
    expect((await gateway.fetch(request1.request,{...env,ACCOUNT_GUARD:"UNVERIFIED"})).status).toBe(404);
    const request2=await request(`/v1/archives/${"a".repeat(64)}/${"b".repeat(32)}`,"PUT",new ArrayBuffer(MAX_TURN+1));
    expect((await gateway.fetch(request2.request,env)).status).toBe(503);
  });
});
