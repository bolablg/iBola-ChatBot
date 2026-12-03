import { CapacityCoordinator as Production } from "../src/index";
import { ArchiveLedger } from "../src/ledger";
import type { ArchiveEnv } from "../src/policy";
export { default, StateCoordinator } from "../src/index";
export const VERSION="00000000-0000-4000-8000-000000000001";

/** Local-only adapter for Miniflare's empty Standard storage-class field and
 * deterministic effect failures. Never exported by the production entrypoint. */
export class CapacityCoordinator extends Production {
  private fixtureEnv: ArchiveEnv;
  constructor(ctx: DurableObjectState,env: ArchiveEnv) {
    const version={id:VERSION,tag:"fictional-local-fixture",timestamp:"2026-11-30T00:00:00Z"};
    super(ctx,{...env,CF_VERSION_METADATA:version});
    ctx.storage.sql.exec("CREATE TABLE IF NOT EXISTS fixture_control (name TEXT PRIMARY KEY,value TEXT)");
    const get=(name: string): unknown => {
      const row=ctx.storage.sql.exec<{value:string}>("SELECT value FROM fixture_control WHERE name=?",name).toArray()[0];
      return row ? JSON.parse(row.value) : undefined;
    };
    const set=(name: string,value: unknown) => ctx.storage.sql.exec("INSERT INTO fixture_control VALUES(?,?) ON CONFLICT(name) DO UPDATE SET value=excluded.value",name,JSON.stringify(value));
    const metadata=(value: R2Object|null): R2Object|null => {
      if (!value || value.storageClass==="Standard") return value;
      if (value.storageClass!=="") throw new Error("Unexpected fictional storage class");
      return new Proxy(value,{get(target,key){if(key==="storageClass")return "Standard";const v=Reflect.get(target,key,target);return typeof v==="function"?v.bind(target):v;}});
    };
    const bucket=new Proxy(env.BLOBS,{get(target,key){
      const method=Reflect.get(target,key,target);
      if (!["put","head","list","delete"].includes(String(key))) return typeof method==="function"?method.bind(target):method;
      return async (...args: unknown[]) => {
        const name=String(key);set(name+"_calls",Number(get(name+"_calls")??0)+1);
        const fault=get("fault");
        if (fault===name+":before") {set("fault",null);throw new Error("Fictional failure before request");}
        if (name==="put" && (args[2] as R2PutOptions)?.storageClass!=="Standard") throw new Error("Explicit Standard required");
        if (name==="list" && get("page_size")) args[0]={...(args[0] as object),limit:get("page_size")};
        const value=await Reflect.apply(method,target,args);
        if (fault===name+":after") {set("fault",null);throw new Error("Fictional failure after request");}
        if (name==="list") { const page=value as R2Objects; return {...page,objects:page.objects.map(metadata)}; }
        return name==="put" || name==="head" ? metadata(value as R2Object|null) : value;
      };
    }});
    this.fixtureEnv={...env,BLOBS:bucket,CF_VERSION_METADATA:version};
    this.ledger=new ArchiveLedger(ctx.storage,this.fixtureEnv,() => Number(get("clock")??Date.now()));
  }
  async controls(values: Record<string,unknown>): Promise<void> {
    await this.ctx.blockConcurrencyWhile(async()=>{
      for (const [name,value] of Object.entries(values)) this.ctx.storage.sql.exec("INSERT INTO fixture_control VALUES(?,?) ON CONFLICT(name) DO UPDATE SET value=excluded.value",name,JSON.stringify(value));
      await this.ctx.storage.sync();
    });
  }
  async reopenLedger(): Promise<void> {
    await this.ctx.blockConcurrencyWhile(async()=>{
      this.ledger=new ArchiveLedger(this.ctx.storage,this.fixtureEnv,() => {
        const row=this.ctx.storage.sql.exec<{value:string}>("SELECT value FROM fixture_control WHERE name='clock'").toArray()[0];
        return row ? Number(JSON.parse(row.value)) : Date.now();
      });
      this.ledger.initialize();
    });
  }
}
