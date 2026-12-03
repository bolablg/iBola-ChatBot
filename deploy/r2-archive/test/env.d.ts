import type { Env as WorkerEnv } from "../src/index";
import type { CapacityCoordinator } from "./fixture-worker";
declare global {
  namespace Cloudflare {
    interface Env extends WorkerEnv { CAPACITY: DurableObjectNamespace<CapacityCoordinator>; }
  }
}
export {};
