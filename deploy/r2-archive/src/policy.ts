export const CAPACITY = 5_000_000_000;
export const MAX_TURN = 128_000;
export const MARGIN = 1024;
export const MAX_ROWS = 500_000;
export const MAX_METADATA = 512_000_000;
export const DAY = 86_400_000;
export const WINDOW_DAYS = 35;
export const BUDGET_A = 900_000;
export const BUDGET_B = 9_000_000;
export const MAX_CALLS_PER_DAY = 5000;
export const MAX_EFFECTS = 32;
export const SESSION_IDLE_MS = 5 * 60_000;
export const QUIET_MS = 30 * 60_000;
export const QUOTA_POLICY = "rolling-35-utc-days-v1";

export class Hold extends Error {
  constructor(public readonly code: string) { super(code); }
}
export function requireThat(value: unknown, reason: string): asserts value {
  if (!value) throw new Hold(reason);
}
export function hexId(value: string, length = 64): string {
  requireThat(typeof value === "string" && new RegExp(`^[a-f0-9]{${length}}$`).test(value), "invalid_identity");
  return value;
}
export function versionId(value: string): string {
  requireThat(typeof value === "string" && /^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/.test(value), "invalid_version");
  return value;
}
export function integer(value: string): number {
  requireThat(/^(0|[1-9][0-9]{0,15})$/.test(value), "invalid_integer");
  const number = Number(value);
  requireThat(Number.isSafeInteger(number), "invalid_integer");
  return number;
}
export function hex(value: ArrayBuffer): string {
  return Array.from(new Uint8Array(value), b => b.toString(16).padStart(2, "0")).join("");
}
export async function digest(value: ArrayBuffer): Promise<string> {
  return hex(await crypto.subtle.digest("SHA-256", value));
}
export function objectKey(conversation: string, turn: string): string {
  return `ibola/archives/v1/${hexId(conversation)}/${hexId(turn, 32)}.json`;
}
export interface ArchiveEnv {
  BLOBS: R2Bucket;
  CF_VERSION_METADATA: WorkerVersionMetadata;
  ARCHIVE_EPOCH: string;
  ACCOUNT_GUARD: string;
  ACCOUNT_GUARD_UNTIL: string;
  SESSION_ARCHIVE_MODE?: string;
  ARCHIVE_SCHEMA_INITIALIZED?: string;
}
export function checkConfig(env: ArchiveEnv, version: string, now: number): void {
  requireThat(versionId(env.CF_VERSION_METADATA?.id) === versionId(version), "version_mismatch");
  hexId(env.ARCHIVE_EPOCH);
  if (env.SESSION_ARCHIVE_MODE === "complete-v2") {
    requireThat(env.ACCOUNT_GUARD === "workers-free-exclusive-r2-standard", "unverified_account_guard");
    return;
  }
  const until = Date.parse(env.ACCOUNT_GUARD_UNTIL);
  requireThat(env.ACCOUNT_GUARD === "workers-free-exclusive-r2-standard" &&
    Number.isFinite(until) && until > now && until <= now + 35 * DAY, "unverified_account_guard");
}
