import { digest, hex, hexId, integer, requireThat, versionId } from "./policy";
export const REQUEST_DOMAIN = "ibola-private-archive-request-v1";
export const RESPONSE_DOMAIN = "ibola-private-archive-response-v1";
const encoder = new TextEncoder();
export interface Identity {
  version: string; method: string; path: string; timestamp: string;
  deadline: string; nonce: string; bodyHash: string; signature: string;
}
export async function signingKey(secret: string): Promise<CryptoKey> {
  let raw: string;
  try { raw = atob(secret); } catch { throw new Error("invalid_signing_key"); }
  requireThat(raw.length === 32 && btoa(raw) === secret, "invalid_signing_key");
  return crypto.subtle.importKey("raw", Uint8Array.from(raw, c => c.charCodeAt(0)),
    { name: "HMAC", hash: "SHA-256" }, false, ["sign", "verify"]);
}
export function requestBytes(id: Identity): ArrayBuffer {
  return encoder.encode([REQUEST_DOMAIN, id.version, id.method, id.path,
    id.timestamp, id.deadline, id.nonce, id.bodyHash].join("\n")).buffer;
}
export async function signRequest(key: CryptoKey, id: Identity): Promise<string> {
  return hex(await crypto.subtle.sign("HMAC", key, requestBytes(id)));
}
export async function verifyRequest(key: CryptoKey, id: Identity, now: number): Promise<boolean> {
  versionId(id.version); hexId(id.nonce); hexId(id.bodyHash); hexId(id.signature);
  const timestamp = integer(id.timestamp), deadline = integer(id.deadline);
  if (Math.abs(timestamp - now) > 30_000 || deadline <= now || deadline < timestamp ||
      deadline > timestamp + 5000 || deadline > now + 5000) return false;
  return crypto.subtle.verify("HMAC", key,
    Uint8Array.from(id.signature.match(/../g)!, b => parseInt(b, 16)), requestBytes(id));
}
export async function respond(key: CryptoKey, id: Identity, status: number, data: object): Promise<Response> {
  const body = encoder.encode(JSON.stringify(data));
  const mac = hex(await crypto.subtle.sign("HMAC", key, encoder.encode([
    RESPONSE_DOMAIN, id.version, id.signature, id.nonce, String(status), await digest(body.buffer),
  ].join("\n"))));
  return new Response(body, { status, headers: {
    "Content-Type": "application/json", "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff", "X-Archive-Version": id.version,
    "X-Archive-Nonce": id.nonce, "X-Archive-Signature": mac,
  }});
}
export async function respondStream(key:CryptoKey,id:Identity,object:R2ObjectBody):Promise<Response> {
  requireThat(object.checksums.sha256,"download_checksum_unavailable");
  const hash=hex(object.checksums.sha256);
  const signature=hex(await crypto.subtle.sign("HMAC",key,encoder.encode([
    RESPONSE_DOMAIN,id.version,id.signature,id.nonce,"200",hash,
  ].join("\n"))));
  return new Response(object.body,{headers:{"Content-Type":"application/json","Cache-Control":"no-store",
    "X-Content-Type-Options":"nosniff","X-Archive-Version":id.version,"X-Archive-Nonce":id.nonce,
    "X-Archive-Signature":signature,"X-Archive-Content-Sha256":hash,"Content-Length":String(object.size)}});
}
