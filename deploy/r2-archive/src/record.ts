import { MAX_TURN, hexId, requireThat } from "./policy";
const fields = ["schema_version", "conversation_id", "turn_id", "started_at", "completed_at",
  "endpoint", "question", "answer", "language", "agent_type", "grounding_checked",
  "verification_method", "retryable", "cached", "response_time_ms", "delivery_observation",
  "workflow_error_count", "question_redactions", "answer_redactions", "text_omitted_reason",
  "omitted_evidence_count", "evidence"].sort();
function object(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}
function member(value: unknown, choices: unknown[]): void {
  requireThat(choices.includes(value), "invalid_record_label");
}
function number(value: unknown, nullable = false, whole = false): void {
  requireThat((nullable && value === null) || (typeof value === "number" &&
    Number.isFinite(value) && value >= 0 && (!whole || Number.isSafeInteger(value))), "invalid_record_number");
}
const sensitiveText = [
  /-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----/s,
  /\bBearer\s+[^\s,;"']+/i,
  /\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{16,}|AIza[A-Za-z0-9_-]{25,})\b/,
  /\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b/,
  /\b(?:[A-Z0-9_]*(?:API_KEY|ACCESS_TOKEN|AUTH_TOKEN|SECRET|PASSWORD)|authorization)\s*[:=]\s*["']?[^\s"';,]{8,}/i,
  /\b[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9](?:[A-Z0-9.-]*[A-Z0-9])?\.[A-Z]{2,}\b/i,
  /(?<!\w)\+\d[\d ()-]{7,22}\d(?!\w)/,
  /\b(?:phone|telephone|téléphone|mobile)\s*[:=]\s*[\d ()+-]{7,25}\d/i,
];
function minimized(value: string): boolean {
  if (sensitiveText.some(pattern => pattern.test(value))) return false;
  for (const match of value.matchAll(/(?<!\w)(?:\d{1,3}(?:\.\d{1,3}){3}|[A-Fa-f0-9]*:[A-Fa-f0-9:]+)(?!\w)/g)) {
    try {
      // Parsing only, with no network request. Reject known valid address text.
      new URL(match[0].includes(":") ? `http://[${match[0]}]/` : `http://${match[0]}/`);
      return false;
    } catch { /* A time or other non-address is ordinary text. */ }
  }
  return !/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/.test(value);
}
function uniqueKeys(text: string): void {
  const stack: { object: boolean; key: boolean; names: Set<string> }[]=[];
  for (const token of text.match(/"(?:[^"\\]|\\[\s\S])*"|[{}\[\],:]/g) ?? []) {
    if (token==="{" || token==="[") stack.push({object:token==="{",key:true,names:new Set()});
    else if (token==="}" || token==="]") stack.pop();
    else {
      const frame=stack[stack.length-1];
      if (token==="," && frame?.object) frame.key=true;
      else if (token.startsWith('"') && frame?.object && frame.key) {
        const name=JSON.parse(token) as string;
        requireThat(!frame.names.has(name),"duplicate_record_key");
        frame.names.add(name);frame.key=false;
      }
    }
  }
}
/** Privacy minimization and owned-source selection are performed by the Python
 * publisher. This authenticated boundary independently constrains the envelope,
 * identifiers, field vocabulary, size and contact-flow omission. */
export function validateTurn(body: ArrayBuffer, conversation: string, turn: string): void {
  requireThat(body.byteLength > 0 && body.byteLength <= MAX_TURN, "invalid_record_size");
  const text=new TextDecoder("utf-8", { fatal: true }).decode(body);
  const value: unknown = JSON.parse(text);uniqueKeys(text);
  requireThat(object(value) && JSON.stringify(Object.keys(value).sort()) === JSON.stringify(fields), "invalid_record_fields");
  requireThat(value.schema_version === 1 && value.conversation_id === hexId(conversation) &&
    value.turn_id === hexId(turn, 32), "record_identity_mismatch");
  for (const name of ["question", "answer"] as const) {
    requireThat(typeof value[name] === "string" && Array.from(value[name]).length <= 50_000, "invalid_record_text");
    requireThat(minimized(value[name]), "unminimized_record_text");
  }
  for (const name of ["started_at", "completed_at"] as const) {
    requireThat(typeof value[name] === "string" && /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z$/.test(value[name]) &&
      Number.isFinite(Date.parse(value[name])), "invalid_record_timestamp");
  }
  member(value.endpoint, ["/chat", "/ask-agentic", "/ask"]);
  member(value.language, ["en", "fr", "unknown"]);
  member(value.agent_type, ["professional", "education", "learning", "redirect", "identity", "contact", "lead_capture", "timeout", "error", "simple_rag", "unknown"]);
  member(value.verification_method, [null, "llm_claim_grounding", "retrieved_inventory_conversation_coverage", "unverified"]);
  member(value.delivery_observation, ["response_prepared", "stream_completed", "stream_interrupted"]);
  member(value.text_omitted_reason, [null, "contact_flow"]);
  for (const name of ["grounding_checked", "cached", "retryable"]) requireThat(typeof value[name] === "boolean", "invalid_record_flag");
  for (const name of ["workflow_error_count", "question_redactions", "answer_redactions", "omitted_evidence_count"]) number(value[name], false, true);
  number(value.response_time_ms, true);
  requireThat(value.agent_type === "lead_capture"
    ? value.question === "" && value.answer === "" && value.text_omitted_reason === "contact_flow"
    : value.text_omitted_reason === null, "contact_text_must_be_omitted");
  requireThat(Array.isArray(value.evidence) && value.evidence.length <= 10, "invalid_record_evidence");
  for (const ref of value.evidence) {
    requireThat(object(ref) && Object.keys(ref).sort().join(",") === "chunk_index,retrieval_rank,retrieval_score,source", "invalid_evidence_fields");
    requireThat(typeof ref.source === "string" && ref.source.length <= 256 &&
      /^[A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)*\.(?:txt|md|pdf|html)$/.test(ref.source) &&
      !ref.source.split("/").some(p => p === "." || p === ".."), "invalid_source_identifier");
    number(ref.chunk_index, true, true); number(ref.retrieval_rank, true, true);
    requireThat(ref.chunk_index === null || (ref.chunk_index as number) <= 999_999, "invalid_chunk_index");
    requireThat(ref.retrieval_rank === null || ((ref.retrieval_rank as number) >= 1 && (ref.retrieval_rank as number) <= 1_000_000), "invalid_retrieval_rank");
    requireThat(ref.retrieval_score === null || (typeof ref.retrieval_score === "number" && Number.isFinite(ref.retrieval_score)), "invalid_score");
  }
}
