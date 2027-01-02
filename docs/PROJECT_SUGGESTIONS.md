# Project suggestions

**Reviewed tree:** `local/focused-skills-r2-20261129/release-staging-integrated-20261130`
**Date:** 2026-12-01
**Companion:** [PROMPT_OPTIMIZATION.md](PROMPT_OPTIMIZATION.md)

Each item names the evidence, the proposed change and how to verify it. The
items are ordered by expected effect on visitor experience and risk.
None of them has been implemented.

## Answer quality and visitor experience

### U1. Rewrite the visitor-facing limit sentences

`DOCUMENTATION_LIMIT_TEMPLATES`, `RECORD_SCOPE_TEMPLATES` and
`EXPERIENCE_RECORD_LIMIT_TEMPLATES` render "The retrieved evidence does not
establish {detail}." Visitors see this sentence in many partial answers. It
uses pipeline vocabulary ("retrieved evidence") that the generation prompt
forbids, and it reads like a system message, not like an assistant.

- Proposal: "Bolaji's published profile does not mention {detail}." /
  « Le profil publié de Bolaji ne mentionne pas {detail}. » Keep the same
  placeholders and the n-gram exemption list.
- Verify: product copy change, so cross-check with Codex (standing rule 1),
  then run the full eval. Exact-string tests on these templates will need
  updating.

### U2. Show sources in the chat UI

Knowledge answers already carry an `evidence` field with sources and scores
(AGENTS.md, grounding invariants). `static/script.js` does not render it.
Recruiters trust a claim more when they can open the case study it comes
from.

- Proposal: render up to three source chips (title plus site URL from the
  chunk metadata) under verified answers; hide them for redirects and
  insufficient-evidence answers.
- Verify: the `test_conversation_delivery.py` SSE tests, plus a manual check
  on mobile width.

### U3. Context-aware follow-up suggestions

Suggestions are a fixed list (`static/script.js:626`). After an answer about
one project, the most useful next questions concern that project (metrics,
stack, role).

- Proposal: return 2-3 follow-up questions per answer. Generating them
  deterministically from the answer's source metadata (project name, section
  headers) costs no extra LLM call. An LLM-generated version would need its
  own prompt in the registry and a latency budget.
- Verify: click-through rate on `suggestion_clicked`, which is already
  tracked.

### U4. Public facts are missing in separate review mode

`nodes.generate_node` injects `{public_facts}` only when `not separate`.
`SEPARATE_GENERATE_SYSTEM_PROMPTS` has no public-facts block, so in separate
mode a question about location or languages depends entirely on retrieval and
can come back as "not documented" even though the website publishes the fact.

- Proposal: add `_PUBLIC_FACTS_RULE` to the separate writer, or add the public
  facts as a numbered evidence passage so the critic can cite them.
- Verify: golden cases tagged for location, languages and availability, run
  with `LLM_ANSWER_REVIEW_MODE=separate`.

### U5. Make the out-of-scope reply deterministic

The redirect is currently an LLM call that receives raw user text. A bilingual
template (as already done for `INSUFFICIENT_EVIDENCE_ANSWERS`) removes one
model call per off-topic turn, removes an injection surface, and keeps the
wording consistent. Use `user_language` to pick the template.

- Verify: the routing tests and the out-of-scope golden cases.

## Reliability and safety

### R1. Escape every prompt input, not only generation and review

`GUARDRAIL_PROMPT`, `CONDENSE_PROMPT`, `BATCH_GRADE_PROMPT`, `REWRITE_PROMPT`,
`OUT_OF_SCOPE_PROMPT` and `TRANSLATE_PROMPT` are called with
`.format_messages(...)` on raw user text and history. The guardrail is the
first model to see untrusted input and it decides routing.

- Proposal: call `format_data_prompt` for all of them (the candidate prompts
  already wrap these inputs in XML fields). Extend
  `test_all_evidence_fields_remain_data_under_closing_tag_injection` to cover
  them.

### R2. Per-role output token budgets

`_LLM_MAX_OUTPUT_TOKENS = 750` applies to every role. A `CriticReport` can
hold up to 48 claims with 800-character explanations and 24 coverage rows,
and a verifier `corrected_answer` must restate a full answer. When output is
truncated, the call goes through structured-output recovery, which uses an
extra call from the shared three-call review budget.

- Proposal: give each role its own budget (for example router 200, writer
  750, verifier 1,000, critic 1,500) and log `finish_reason` to show how often
  output is truncated.
- Verify: count `structured_output_recovery` events in traces before and after
  the change.

### R3. Remove the hard-coded rewrite fallback

`nodes.rewrite_query_node` falls back to
`f"{query} Bolaji BALOGOUN data science experience"`. This is a profile claim
in code, outside the prompt registry (AGENTS.md: "No prompt string may exist
outside that file"), and it skews retrieval toward a single domain.

- Proposal: fall back to the condensed `retrieval_query` or the raw query.

### R4. Generation temperature

`generation_temperature = 0.7`. For the default `gemini-3.5-flash-lite`,
`_get_llm` drops the temperature, but it applies to any other model selected
through `LLM_MODEL_NAME` or `run_eval.py --model`. 0.7 is high for an answer
that must stay grounded.

- Proposal: 0.2 for generation, 0 for every judge and router role. Include
  the setting in the model sweep.

## Maintainability

### M1. Move eval-case patches out of prompt prose

Many sentences in `_EVIDENCE_RULE` and `REPAIR_GROUNDING_PROMPT` exist to fix
one recruiter case ("A needs assessment describes implementation preparation,
not a comparison methodology"). `app/services/evidence_policy.py` is already
2,150 lines of deterministic checks. Each case-specific sentence takes
attention away from the general rules in every request.

- Proposal: use a rule budget. General principles stay in the prompt.
  Case-specific traps go into (a) a deterministic check in `evidence_policy`
  when the pattern can be detected, or (b) a fictional few-shot example in the
  verifier. Add a test that caps the word count of each system prompt (one
  already exists for the professional generator: < 950 words).

### M2. Test behavior, not wording

More than a dozen tests assert exact prompt phrases ("answer every supported part",
"Classify the request's intent", version strings). They make every prompt
improvement a test-maintenance task and do not show that the model behaves
correctly.

- Proposal: keep the structural contracts (variables, XML boundaries, schema
  fields, echo detection, no profile facts). Replace phrase assertions with
  golden eval cases that check the behavior the phrase was meant to produce.

### M3. Fix documentation drift

| Topic | CLAUDE.md | AGENTS.md | Code |
| --- | --- | --- | --- |
| Model | Gemini 2.5 Flash | Gemini 2.5 Pro | `gemini-3.5-flash-lite` (`app/settings.py`) |
| LLM timeout | 8s | n/a | 15s (`_LLM_TIMEOUT_SECONDS`) |
| Legacy agents | `app/agents/` has the orchestrator | same | `app/agents/` holds only `__init__.py` |
| `/chat` | uses orchestrator | uses LangGraph | uses LangGraph |

- Proposal: make `app/settings.py` the single source and have the docs refer
  to it instead of restating values.

### M4. Split the two largest modules

`app/graph/nodes.py` (2,192 lines) and `app/services/evidence_policy.py`
(2,150 lines) hold most of the logic. Splitting `nodes.py` by node (guardrail,
retrieval, generation, verification) and `evidence_policy.py` by concern
(scope, measurement, inventory, tool status) would let each change touch one
file and one test module.

### M5. Prompt caching order

Gemini caches a shared prompt prefix implicitly. Keep static text first and
per-request text last. The candidate puts `{public_facts}` at the end of the
generation system prompt for this reason. Keep `today`, history, evidence and
the question in the human turn, which they already are.

## Suggested order

1. R1, R3, U4 (small, safety and correctness).
2. Prompt candidate from [PROMPT_OPTIMIZATION.md](PROMPT_OPTIMIZATION.md),
   gated by the full eval in both review modes.
3. U1, U5, R2, R4, each with its own eval delta.
4. U2, U3 (frontend).
5. M1-M4 as ongoing cleanup.
