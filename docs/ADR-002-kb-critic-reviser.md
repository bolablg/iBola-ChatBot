# ADR-002: Separate KB criticism from response revision

**Status:** Proposed, implemented locally pending quality gates
**Date:** 2026-11-30
**Deciders:** Project owner requested the two runtime roles

## Context

The existing grounding verifier both judges and rewrites drafts. Local recruiter
replays exposed rejected supported partial answers and revisions that lost a
requested unknown. Passing unit tests does not establish semantic quality or
acceptable latency. The latest full149 gate remains failed.

The owner requested a critic and a response reviser inspired by the Google ADK
course `llm_auditor` examples. This adaptation uses their separation of claim
assessment and minimal editing. Prompts and contracts are written for iBola;
the course critic's web and general-knowledge checks are excluded.

## Decision

Keep LangGraph, the existing Gemini adapter and the public `verify_grounding`
boundary. Inside it, run `KnowledgeBaseCritic`, conditionally `ResponseReviser`,
then a fresh critic check of the exact normalized revision. The critic reports
claims, source references, issues, completeness and preservation. It cannot
rewrite. The reviser edits only after a rejection and cannot authorize delivery.

A clean draft uses one critic invocation and retains its exact text. Editing
requires room for both revision and final approval in the existing three-SDK-call
budget, including transport and parse retries. No loop follows final rejection.
Provider failure, malformed reports and exhausted budgets withhold the draft.

The existing fact-free inventory observation is a separate deterministic path:
only the exact registered text saying all relevant labels were already listed
may use its current retrieved-label/conversation difference proof. It carries
`retrieved_inventory_conversation_coverage`, not critic approval. Modified text,
additional labels and every profile claim still require the critic. This keeps
the existing conversational proof without adding a model call to that path.

Only the selected KB text establishes facts. Per-invocation integer references
identify the exact selected evidence. Required strict boolean flags and validated
references prevent missing or malformed fields from implying approval. Every
profile claim needs supported evidence; a scoped documentation limit need not
have a source sentence declaring the omission. A hypothetical hiring scenario
does not turn real profile claims into nonfactual statements.

The critic sends a structural JSON Schema through the existing Gemini API.
Array and string size bounds are enforced by the unchanged local Pydantic
model on the actual returned JSON. Omitting only those wire constraints avoids
multiplying the provider's nested-array grammar states. Required fields, types,
enums and forbidden extra fields remain in both schemas. A parsed SDK object
cannot bypass validation of the actual response text.

Both roles preserve accurate requested facts, qualifiers and explicit unknowns.
The final critic compares against the original draft and must reject loss of
that content. The original draft and critique are comparison/feedback data,
never independent factual evidence. Existing deterministic scope checks remain
mandatory, and all normalization precedes final approval.

A required question-coverage checklist distinguishes requested attributes from
claims already present in the draft. An omitted attribute is a failure even
when all present claims are accurate. Final review must retain every initial
checklist name (trimmed, case sensitive), and may add independently discovered
requirements. The writer returns short optional uncertainty topics. The reviser
selects numbered checklist entries so the app retains their exact labels.
The app renders them in one localized sentence before the critic sees the
candidate. It also registers exact limits emitted by the existing evidence
policy when they apply. Each generated topic requires a matching
explicit-unknown checklist verdict referencing that candidate's rendered limit.
The verdict means that the topic answers the actual request and is unconfirmed
in the selected KB. A legacy policy sentence without a topic also requires a
linked accurate evidence-limit assessment. Numbered references identify
rendered text and establish no facts.

Invalid coverage becomes a missing requirement in a fresh validated report,
allowing one editor attempt within the same budget. The final critic checks
the exact revised text and the limits rendered for that candidate. The
internal topic list and critic report do not enter the API or archive.

Facet extraction and factual resolution remain model judgments. A checklist is
not a mechanical guarantee of completeness or relevance. Independent native
controls for requested unknowns, source associations and wrong-case substitutions,
plus the unchanged full149 gate, remain mandatory before release. An initial
critic that overlooks an attribute must not be treated as proof that it was
answered.

## Options Considered

| Option | Complexity | Calls on a clean draft | Consequence |
|--------|------------|------------------------|-------------|
| Separate roles inside the current verifier boundary | Moderate | One | Shared retry budget, existing API and routing |
| Add unconditional critic and editor graph nodes | Higher | At least two | Additional clean-path latency and budget coordination |
| Keep a combined judge and editor | Lower | One | Judgment and correction remain coupled |

## Trade-off Analysis

Separate reports make correction ownership explicit and prevent delivery of a
critic's unreviewed rewrite. Structured claim assessments add output tokens;
whether they improve quality or latency requires native evaluation. Minimal
revision and one conditional repair bound cost but can cause abstention after
provider retries consume the available budget.

## Consequences

- No new provider, paid service or agent framework is introduced.
- Prompt versions invalidate existing response caches.
- Critiques and rejected drafts stay internal. Anonymous R2 archives retain
  final delivered answers only, under their existing disabled-by-default policy.
- Historical tests that modeled a combined verdict/correction now script a
  critic report, a separate editor output and a final critic report. Their
  captured bad/good answers and factual acceptance criteria remain in place.
- Unit and native tests remain distinct evidence. No baseline or gate is reset.
- This local change does not authorize deployment or activate R2 capture.

## Action Items

1. [x] Record contracts and obtain the required read-only architecture review.
2. [x] Implement the two roles and shared bounded orchestration.
3. [ ] Verify delivery, evidence references, preservation and retry controls.
4. [ ] Complete full local CI/security and independent final source review.
5. [ ] Run native controls and the unchanged full149 baseline comparison.
6. [ ] Record measured quality, latency and remaining limitations before release.
