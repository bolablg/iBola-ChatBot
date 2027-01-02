# Agentic RAG Pipeline

The active implementation is a compiled LangGraph workflow. `AgenticRAGService` handles deterministic contact/security intents and session metadata around the graph. `/chat`, `/ask`, and `/ask-agentic` use the same verified knowledge-answer path.

## Graph topology

```mermaid
flowchart TD
    guardrail -->|score at least 60| condense_query --> retrieve --> grade_documents
    guardrail -->|score below 60| out_of_scope --> finish[END]
    grade_documents -->|relevant evidence or attempts exhausted| generate --> verify_grounding --> finish
    grade_documents -->|no relevant evidence, retries remain| rewrite_query --> retrieve
```

## Nodes

| Node | Behavior |
| --- | --- |
| `guardrail` | Scores scope, selects a category, and normally supplies standalone and English retrieval queries in one structured response. |
| `condense_query` | Reuses guardrail query fields, or resolves follow-ups/translates the retrieval query when those fields are unavailable. |
| `retrieve` | Runs shared hybrid search, focused evidence supplementation, and evidence preparation. Increments the retrieval-attempt counter. |
| `grade_documents` | Uses `BatchGradeResult.relevant_indices`, retaining required evidence facets. Falls back to substantial-content documents if provider grading errors. |
| `rewrite_query` | Produces a `QueryRewrite` before the next retrieval attempt. The default maximum is two retrieval attempts. |
| `generate` | Builds a budgeted, deduplicated evidence context and emits a `GeneratedAnswer`. Empty evidence yields a refusal with zero confidence. |
| `verify_grounding` | Applies evidence constraints, then runs a KB critic, conditional reviser, and independent final critic. Disabled or unavailable verification withholds the draft. |
| `out_of_scope` | Returns redirects with a fixed escalation to contact options and chat termination. |

## Provider configuration

`app/settings.py` defines answer, routing, generation, and verifier settings. The default answer and verifier model is `gemini-3.5-flash-lite`. `app/graph/nodes.py` uses the native synchronous `google.genai.Client`, with a 15-second provider timeout per attempt. Flash-Lite requests omit temperature and use thinking levels; Gemini 2.5 overrides use thinking budgets.

Grounding review shares a maximum of three provider calls, including retries. A revision requires fresh approval of the exact final text. Scripted SDK tests exercise delivery controls; live model evaluation remains the quality gate for retrieval or prompt changes.

## State and structured outputs

`WorkflowState` is a `TypedDict` used by `StateGraph`. Each node returns a partial dictionary update; fields not returned by that node remain in state. Query/history, routing, retrieved/graded/context documents, answer, confidence, verification status, retry counts, and reasoning steps travel through this state.

| Model | Purpose |
| --- | --- |
| `GuardrailScoring` | Scope scoring, classification, standalone query, English retrieval query |
| `CondensedQuery` | Standalone and retrieval forms when guardrail condensation is unavailable |
| `BatchGradeResult` | Relevant document indices |
| `QueryRewrite` | A retrieval query for the next attempt |
| `GeneratedAnswer` | Answer, confidence, and bounded unknown-detail metadata |
| `CriticReport` | Claim assessments, question coverage, and approval requirements |
| `RenderedLimit` | Immutable server-rendered limitation context for review |

The retired `GraphState` dataclass and single-document `GradeDocuments` schema are not part of the current graph.

## Implementation and verification

- `app/graph/workflow.py`: nodes, edges, routing, and compilation.
- `app/graph/nodes.py`: graph execution and native provider adapters.
- `app/graph/answer_agents.py`: separate KB critic and response reviser.
- `app/graph/prompts.py`: canonical versioned prompt registry.
- `app/graph/service.py`: API-facing service, deterministic intents, session metadata, evidence, and tracing.
- `tests/test_integration.py`: compiled-graph success, condensation, rewrite, exhaustion, redirect, repair, and verifier-failure controls.
- `tests/test_api.py`: HTTP delivery, grounding/evidence fields, validation, CORS, monitoring, and rate-limit responses.

Conversation history is stored by `app/history_store.py` using Redis, Firestore, or process memory. Response and localized welcome caching remain in `app/services/cache_service.py`. The retired agent/session cache scaffolding did not supply graph history.
