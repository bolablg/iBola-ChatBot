# Legacy cleanup

Date: 2026-12-02 (America/Chicago)

## Task

Remove unused legacy implementations and obsolete scaffolding, prune their dependencies, and verify the retained application.

## User-visible outcome

The repository has one active LangGraph implementation and one prompt registry. Unused agent/service stacks, debug assets, cache layers, and state/schema scaffolding are removed. Dependency locks and the development environment contain the retained stack. Setup and architecture documentation describe that implementation.

## Acceptance criteria

- No application, ingestion, evaluation, or workflow consumer imports a removed module.
- The seven dead modules and empty agent package remain absent under the retirement check.
- Canonical prompt bytes remain unchanged; test indexes use temporary storage and the existing workspace database is not reset or rebuilt.
- Retained dependency versions match the pre-cleanup locks, and dependency consistency checks pass.
- Local and GitHub test runs enforce an 80% `app/` coverage minimum.
- Full local CI passes formatting, lint, Python tests, security checks, archive typechecking/tests, and npm audit.

## Expected files

Deleted:

- `app/agents/collector_agent.py`
- `app/agents/retrievers.py`
- `app/agents/__init__.py`
- `app/services/advanced_memory.py`
- `app/services/agent_communication.py`
- `app/services/continuous_learning.py`
- `app/services/dynamic_guardrails.py`
- `app/services/knowledge_graph.py`
- `docs/prompts_optimized.py` (byte-identical copy of the canonical registry)
- `static/script_minimal.js` (unreferenced debugging script)
- `_conf/info` (placeholder text)

Related cleanup:

- Removed unused `GraphState` and `GradeDocuments`; the graph continues to use `WorkflowState`, and grounding retains `RenderedLimit`.
- Removed agent/session caches, accessors, and monitoring entries. Response caching and localized welcome caching remain; chat history continues through its Redis, Firestore, or memory backend.
- Removed unused cache/session settings, dynamic-guardrail paths, and routing settings that had no runtime consumers. The sample environment lists actual model, history, cache, and integration controls.
- Removed obsolete test import mocking. Normal service imports and narrowly scoped Chroma/embedding doubles avoid clearing newly imported native modules from `sys.modules`. Tests disable optional model downloads by default.
- Consolidated Flake8 settings in `.flake8`, removed unused imports/locals, and stopped suppressing F401/F841/F821/F811/E712/E722. Local and GitHub checks cover application, ingestion, scripts, evaluation, and tests.
- Updated README, agent context, graph/API/configuration references, and the canonical prompt link. The historical architecture assessment is explicitly marked as superseded.

## Dependencies and assumptions

Runtime locks shrink from **209 to 172 packages**. Development locks shrink from **276 to 213 packages**. All retained versions are unchanged. These are lock-entry counts across supported platforms, not a claim that every entry installs on the current host.

Removed direct runtime declarations: `langchain`, `langchain-google-genai`, `google-generativeai`, `faiss-cpu`, `duckduckgo-search`, `ddgs`, `streamlit`, `functions-framework`, `sse-starlette`, and `google-auth-oauthlib`. Removed unused development declarations: `pytest-mock`, `pytest-html`, `locust`, `mkdocs`, and `mkdocs-material`.

`requirements-constraints.txt` retains security version bounds without forcing otherwise unused libraries to install. Compatibility pins retain the previously tested grpc/protobuf transport versions. Both hash-checked locks were regenerated with `scripts/compile_requirements.sh`, and the project virtual environment was synchronized to the development lock. The resolver removed 62 installed packages on this host.

Active native Gemini, LangGraph, Chroma, document loaders, optional reranking, FastAPI, tracing, archive, Drive ingestion, and evaluation dependencies remain. Standalone operational scripts are retained even where they have no Python importers. No Drive sync, live LLM call, notification, deployment, or KB update was performed.

Existing private/local material, credentials, virtual environments other than the synchronized `.venv`, historical evaluation evidence, user documents, and database changes are preserved.

## Verification

- Focused graph, API, grounding, security, retrieval, packaging, and configuration-related checks: **95 passed**.
- `python -m pip check`: **No broken requirements found**.
- Lock comparison: no new packages and no retained-version changes.
- Strict unused/undefined-name checks pass across the active Python tree.
- Final exact-state local CI passed with **1,764 Python tests**, **85.77% coverage** against the restored 80% floor, **50 archive tests**, archive TypeScript checking, and security checks. npm audit reports zero vulnerabilities; Python audit uses the existing reviewed exception policy.
- Temporary-index regression and focused retrieval/grounding checks: **30 passed**, also **30 passed from outside the repository**. All workspace index files remain unchanged against the preserved snapshot after final CI.
- Read-only Codex source and storage-isolation reviews found no actionable defects.

## Evidence of completion

```bash
bash scripts/compile_requirements.sh
uv pip sync --python .venv/bin/python --require-hashes requirements-dev.lock
PATH="$PWD/.venv/bin:$PATH" bash scripts/ci-local.sh
```

Full CI receipt: `/tmp/ibola-cleanup-ci-final.log`. Dependency lock and environment receipts: `/tmp/ibola-cleanup-locks.log` and `/tmp/ibola-cleanup-sync.log`. The initial deletion manifest is `/tmp/ibola-legacy-deletions.json`.

Canonical prompt SHA-256, unchanged from before cleanup:
`6cfe1cc6c3b5e64c8c921e51fb67db4faecd73f31d2a9f160866f445b2b0d9ee`.

## Unresolved issues

A hash check exposed existing test collection opening the workspace Chroma index and changing index bytes before isolation was added. Those bytes were not backed up before the run, so exact byte restoration is not claimed. The database was not reset or rebuilt. Its current contents are preserved in `/tmp/ibola-cleanup-index-preserved`. Subsequent tests use temporary index storage; focused tests and final CI verified stable workspace database hashes.

No deletion is based solely on age or lack of imports for a documented command-line entrypoint. Live model evaluation was not rerun because the canonical prompts, model defaults, retrieval behavior, and KB were not changed. The pinned Starlette TestClient still emits its existing httpx transport deprecation warning.

The implemented cleanup and validation are complete. Existing local material and historical evidence were retained where there was no evidence they were disposable.
