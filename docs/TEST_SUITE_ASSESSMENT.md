# Test Suite Assessment and Recommendations

> Follow-up (2026-12-02): verified fixes, current validation, assessment corrections, and deferred recommendations are tracked in [TEST_SUITE_FIXES.md](TEST_SUITE_FIXES.md). The findings below describe the original snapshot.

**Date:** 2026-12-02
**Scope:** All 62 test modules (`tests/test_*.py`), `tests/conftest.py`, `tests/review_fixtures.py`, 25 fixture files under `tests/fixtures/`, `pytest.ini`, `scripts/test.sh`, and `.github/workflows/deploy.yml`.

## Executive Summary

The test suite contains 1,719 collected test items across 62 `tests/test_*.py` files (15,913 total Python lines including `conftest.py` and `review_fixtures.py`). All 1,719 items pass when run with `pytest tests/ -o addopts=""` (39.88s without coverage; 75.53s with `--cov=app`, reaching 67% statement coverage across `app/`).

Tests covering grounding constraints, prompt data boundaries, deterministic security guards, archive transport cryptography, security exception expiry, and evaluation gate/judge recovery are well targeted to the chatbot's real failure modes. However, the suite has several **direct contradictions**, **stale/dead mocks causing false-positive integration tests**, **1,106 statements of dead legacy code masking real operational coverage gaps**, and **structural fragmentation** from 25+ incident-specific regression files.

---

## 1. Contradictions and Misconfigurations

### 1.1 `pytest.ini` is silently ignored and contradicts CI and `scripts/test.sh`
- **Issue:** [pytest.ini](../pytest.ini) starts with `[tool:pytest]`. Pytest only recognizes `[tool:pytest]` in `setup.cfg` or `tox.ini`; in `pytest.ini` it requires `[pytest]`. As a result, every option in `pytest.ini` (`addopts`, `--strict-markers`, `--cov-fail-under=80`, `markers`, and `filterwarnings`) is silently ignored.
- **Contradiction:**
  - `pytest.ini` declares `--cov-fail-under=80`, whereas actual measured coverage across `app/` is **67%** (4,055 / 6,016 statements) and [.github/workflows/deploy.yml](../.github/workflows/deploy.yml#L98) runs `--cov-fail-under=35`.
  - [scripts/test.sh](../scripts/test.sh#L23) passes no `--cov-fail-under` flag, relying on `pytest.ini`. Fixing `[tool:pytest]` to `[pytest]` without updating the floor or removing dead code will immediately break `scripts/test.sh` and `scripts/ci-local.sh`.
  - `pytest.ini` defines `--strict-markers` and 6 custom markers (`unit`, `integration`, `performance`, `security`, `slow`, `cloud`), yet **0 tests** across all 62 files use any of them.

### 1.2 Stale `conftest.py` mocks make `test_api.py` and `test_integration.py` false-positive "E2E" tests
- **Issue:** [tests/conftest.py](../tests/conftest.py#L27-L76) uses `autouse=True` fixtures (`mock_google_services`, `mock_external_services`) to patch `langchain_google_genai.ChatGoogleGenerativeAI`, `langchain_google_genai.GoogleGenerativeAIEmbeddings`, and `langchain_google_genai.chat_models._chat_with_retry`.
- **Contradiction with runtime code:** The active pipeline ([app/graph/nodes.py](../app/graph/nodes.py) and [utils/embedder.py](../utils/embedder.py)) no longer uses `langchain_google_genai`; it calls `google.genai.Client` directly.
- **Observed impact:**
  - Neither [tests/test_api.py](../tests/test_api.py) nor [tests/test_integration.py](../tests/test_integration.py) mocks `google.genai.Client`. Calling `POST /chat` with `"Hi"` triggers 4 real outbound API calls to `generativelanguage.googleapis.com` (plus Langfuse span export attempts).
  - When those API calls fail (e.g., `403 Forbidden` offline or `401` with placeholder keys), every graph node hits its exception fallback and returns HTTP `200` with the 74-character refusal (`"I don't have enough verified information..."`, `confidence=0.0`, `grounding_checked=False`).
  - Both tests assert only `status_code == 200` and `len(result["answer"]) > 0`, so they pass even when 100% of LLM and embedding calls crash. This directly contradicts `test_integration.py`'s module docstring (`"These are the ONLY tests that validate the chatbot actually works end-to-end"`).
  - Additionally, `test_api.py` executes `with patch("config.validate_config"): from app.main import app` and instantiates `client = TestClient(app)` at **module import time**, causing `config.py` to call `load_dotenv()` on the workspace `.env` and initialize file logging (`local/logs/chatbot.log`) during pytest collection before fixtures run.

### 1.3 Individual test contradictions and accidental passes
- **Schema-unaware mock causing an accidental pass:** In [tests/test_answer_completeness.py](../tests/test_answer_completeness.py#L291-L320), `test_degree_completion_does_not_override_verifier_correction` sets `llm.with_structured_output.return_value.invoke.return_value = critic_report(is_grounded=False, issues=["degree"])`. When `ResponseReviser` runs, it expects `GeneratedAnswer`, receives a `CriticReport`, raises an internal exception caught by `verify_grounding_node`, and passes accidentally with `call_count == 2` and `assert "Data Director" not in result["answer"]` (even though `"Data Director"` is absent from both the test input and the fixture).
- **Incomplete fail-closed assertions:** In [tests/test_grounding_verifier.py](../tests/test_grounding_verifier.py#L79-L92) and [tests/test_grounding_verifier.py](../tests/test_grounding_verifier.py#L138-L149), `test_no_context_skips_verification` and `test_disabled_via_settings_skips` assert `result["grounding_checked"] is False` without asserting that the answer was withheld per ADR-001 (`"Do not release a draft if the grounding verifier is disabled or errors"`). Also, `test_chat_history_reaches_generation` sits inside `class TestVerifyGroundingNode` even though it tests `generate_node`.
- **Unused scripted SDK responses:** In [tests/test_grounding_scope_completion.py](../tests/test_grounding_scope_completion.py#L79-L103), `test_actual_separate_project_repair_survives_and_is_independently_verified` supplies 3 `side_effect` items for `recruiter-sda-05-t2`, but `verify_grounding_node` approves on call 1 (`generate.call_count == 1`), leaving 2 mocked responses unconsumed.
- **Tests pinned to exact versions and defaults:** [tests/test_reliability.py](../tests/test_reliability.py#L25-L58) and [tests/test_reliability.py](../tests/test_reliability.py#L214-L218) hardcode `PROMPT_VERSIONS["generate_professional"] == "3.43"` and default `thinking_level == "low"` on the verifier. Together with [tests/test_verifier_model_routing.py](../tests/test_verifier_model_routing.py#L62-L75), these tests directly conflict with the candidate `medium` verifier setting documented in [docs/SKILLS_ANSWER_CONTRACT.md](../docs/SKILLS_ANSWER_CONTRACT.md#L121-L131) and break on routine prompt version bumps.

---

## 2. Suitability for the Use Case

### 2.1 What is well suited
- **Deterministic policy and grounding guards:** `test_recruiter_evidence.py`, `test_numeric_grounding.py`, `test_answer_completeness.py`, `test_answer_agents.py`, `test_prompt_data_boundaries.py`, and `test_security_guards.py` directly enforce the system's core safety invariants (claim-level verification, XML data-boundary escaping, numeric qualifier preservation, and prompt-exfiltration defense).
- **Transport, privacy, and gate reliability:** `test_archive_transport.py`, `test_archive_capture.py`, `test_eval_trace_optout.py`, `test_eval_notification_optout.py`, `test_judge_format_recovery.py`, `test_recruiter_eval_gate.py`, and `test_security_exceptions.py` exercise real concurrency, HMAC signing, header opt-out isolation, and eval gate fail-closed rules.

### 2.2 Coverage blind spots and dead-code distortion
- **1,106 statements of dead legacy code at 0% coverage (18.4% of `app/`):** Seven modules inside `app/` have zero runtime or test references (other than `test_grounding_invariants.py` checking two of them for baked facts):
  - `app/agents/collector_agent.py` (146 stmts, 0%)
  - `app/agents/retrievers.py` (117 stmts, 0%)
  - `app/services/advanced_memory.py` (123 stmts, 0%)
  - `app/services/agent_communication.py` (164 stmts, 0%)
  - `app/services/continuous_learning.py` (206 stmts, 0%)
  - `app/services/dynamic_guardrails.py` (145 stmts, 0%)
  - `app/services/knowledge_graph.py` (205 stmts, 0%)
- **Under-tested live production modules:**
  - `app/services/google_chat_alert.py`: 28%
  - `app/services/rate_limiting.py`: 31% (`conftest.py` forces `DISABLE_RATE_LIMITING="true"` globally)
  - `app/services/google_sheets_logger.py`: 32%
  - `app/services/tracing.py`: 38%
  - `app/services/language_detection.py`: 40%
  - `app/services/logging_service.py`: 50%
  - `app/history_store.py`: 60% (Redis/Firestore paths untested)
  - `app/main.py`: 63% (validation error formatting, CORS, rate limit 429s, monitoring endpoints)
- **Compiled graph wiring gap:** 81 tests patch `app.graph.nodes._get_llm` and test individual node functions directly. Almost no test executes the compiled LangGraph graph (`create_rag_workflow().invoke(...)`) end-to-end with a deterministic fake `google.genai.Client` to verify state transitions across `condense -> guardrail -> retrieve -> grade -> rewrite -> generate -> verify_grounding`.
- **Unmeasured packages:** `pipeline/` and `scripts/` are omitted from `--cov` (`pytest tests/ --cov=app`), leaving ingestion and evaluation scripts unmeasured in coverage reports.

---

## 3. Structural and Maintainability Issues

| Issue | Scope / Examples | Impact |
| :--- | :--- | :--- |
| **Incident-era file sprawl and case duplication** | 25+ regression files and 25 fixture files (~1 MB). Case `recruiter-sde-01-t1` and `recruiter-sda-05-t2` each appear in **7 separate test files**; `recruiter-sde-03-t2` in **5**; `recruiter-adi-05-t5` in **4**. | High maintenance cost when `CriticReport` or `AgenticRAGService` contracts evolve; local `docs()`, `state()`, `response()`, and `fake_llm()` helpers are copy-pasted across files. |
| **Duplicated route-mocking setup** | `test_archive_capture.py`, `test_conversation_delivery.py`, and `test_eval_notification_optout.py` each repeat the same `monkeypatch` setup for `streaming._agentic_service`, `history_store._*`, and `streaming.cache_service`. | Fragile coupling to private module globals in `app/history_store.py` and `app/routes/streaming.py`. |
| **Redundant API/integration files** | `test_api.py` (69 lines) and `test_integration.py` (58 lines) test the exact same 3 routes (`/health`, `/welcome`, `/chat` with `"Hi"`). | Redundant slow runs (~4.7s combined) without meaningful assertions. |
| **Unused fixtures and suppressed lint** | `conftest.py` defines 4 unused `sample_*` fixtures (0 callers). Eleven test files import `CriticReport` without using it, hidden by `[tool.flake8] extend-ignore` ignoring `F401`, `F841`, `E402`, `E712`, `F811`, `E722`, `F821` in `pyproject.toml`. | Dead boilerplate accumulates unnoticed. |
| **Import-before-docstring & `sys.path` hacks** | 6 files import `tests.review_fixtures` before their module docstring (`__doc__` is `None`); `test_api.py` and `test_guardrail.py` still insert repo root into `sys.path`. | Breaks module docstrings and duplicates `conftest.py`. |
| **CWD-relative paths & inconsistent subprocess checks** | 12 test files use `Path("tests/fixtures/...")`, `Path("data/...")`, `Path("app/...")`, or `Path("eval/...")`; `test_grounding_invariants.py` shells out to `grep -ri ... app/`. In `test_recruiter_frontend.py`, the first test checks `shutil.which("node")`, passes `cwd`, and sets `timeout=20`, while the second test omits all three. | Tests fail if pytest is invoked from outside the repo root or on hosts without `node` / `grep`. |
| **Slow test hotspots** | `test_api.py` and `test_integration.py` each spend 1.01s on `psutil.cpu_percent(interval=1)` in `/health` plus failing Gemini calls. `test_skills_answer_contract.py` uses a function-scoped `lexical_search` fixture that re-chunks all `data/*.txt` files 9 times. 22 files perform `json.loads(...)` at import time. | Inflates collection time and local iteration time. |

---

## 4. Prioritized Recommendations

### P0: Fix Contradictions and False-Positive Tests
1. **Fix `pytest.ini` and align coverage thresholds:**
   - Rename `[tool:pytest]` to `[pytest]` in `pytest.ini`.
   - Set `--cov-fail-under` to match CI reality (or raise CI and `pytest.ini` together after removing dead legacy modules in `app/`), and either apply the declared markers (`unit`, `integration`, `security`, `slow`) or remove unused marker declarations so `--strict-markers` is meaningful.
   - Add `--cov=pipeline --cov=scripts` (or a dedicated coverage config) if ingestion and eval gates are release-critical.
2. **Replace obsolete `langchain_google_genai` mocks in `conftest.py`:**
   - Remove the dead `langchain_google_genai` patches and unused `sample_*` fixtures from `tests/conftest.py`.
   - Patch `google.genai.Client` cleanly (opt-in or autouse fail-closed mock that raises on unexpected unmocked calls so no test ever silently makes live network requests or falls back to `confidence=0.0`).
   - Isolate `config.py` / `logging_service` during tests so importing `app.main` does not load `.env` or write to `local/logs/chatbot.log`, and move `test_api.py`'s `TestClient` creation into a fixture.
3. **Fix broken/misleading test assertions:**
   - Merge `test_api.py` and `test_integration.py` into a single fast API contract test module with a deterministic mocked `google.genai.Client` (or workflow stub), asserting non-fallback answers, `grounding_checked`, and `psutil.cpu_percent` mocking so `/health` takes milliseconds instead of 2s.
   - Fix `test_answer_completeness.py::test_degree_completion_does_not_override_verifier_correction` to mock `with_structured_output` by schema (`CriticReport` vs `GeneratedAnswer`) and assert the real revision/rejection path.
   - Update `test_grounding_verifier.py` to assert fail-closed withholding when context is empty or the verifier is disabled, and move `test_chat_history_reaches_generation` out of `TestVerifyGroundingNode`.
   - Clean up unused `side_effect` items in `test_grounding_scope_completion.py` (`recruiter-sda-05-t2`).
   - In `test_reliability.py`, replace the brittle `PROMPT_VERSIONS["generate_professional"] == "3.43"` equality check with structural/version-presence checks (e.g., non-empty semver in `PROMPT_VERSIONS`), and read default model/thinking expectations from `LLMSettings` defaults or test explicit parameter overrides cleanly.

### P1: Close High-Value Coverage Gaps and Remove Dead Code
4. **Retire or exclude dead legacy modules in `app/`:**
   - Verify whether `app/agents/` (`collector_agent.py`, `retrievers.py`) and the 5 unreferenced `app/services/` modules (`advanced_memory.py`, `agent_communication.py`, `continuous_learning.py`, `dynamic_guardrails.py`, `knowledge_graph.py`) can be deleted or moved out of `app/`. Removing 1,106 dead statements would raise real `app/` coverage from 67% to ~82% overnight and clarify the true coverage signal.
5. **Add a true compiled-graph end-to-end test:**
   - Add tests calling `create_rag_workflow().invoke(...)` with a schema-aware fake `google.genai.Client` and in-memory retrieval docs covering: (a) happy path (`condense -> guardrail -> retrieve -> grade -> generate -> verify_grounding`), (b) low-relevance rewrite retry (`grade -> rewrite -> retrieve`), and (c) out-of-scope redirect path.
6. **Test under-covered operational services:**
   - Add focused unit tests for `app/services/rate_limiting.py` (window expiry, 429 enforcement, IP extraction), `app/history_store.py` (Redis/Firestore fallback and truncation), `app/services/language_detection.py` (EN/FR detection and edge inputs), `app/services/google_chat_alert.py`, and `app/main.py` validation/monitoring routes.

### P2: Consolidate Structure, Hygiene, and Speed
7. **Consolidate shared test helpers and fixtures:**
   - Move duplicated route-isolation setup (`streaming._agentic_service`, `history_store`, `cache_service`) into a shared `conftest.py` fixture (e.g., `isolated_routes`).
   - Add shared helpers in `tests/review_fixtures.py` (or a `tests/helpers.py`) for `make_docs(case)`, `make_state(case)`, and `schema_routed_llm(critic_responses, reviser_response)` instead of repeating them across 20+ files.
   - Gradually consolidate chronological patch files (`test_*_scope*`, `test_*_completion*`, `test_*_regressions*`) by domain (`evidence_policy`, `grounding_verification`, `retrieval_ranking`, `eval_gate`) while preserving the fixture JSON captures.
8. **Fix CWD sensitivity, scoping, and static hygiene:**
   - Replace all relative `Path("...")` calls with `ROOT = Path(__file__).resolve().parents[1]` (or a helper) and replace `subprocess.run(["grep", ...])` in `test_grounding_invariants.py` with pure Python file scanning.
   - Apply the same `shutil.which("node")`, `cwd=ROOT`, and `timeout=20` guards to both tests in `test_recruiter_frontend.py`.
   - Change `lexical_search` in `test_skills_answer_contract.py` to `scope="module"` or `scope="class"`, and load JSON fixtures via cached helper functions rather than at module import time.
   - Move `tests.review_fixtures` imports below module docstrings in the 6 affected files, remove `sys.path.insert` from `test_api.py` and `test_guardrail.py`, move `TestNegationAwareGrading` from `test_security_guards.py` to `test_recruiter_eval_gate.py`, and re-enable `F401`/`F841` in Flake8 for `tests/`.
