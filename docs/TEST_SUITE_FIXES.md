# Test suite assessment follow-up

> This report records the test-suite work before legacy cleanup. [LEGACY_CLEANUP.md](LEGACY_CLEANUP.md) records the subsequent removals, dependency pruning, and restored 80% coverage floor.

Date: 2026-12-02 (America/Chicago)

## Task

Cross-check `docs/TEST_SUITE_ASSESSMENT.md`, implement supported fixes, and validate the result.

## User-visible outcome

The suite rejects unscripted provider and network calls, exercises real compiled graph transitions and HTTP delivery, and enforces the same coverage policy locally and in GitHub CI. Operational tests exposed and now cover fixes for hourly/burst rate limits and disabled-cache reporting.

## Acceptance criteria

- Pytest reads `pytest.ini`; GitHub CI and `scripts/test.sh` share its `app/` coverage scope and 65% minimum.
- Knowledge-route tests require the exact scripted answer, positive confidence, grounding approval, evidence, and recorded history.
- Compiled graph tests cover successful delivery, follow-up condensation, rejected grading with rewrite, empty-retrieval exhaustion, redirect, verifier errors, and final approval or rejection of a revision.
- Unexpected SDK generation, embedding, and socket calls fail the test instead of entering an application fallback.
- The degree correction test routes mocks by schema and checks the revised text independently. Missing-context and disabled-verifier tests require withholding and zero confidence.
- Fixture/source paths work outside the repository CWD. Frontend subprocesses consistently check Node availability and use an explicit CWD and timeout.
- Full local CI passes, including formatting, lint, coverage, dependency/static security checks, and native archive checks.

## Expected files

- `pytest.ini`, `scripts/test.sh`, `scripts/lint.sh`, `.github/workflows/deploy.yml`: active configuration, one shared test command, unused-import/local-variable checks for tests.
- `requirements-dev.txt`, `requirements-dev.lock`: declare safe XML parsing directly with the already locked `defusedxml` version.
- `tests/conftest.py`: collection-time environment/log isolation, fail-loud offline dependencies, reusable route isolation, ordered schema-aware SDK scripts.
- `tests/test_api.py`, `tests/test_integration.py`: HTTP contracts and actual compiled graph execution, replacing duplicated smoke assertions.
- `tests/test_operational_services.py`: fake-clock limiter checks, Redis/Firestore client doubles, language selection, webhook transport outcomes, cache status, and isolation controls.
- `app/services/rate_limiting.py`: record all five quota windows, enforce global hourly quotas, expire entries at exact boundaries, round up the longest wait across exhausted quotas, report the triggering limit, and support quotas above the old 1,000-entry storage cap.
- `app/services/cache_service.py`: report availability from initialized instance state.
- Existing regression modules: corrected assertions, removal of unused imports, absolute source/fixture paths, restored module docstrings, consistent frontend process guards, and one module-scoped lexical index fixture.

## Dependencies and assumptions

Use the repository's Python 3.12 virtual environment and installed Node/npm tooling. Python tests use fictional documents and scripted transports. Collection suppresses dotenv loading and file log handlers, substitutes test credentials, and disables external tracing and archive delivery. The existing real-SDK serialization test retains its `httpx.MockTransport`.

Production prompt strings and model defaults remain unchanged. No live LLM evaluation is required for this test and operational-service change. Scripted critic responses validate application control flow; they do not measure model factual accuracy.

Existing Chroma database changes and the owner's other untracked documents predate this work and are preserved.

## Verification

- Outside-CWD suite: **1,763 passed**, launched from `/private/tmp` without coverage.
- XML prompt assertions now use `defusedxml`, already present in the development lock and now declared directly.
- Before the rate-limit fix, new tests failed for endpoint hourly, global hourly, and burst enforcement. Those same cases pass after the fix, including exact expiry boundaries and rejection accounting.
- The disabled-cache test initially failed after removing global cache suppression. It now passes after restoring the dependency flag, and an empty initialized cache still reports active.
- Full local CI: formatting and lint pass; **1,763 Python tests pass**; the coverage minimum is enforced; dependency audit completes with the repository's existing reviewed exceptions; Bandit reports no medium/high findings; archive TypeScript checking and **50 native tests pass**; npm audit reports zero vulnerabilities.
- Measured `app/` coverage is **69.86%**, with legacy modules retained. Selected live-module coverage: graph workflow 100%, history store 98%, rate limiting 93%, language detection 81%, Google Chat alerts 77%.
- Additional Bandit scan explicitly includes both changed runtime services and the new operational test module, including working-tree files outside the script's committed-branch diff.
- Read-only Codex reviews identified fractional/overlapping retry delays and swallowed SDK script assertions. The fixes use rounded-up maximum delays and fail-loud script validation before response consumption. The last review confirmed the fractional block-expiry correction.
- Final exact-state `bash scripts/ci-local.sh` completed successfully with exit code **0**. All five stages passed after the last reviewed expiry correction.

## Evidence of completion

Commands:

```bash
PATH="$PWD/.venv/bin:$PATH" bash scripts/ci-local.sh
# From /private/tmp, using the repository virtual environment:
python -m pytest /Volumes/Bolaji_SSD/boladev_projects/ibola_chatbot/tests --no-cov -q -p no:cacheprovider
```

Coverage artifacts are `coverage.xml` and `htmlcov/index.html`. Read-only review and validation receipts are summarized above. Full run output is available in `/tmp/ibola-ci-final.log`; outside-CWD output is in `/tmp/ibola-cwd-tests.log`.

## Unresolved issues

No blockers remain for the implemented fixes.

Deferred assessment recommendations: deleting legacy modules, reorganizing regression files by domain, expanding coverage to `pipeline/` and `scripts/`, and broader tracing/Sheets coverage. The pinned Starlette TestClient emits one deprecation warning about its httpx transport; tests pass with the existing locked dependencies. Legacy code remains in the coverage denominator. History storage has no truncation policy, so a truncation test would invent a contract.

Corrections to the original assessment:

- The real graph starts `guardrail -> condense_query -> retrieve`. Condensation usually reuses fields from the guardrail response.
- The documented `medium` verifier setting is an experimental candidate. The current `low` default is consistent with its routing tests; those assertions are retained.
- Original conftest already disabled Langfuse explicitly. Reported network calls, timing, coverage totals, and trace exports are historical observations, not current measurements.
- `[tool:pytest]` is the `setup.cfg` form; `tox.ini`, like `pytest.ini`, uses `[pytest]`.
- Flake8 suppression also lives in `.flake8`. The new local and CI test-specific check enforces F401/F841 without changing the broader legacy lint policy.
- Missing static imports alone do not establish that deleting a legacy module is safe.
