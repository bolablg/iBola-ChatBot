# Prompt and compatibility review

Date: 2026-12-01

The December 1 candidate passed the strict gate described below. Those results apply to that revision. The English-only candidate passed its own full evaluation on December 2.
The commit includes the structured critic/reviser prerequisites because HEAD used
the earlier combined verdict model. Historical ADR and project-suggestions drafts
remain outside this change.

## English grounding follow-up, v1.2.13

The v1.2.12 canary passed. Its subsequent production smoke run exposed a false refusal in the recruiter follow-up about personal service operation. The chatbot retrieved a confirmed absence of experience and the model described it correctly. The deterministic verifier misread the phrasing and withheld the answer. [Production smoke run](https://github.com/bolablg/iBola-ChatBot/actions/runs/47021715792)

A subsequent GitHub full eval also withheld two recruiter answers. The release adds exact, query-matched owner statements to the writer and reviewer context. For closed inventory questions, it copies complete, matching owner-confirmed rows and the retrieved non-use statement into a draft for the ordinary independent critic. It recognizes a redundant same-subject non-use clause and distinguishes a complete statement about missing budget evidence from an affirmative claim of authority. [Development eval on the preceding commit](https://github.com/bolablg/iBola-ChatBot/actions/runs/47028114717)

The shared prompt now asks for the actor, action and scope of confirmed non-use. The checker recognizes both direct statements and statements attributed to retrieved records. It compares the supported and claimed predicates on the same text span and preserves qualifiers such as “in production.” The percentage guard also handles the English forms “percent” and “per cent,” so a source-backed approximation survives when the writer spells out the unit. The Gemini critic schema requires at least one claim and one coverage row, matching local validation. Regression tests cover unrelated tools, narrower evidence, percentage points and ranges. The policy no longer uses French query terms for these English paths.

The editor only offers checklist topics that the answer schema can display. It retains the full checklist for independent review. When a two-sentence answer contains one unsupported sentence and one source-backed sentence, the editor can keep the exact supported sentence if it passes the local constraints. The critic must then approve the remaining answer against the original question and complete checklist. Drafts with internal instruction overlap enter the same revision loop before the final delivery filter.

Article requests can retrieve a published bibliography entry by matching its complete title to a retrieved article record. The selected chunk retains its original source identity. If the bibliography lists conflicting destinations, the lookup abstains. The shared prompt separates an article title from its URL, and the visitor label schema rejects internal policy identifiers.

Blank or duplicate critic checklist labels now fail structured validation early enough to use the existing bounded format retry. An invalid retry still withholds the answer.

A further GitHub run withheld one management answer. A replay showed the distinction: the answer said the record did not establish department budget authority, but the critic summarized that as working without budget ownership. When the conflict occurs only in an otherwise approving reviewer’s explanation, a fresh assessment checks the exact answer against the original evidence and checklist within the three-call budget. Repeated conflicts still withhold the answer. The writer receives the source qualifier and the complete capability names. The editor must correct an unsupported non-use claim explicitly, so an answer cannot pass the sentence-removal shortcut by listing only other tools. [GitHub eval that exposed the review failure](https://github.com/bolablg/iBola-ChatBot/actions/runs/47036080580)

Publication questions with a specific year also retrieve dated records from the published bibliography. A mention of the year in a title alone does not qualify a record.

Final reviews receive one required verdict slot per item on the original checklist. Each verdict still comes from the independent critic. Additional topics and any active evidence limits undergo the same validation. An approved server-generated limit retains its original wording through revision and must pass the final check again. If the critic repeats a verdict in the additional topics, the validator counts an identical verdict once and rejects a contradictory one. When a draft says a person never used a tool and the selected comparison only documents shared concepts, the writer can quote that comparison and its explicit evidence limit. The critic then reviews the corrected answer.

For broad skills questions, the writer can format the unique retrieved editorial capability list in its original order. Requests for a particular skill, an example or a comparison continue through general generation.

A hosted evaluation exposed an additional false refusal. The budget verifier treated a reviewer citation such as “supported by evidence” as an assertion of budget authority. It now recognizes complete statements describing the limits of a record. A statement that assigns an amount, confirms authority or appends an affirmative claim still requires direct support. [Hosted budget regression](https://github.com/bolablg/iBola-ChatBot/actions/runs/47041713546)

Full local CI passed with 2,371 Python tests and 50 archive tests. The independent review verified the corrected claim comparison. In the full Gemini run, 91 of 91 cases passed their factual checks and all 16 recruiter cases met their individual gates. Canonical fact accuracy was 100%. P95 answer latency was 6.299 seconds against the 8-second maximum. The run had 0 errors, 0 warnings and 0 judge errors. [Per-case results and baseline checksum](../eval/reports/english_grounding_v1_2_13.json)

## English-only candidate, December 2

The router and query rewriter produce English search text. The writer and reviser answer in English, and the critic checks the language before approval. Welcome messages, off-topic replies, contact actions and fallbacks use fixed English copy. Existing clients can send the language preference field.

The candidate keeps all 91 English golden cases and removes 58 French cases. Three skills cases and one spoken-language case now accept only the English expressions for their required facts. The suite includes 24 smoke cases and 16 recruiter regressions. The accepted baseline and its thresholds are unchanged.

Local CI passed with the locked Python dependencies. All 2,293 Python tests and 50 archive tests passed, along with formatting, lint, TypeScript and the configured security checks. The two frontend regression scripts also passed. A read-only Codex review found that a generated first redirect could bypass English enforcement. All redirect turns now use fixed English copy, and a second review verified the correction.

The source refresh updated 15 documents. All 24 document hashes matched the index manifest before evaluation. Gemini judged all 91 cases, and all 91 deterministic checks passed, including all 16 recruiter gates. Canonical fact accuracy was 100% and p95 answer latency was 4.963 seconds against an 8-second ceiling. The run had zero workflow errors, warnings or judge errors. The strict gate also passed on relevance (9.84), accuracy (9.82), helpfulness (9.64) and faithfulness (9.93). [Per-case results and baseline checksum](../eval/reports/english_candidate_2026-12-02.json)

## December 1 runtime changes

The registry adapts the optimization draft to the current structured writer,
KB-only critic, conditional reviser and independent final approval. It preserves
current prompt aliases, template variables and external API fields. There is no
combined/separate review-mode setting in this architecture.

- All graph model call sites use `format_data_prompt` to escape dynamic XML fields
  once, including partial defaults, routing, grading, rewriting, translations and
  review. Trusted system instructions remain separate from model input data.
- The writer emits supported prose and short uncertainty topics. The reviser
  selects numbered visitor-facing requirements. Server-owned policy rows cannot
  become selectable visitor topics; the full original report and requirements
  remain mandatory for the final critic.
- Every rendered limit needs its own accurate claim assessment and matching
  question coverage. Native schema branches prohibit incompatible claim kinds,
  statuses and unknown references; strict local validation remains authoritative.
- Request data separates the latest question from reference resolution. Source-
  scoped hints retain required details. Broad skills queries retain the canonical
  editorial capability section, with tool-specific and additional-skills requests
  excluded across every query line. Single-case metrics questions exclude an
  unrelated project's access-control context while retaining original retrieval
  results for diagnostics.
- On-call documentation limits are registered before review in English and French.
  Selected KB Q&A answers count as factual source records; conversation answers
  remain intent data and embedded instructions never override system rules.
- Scope parsing accepts singular possessive data-function wording and restrictive
  adverbs before the explicit data-function scope. Whole-company and multiple-model
  guards remain. Independent service predicates retain their own affiliations;
  unknown employer wording cannot erase a named project or establish production
  operation from a tool inventory.
- A function-local cache avoids repeating identical deterministic checks and
  rechecks changed text. No model answers or approval reports are cached by this fix.
- Current FlashLite routing and grading default to LOW reasoning. Explicit overrides
  and legacy model budgets remain available. The critic defaults to LOW; writer
  and reviser remain LOW. Native routing controls finished normally within their
  existing 750-token caps. Structured writer and critic floors remain 2048 and 4096.
  An optional generation override keeps role-specific configuration separate.
- Writer instructions require natural Unicode. One remaining encoding mismatch is
  recorded below; no indiscriminate HTML decoding was added.

Every affected prompt has a version bump. No profile facts were added to prompts
or runtime code. The existing three actual SDK-call review budget, fail-closed
behavior, selected evidence, supported-content checks and fresh approval of the
exact normalized final answer remain mandatory. No new em dash characters were added.

## Final diff review

The review found that topic-bearing limits could pass without their own accurate
claim assessment. The correction requires that assessment for every limit. Tests
remove only the claim while retaining valid coverage references and independently
exercise zero, one and both assessments for grouped topics.

Native diagnostics exposed an internal policy label being selected as a visitor
unknown. The editor now requires the same rendered-limit context as the critic and
numbers visitor requirements only. Tests verify that policy selection is rejected,
the original report stays unchanged, no internal label is delivered, and a missing
final policy assessment still withholds the answer. The exact captured failed draft
also passed a real critic/reviser/final-review control after this correction.

Read-only Codex planning and source reviews covered the implementation and negative
controls. Final source reviews reported no remaining actionable defects.

## December 1 eval against the accepted baseline

The full 149-case run used `gemini-3.5-flash-lite`, pinned judge `gemini-2.5-pro`
and concurrency 4. It used the unchanged scoring harness and strict gate. Private
SDK diagnostics changed neither model inputs nor scoring. CI finished before the
timed run. Baseline and golden dataset bytes remain unchanged.

| Measure | Final candidate | Required | Result |
| --- | ---: | ---: | --- |
| Canonical fact accuracy | 99.24% | >= 98% | Pass |
| Recruiter individual gates | 19/19 | All facts, accuracy and faithfulness >= 8 | Pass |
| p95 answer latency | 5.523s | <= 8s | Pass |
| Relevance | 9.96 | Baseline 10, drop <= 2 | Pass |
| Accuracy | 9.89 | Baseline 10, drop <= 2 | Pass |
| Helpfulness | 9.79 | Baseline 9.67, drop <= 2 | Pass |
| Faithfulness | 9.96 | Baseline 10, drop <= 2 | Pass |
| Workflow / judge errors | 0/0 | 0/0 | Pass |

`met-006-fr` emitted U+0081 control characters in accented French words. Its
qualifier substring check failed; judge scores were 10/10/9/10. This deterministic
failure remains in the per-case results and was not waived or reclassified.

The preceding run of the same candidate had one TLS transport error. Its failed
report is retained locally; the complete run was repeated without changing code
or scoring. The final run has no workflow, warning or judge errors.

The accepted baseline records 117 cases and an older answer model. Passing it
establishes the existing quality floor, rather than a controlled comparison with
the previously active prompts or a guarantee of identical future model responses.

Baseline SHA-256: `72cdabdd534e6233c0dfd813b68cebbd651fa8a15e1391bcbd6c0fac66ade70c`.
Exact case IDs, source hashes, model settings and all 140 model-path prompt-version
records were verified. Nine existing deterministic paths do not emit prompt versions.

## Validation and artifacts

Full isolated CI passed: 1,719 Python tests, 50 archive tests, formatting, lint,
Python security checks, archive typechecking and npm audit. Python audit uses the
repository's existing allowed findings. The archive `ws` 8.23.0 override clears the
npm audit and is a separate validation-prerequisite commit.

- [Committed 149-case result summary](../eval/reports/prompt_compatibility_2026-12-01.json)
- [Full local report](../local/prompt_repair/eval_commit_final.json)
- [Strict gate output](../local/prompt_repair/gate_commit_final.txt)
- [Validated source manifest](../local/prompt_repair/commit_final_manifest.json)
- [Isolated CI log](../local/prompt_repair/ci_commit_routing.log)
- [Canonical prompt registry](../app/graph/prompts.py)

The tracked result summary preserves per-case checks, scores, timing, effective
model settings, prompt versions and hashes. Raw reports, traces and backups stay
local under `local/prompt_repair/`.

```bash
python scripts/run_eval.py \
  --model gemini-3.5-flash-lite --judge-model gemini-2.5-pro \
  --concurrency 4 --report-path local/prompt_repair/eval_commit_final.json
python scripts/eval_gate.py \
  --report local/prompt_repair/eval_commit_final.json \
  --baseline eval/accepted_baseline.json --strict
bash scripts/ci-local.sh
```
