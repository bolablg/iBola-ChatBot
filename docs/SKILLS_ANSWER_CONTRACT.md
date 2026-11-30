# Capability-first skills answers

This contract implements the owner's three-turn example recovered from the
conversation "Simulate recruiter chats with iBola". The reference is preserved
locally under `local/focused-skills-r2-20261129/owner-dialogue.reference.json`.

## Requested behavior

A broad top, main, key or core skills question receives a concise list of five
supported capabilities. Each item describes work the person can perform. A
language, product or platform alone is not a capability. Supporting technologies
are supplied when requested and must retain their documented application and
responsibility limits.

An additional-skills follow-up uses the preceding conversation to avoid repeating
capabilities already delivered. History identifies the reference and repetition;
current retrieved evidence establishes the new facts. A technology follow-up
uses the capabilities being discussed rather than a universal tool inventory.
An ambiguous reference needs clarification. Missing evidence is stated honestly.

Real capability facts, their editorial order and supported technology links
belong in the KB. The prompt registry may contain fictional few-shot examples
of this conversational structure, but must not contain profile facts. The exact
delivered answer, including any deterministic restoration, still requires the
normal final grounding verification.

## Deliberate evaluation-contract revision

Production v1.2.10 requires the primary programming language in every broad
skills answer. Its generator, verifier and `preserve_primary_language` helper
enforce that old presentation policy. It conflicts with the new distinction
between capabilities and supporting tools.

Five canonical rows in `eval/golden.jsonl` encode the old policy:

| Case | Question | Superseded requirement |
| --- | --- | --- |
| `skill-001-fr` | Quelles sont les competences cles de Bolaji ? | Require the word `python` |
| `skill-overview-001` | What are his skills? | Require the word `python` |
| `skill-overview-002` | What skills does he have? | Require the word `python` |
| `skill-001` | What are Bolaji's key skills? | Require the word `python` |
| `skill-overview-001-fr` | Quelles sont ses compétences ? | Require the word `python` |

Before changing those assertions, the original complete golden file, all five exact
rows and their source hashes were preserved under
`local/focused-skills-r2-20261129/`. The change replaces only these five gold
answers and their obsolete language requirement with substantive capability
coverage assertions. A technology-only answer must fail the new contract.
The questions, IDs, language, category, tags and ordering remain unchanged, as
do all other 144 rows and every accepted baseline. This is an explicit oracle
revision for owner-requested behavior, not a claim that the old expectations
remain unchanged or that a baseline was reaccepted.

Final source review identified the three additional equivalent rows listed above before real-model evaluation. They receive the same explicit oracle revision under this owner-requested behavior; they are not exempted from the gate.

The helper's behavioral tests must retain proof-only restoration, conflicting
evidence abstention, idempotence and verifier-last authority for explicit
language/technology questions. New cases must reject language injection into
capability answers. Supplementary English/French conversation cases cover the
five-item opening, new additional skills, referent resolution, technology links
and unsupported expertise. Actual original-versus-revised evaluation outcomes
must be reported separately, with no lowered acceptance threshold.

## Validation boundary

The prior development-only security commit is `0f365fe`. Its 1,394 tests pass,
but reported coverage is about 63%; production's `[tool:pytest]` section does
not enforce its declared 80% threshold. This document does not repair, relax or
certify that inherited gate. Prompt changes require version bumps, a real eval
run and comparison with the unchanged accepted baseline before merge.

The source workbook contains draft rankings and rows marked `Needs review`.
This focused contract does not approve bulk importing its 43 skills or 85
technologies. Only evidence-reviewed mappings needed for this dialogue belong
in this change.

## French spelling correction found by native evaluation

The first full 149-case run produced a grounded answer for
`recruiter-adi-05-t5` with the phrase `première embauche` followed by the initial
four-person stage. All four model-judge scores were 10, but its `must_match`
alternative accepted only `premiere`. Regex checks use the original answer,
whereas substring checks already fold accents. The original result is preserved
locally in `evidence/native-full149.json`.

Before editing that row, this correction is recorded explicitly: accept
`premi[eè]re` in that one alternative. Keep the 100-character distance, the
four-person target, every other constraint, the full population and all accepted
baselines. This is a sixth revised oracle row, separate from the five skills
contract revisions. It changes spelling acceptance, not the required growth
stages or permission to infer a zero starting headcount. Negative controls must
still reject a missing initial stage and incorrect headcounts.

## Correction to inherited project-completion assertions

Native review and an offline replay found that two inherited completion rules
could require pipeline-observability details in an enterprise-metrics answer.
The quality-check rule triggered on any request for quality checks. The
report-user outcome rule triggered on a broad metrics/governance question and
reinserted the pipeline reporting-dispute quote after a repair removed it.
Retrieving both projects does not establish a shared implementation or outcome.

Before changing the inherited test, this conflict is recorded explicitly:
`test_missing_requested_details_restore_exact_scoped_quotes_and_are_idempotent`
currently requires all three quoted details, including the unrelated pipeline
checks and reporting disputes. Preserve its original `governance_retrieval.json`
fixture unchanged. The correct metrics-case assertion retains its own IAM and
Claude evidence and excludes those pipeline details. Separate positive controls
must retain the same pipeline quotes for an explicitly scoped pipeline request.
Mixed-project questions must not supply the missing project binding.

The companion `test_restored_correction_is_rechecked_as_delivered` also requires
the unrelated pipeline quality quote in that metrics answer. Correct its content
expectation while retaining, and testing both outcomes of, independent final
approval of the exact delivered text.

This narrows two completion rules and corrects their unit-test expectations.
It does not alter any evaluation question, gold answer, accepted baseline or
population, and does not permit delivery without final grounding verification.

## Local verification candidate and remaining gate

The candidate uses the existing Gemini verifier with medium reasoning. Generation
remains low and Flash-Lite routing remains minimal; explicit verifier settings
still override the default. Medium reasoning can increase ordinary token use and
latency on the existing account. This adds no provider or managed service.

Inherited routing and provenance assertions that assume the low verifier default
must now expect medium for verification only. Retain minimal guard/grading,
low generation and repair, existing output limits, legacy-family behavior,
explicit low overrides, cache separation and independent final re-verification.
This changes no factual, score, coverage or provider-call acceptance threshold.

The diagnostic source `2341aa39` used an environment override. All five native
semantic controls passed, including independent verification of repairs and
preservation of complete supported partial answers. Two full recruiter cases
passed facts and scored 10 on all judged dimensions. Their measured latencies
were 9.574 and 8.243 seconds, missing the diagnostic eight-second target.
The source-default change is a separate local candidate and does not turn that
diagnostic into an exact-artifact full benchmark pass.

The unchanged 149-case quality and p95 latency gates, plus the nine frozen
owner-dialogue cases, remain required before release acceptance. Neither a
two-case timing sample nor passing local CI establishes that result. This goal
prepares local commits; it authorizes no push, merge, deployment or hosted archive
activation. Archive capture remains disabled pending the later deployment
instruction and verified R2 account plan and usage evidence.
