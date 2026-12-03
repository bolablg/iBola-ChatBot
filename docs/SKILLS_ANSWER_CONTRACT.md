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
| `skill-overview-001` | What are his skills? | Require the word `python` |
| `skill-overview-002` | What skills does he have? | Require the word `python` |
| `skill-001` | What are Bolaji's key skills? | Require the word `python` |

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
capability answers. Supplementary English conversation cases cover the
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
