# Extracted iBola evaluation datasets

This folder is a movable export of the existing RAG project's tests. It also
includes a dataset adapted to the inspected `ibola-agent` project's actual
`agents-cli` evaluation format. The original tests and the new project's files
were left unchanged. No new questions or reference answers were generated.

Start with **`portfolio.agents-cli.json`** for the new project. Its records do not
contain old source paths, tool names, document IDs or absolute project paths.
Source paths in the portable JSONL files are provenance: they locate the original
files inside `source_snapshot.zip`, and are never opened by either evaluation
runner. Moving this folder does not require the old project to remain available.

## Contents

| File | Contents |
| --- | --- |
| `portfolio.agents-cli.json` | 165 reference cases in the target project's format: 139 single prompts and 26 continued conversations. |
| `portfolio.evalset.json` | The same 165 labeled cases in native Google ADK EvalSet format. |
| `golden_dataset.jsonl` | 156 original golden cases plus 9 focused-skills cases, with references, histories, constraints and provenance. |
| `test_inputs_dataset.jsonl` | 661 statically extracted test inputs and fixture observations. Reference answers are null; review before using these as answer-quality tests. |
| `implementation_dataset.jsonl` | All 666 Python test functions, their source, assertions, static parameter variants and unresolved parameterizations. |
| `retrieval_dataset.jsonl` | Retrieval/evidence-related subset of reference cases and extracted observations. These are not all labeled retrieval judgments. |
| `conversational_dataset.jsonl` | History/follow-up-related subset, including partially resolved implementation tests. |
| `negative_dataset.jsonl` | Off-topic, adversarial, unknown-detail and related cases selected by source category or test purpose. |
| `security_dataset.jsonl` | Security and guardrail cases selected by source category or test purpose. |
| `test_config.json` | Native ADK response matching configuration. |
| `target_project_compatibility.json` | Checked target files and hashes, runner commands, supported format and limitations. |
| `target_corpus_alignment.json` | Up to five candidate chunks per reference case, using actual IDs from the target's local cache. |
| `retrieval_source_mapping.json` | Current mapping status and the target tool's retrieval-observability limitation. |
| `extraction_manifest.json` | Source hashes, extraction counts, duplicate groups, unresolved cases and artifact hashes. |
| `validation_report.json` | Dataset/schema checks and local CI results, including the existing dependency-audit blocker. |
| `source_snapshot.zip` | Exact original bytes of all 103 source files, including Python tests, fixtures, reference datasets and archive-backend tests. |

The category subsets overlap. Do not add their counts or treat them as independent
train/test splits. `duplicate_group` groups identical question/history inputs;
different expectations remain separate. Split by group to prevent leakage.

## Use in the new project

Copy the dataset with the full source and destination paths, then change to the
new project's root and run the evaluation. `cp -i` asks before replacing an
existing destination file:

```bash
cp -i \
  "/Volumes/Bolaji_SSD/boladev_projects/ibola_chatbot/google_adk/evaluation/portfolio.agents-cli.json" \
  "/Volumes/Bolaji_SSD/Data Engineering/Get Certified - GCP/Professional Agentic Architect/ibola-agent/tests/eval/datasets/portfolio-imported.json"

cd "/Volumes/Bolaji_SSD/Data Engineering/Get Certified - GCP/Professional Agentic Architect/ibola-agent"

agents-cli eval run --dataset tests/eval/datasets/portfolio-imported.json --metrics custom_response_quality
```

This uses the inspected project's configured quality judge and its 4.0/5
threshold. It runs the agent and the judge, so it requires the new project's
normal model credentials and incurs its normal model usage. This extraction did
not run the agent or submit a live evaluation.

Single prompts use `prompt` plus `reference.response`. Follow-ups use
`agent_data.turns[].events[]`, with original user/assistant history followed by the
current user message. These shapes follow the target's dataset documentation and
existing dataset. The original reference answers remain unchanged except for the
owner-required replacement of U+2014 punctuation with comma-space.

For the native ADK alternative, copy its dataset and configuration first, then
run from the new project's root:

```bash
cp -i \
  "/Volumes/Bolaji_SSD/boladev_projects/ibola_chatbot/google_adk/evaluation/portfolio.evalset.json" \
  "/Volumes/Bolaji_SSD/Data Engineering/Get Certified - GCP/Professional Agentic Architect/ibola-agent/tests/eval/datasets/portfolio-imported.evalset.json"

cp -i \
  "/Volumes/Bolaji_SSD/boladev_projects/ibola_chatbot/google_adk/evaluation/test_config.json" \
  "/Volumes/Bolaji_SSD/Data Engineering/Get Certified - GCP/Professional Agentic Architect/ibola-agent/tests/eval/datasets/portfolio-imported.test_config.json"

cd "/Volumes/Bolaji_SSD/Data Engineering/Get Certified - GCP/Professional Agentic Architect/ibola-agent"

adk eval ./app tests/eval/datasets/portfolio-imported.evalset.json --config_file_path tests/eval/datasets/portfolio-imported.test_config.json
```

Native ADK replays earlier user prompts and regenerates assistant replies; it does not inject the
reference history verbatim. Its history behavior therefore differs from the
target's continued-conversation format.

The native config uses `response_match_score: 0.8`, a starting ROUGE threshold,
not a calibrated quality gate. No tool trajectory is specified because the new
architecture has different tools. Both the EvalSet and EvalConfig were validated
with the official Google ADK 2.16.0 Pydantic models.
The target dataset also passed Google Agents CLI 1.17.0's official
`EvaluationDataset` validation and its `split_case_history` parser for all 165
cases, without starting an agent or generating responses.

## Retrieval IDs and path compatibility

The old project used IDs such as `filename.txt::index`; the new cache uses
`doc_id__index`. Renaming their prefixes would imply an equivalence that has not
been established. The new project also splits and sources documents differently.

`target_corpus_alignment.json` lists actual candidate chunk IDs from 408 cached
website/local/resume chunks. It uses deterministic lexical overlap, does not run
the target's retriever, and does not establish relevance or factual agreement.
Drive-derived chunks are excluded from this alignment. No remote source was
accessed during target inspection.

All `expected_source_ids` remain empty pending relevance review. Candidate IDs
are explicitly separate from expected IDs. The new `search_knowledge_base` tool
currently returns title, source type, URL, score and snippet, but not chunk/doc
IDs. Source-level checks can use its URL/title; exact ID checks need retrieval
instrumentation in the new project. No target code was changed for this export.

The old reference answers were retained as regression expectations. They have
not been re-certified against the target corpus. A missing fact in the new KB is
a coverage issue to review, not permission to rewrite the expected answer or
invent a new source mapping.

## Expectations and missing ground truth

Only the two existing labeled JSONL datasets supply reference answers. Mock
outputs, captured failures, drafts and historical verdicts remain observations.
`answerable: null` means answerability was not explicitly labeled in the source;
use its category and original reference to interpret intended behavior.

`required_facts` and `forbidden_claims` retain the original `must_contain` and
`must_not_contain` expressions. They are matching rules, not newly certified fact
statements. Pipe-separated alternatives and regex strings are preserved, along
with evidence, grounding, routing, unknown-detail and action requirements in
`constraints` and `original_record`.

Neither built-in ADK response matching nor the target's LLM quality judge
deterministically executes those constraints. Do not claim the native evaluation
alone replaces the original quality gate. Port the relevant assertions into the
new project's scoring harness before enforcing them as release gates.

Extraction parses Python ASTs without importing tests or executing application
code. Every test definition is accounted for, but 32 parameterizations depend on
dynamic values and remain explicitly unresolved. Statically recognized query
fields/helper inputs are exported; other data remains in the source snapshots
and implementation records. Infrastructure, mocking and mutation tests need
adaptation before they become portable chatbot tests. TypeScript archive tests
are preserved in the snapshot rather than converted into portfolio questions.

## Validate or regenerate

Validation needs Python 3.11+ and no access to either project:

```bash
python validate_datasets.py
```

If Google ADK is installed, also check its official schema:

```bash
python validate_datasets.py --adk
```

Using an interpreter with Google Agents CLI installed, its models and history
parser can also be checked offline:

```bash
python validate_datasets.py --agents-cli
```

To reproduce from accessible source folders, run extraction then adaptation:

```bash
python extract_datasets.py --source-root OLD_PROJECT_ROOT
python adapt_for_project.py --target-root NEW_PROJECT_ROOT
python validate_datasets.py --adk
```

Paths are supplied at regeneration time, not embedded runtime dependencies.
The adapter reads target source files and cached KB metadata locally. It does not
import the target application, sync its KB, contact Drive, send messages, or edit
the new project. The manifest timestamps when the working-tree snapshot was
captured; it does not claim that the old repository's HEAD contains those bytes.

The native format and criterion were checked against the
[ADK evaluation documentation](https://google.github.io/adk-docs/evaluate/) and
[official EvalSet model](https://github.com/google/adk-python/blob/main/src/google/adk/evaluation/eval_set.py).

Local CI was run in an isolated snapshot to protect the owner's uncommitted
changes from its auto-format step. Format, lint and all 1,816 Python tests passed
with 85.84% coverage. The full pipeline stopped on existing `filelock==4.2.4`
dependency-audit findings. Archive-backend checks were then run separately:
TypeScript type checking, all 50 tests and npm audit passed. Dataset validation,
official runner schemas and the export scripts' medium/high severity security
scan passed. No live model evaluation was run.
