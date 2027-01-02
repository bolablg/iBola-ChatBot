#!/usr/bin/env python3
"""Validate this movable bundle offline; optionally use installed ADK models."""

import ast
import hashlib
import json
import zipfile
from pathlib import Path


def validate(folder=None, use_adk=False, use_agents_cli=False):
    folder = Path(folder or Path(__file__).resolve().parent)
    manifest = json.loads((folder / "extraction_manifest.json").read_text())
    for artifact in manifest["artifacts"]:
        data = (folder / artifact["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == artifact["sha256"], artifact["file"]
    datasets = {}
    for path in folder.glob("*.jsonl"):
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        assert len({r["id"] for r in rows}) == len(rows), path.name
        datasets[path.name] = rows
    golden = datasets["golden_dataset.jsonl"]
    inputs = datasets["test_inputs_dataset.jsonl"]
    implementation = datasets["implementation_dataset.jsonl"]
    by_id = {r["id"]: r for r in golden + inputs}
    assert len(by_id) == len(golden) + len(inputs)
    assert len(golden) == manifest["counts"]["reference_cases"]
    assert len(inputs) == manifest["counts"]["static_input_and_observation_cases"]
    assert len(implementation) == manifest["counts"]["test_functions"]
    for row in inputs:
        assert row["ground_truth_status"] == "missing"
        assert row["turns"][0]["reference_answer"] is None
    for facet in ("retrieval", "conversational", "negative", "security"):
        rows = datasets[facet + "_dataset.jsonl"]
        assert {r["id"] for r in rows} == {
            k for k, r in by_id.items() if facet in r["facets"]
        }
        assert all(r == by_id[r["id"]] for r in rows)
    with zipfile.ZipFile(folder / "source_snapshot.zip") as archive:
        assert set(archive.namelist()) == {
            s["source_file"] for s in manifest["source_files"]
        }
        definitions = set()
        for source in manifest["source_files"]:
            data = archive.read(source["source_file"])
            assert hashlib.sha256(data).hexdigest() == source["sha256"]
            if source["source_file"].startswith("tests/") and source[
                "source_file"
            ].endswith(".py"):
                tree = ast.parse(data.decode())
                definitions.update(
                    (source["source_file"], n.lineno, n.name)
                    for n in ast.walk(tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and n.name.startswith("test_")
                )
        exported = {
            (
                r["provenance"]["source_file"],
                r["provenance"]["line"],
                r["provenance"]["test_function"].rsplit(".", 1)[-1],
            )
            for r in implementation
        }
        assert definitions == exported, "Unaccounted Python test definition"
        for row in golden:
            p = row["provenance"]
            original = json.loads(
                archive.read(p["source_file"]).decode().splitlines()[p["line"] - 1]
            )
            normalized = json.loads(
                json.dumps(original, ensure_ascii=False).replace(chr(0x2014), ", ")
            )
            assert normalized == row["original_record"]
            assert row["turns"][0]["reference_answer"] == normalized["gold"]
            assert row["turns"][0]["question"] == normalized["question"]
    evalset = json.loads((folder / "portfolio.evalset.json").read_text())
    assert len(evalset["eval_cases"]) == len(golden)
    assert len({r["eval_id"] for r in evalset["eval_cases"]}) == len(golden)
    for case in evalset["eval_cases"]:
        row = by_id[case["eval_id"]]
        pairs = [
            *row["history"],
            [row["turns"][0]["question"], row["turns"][0]["reference_answer"]],
        ]
        assert len(case["conversation"]) == len(pairs)
        for invocation, (question, answer) in zip(case["conversation"], pairs):
            assert invocation["user_content"] == {
                "role": "user",
                "parts": [{"text": question}],
            }
            assert invocation["final_response"] == {
                "role": "model",
                "parts": [{"text": answer}],
            }
            assert "intermediate_data" not in invocation
        assert "session_input" not in case
    for row in by_id.values():
        assert row["turns"][0]["expected_source_ids"] == []
        assert row["retrieval_mapping"]["status"] == "unmapped"
    target_dataset = folder / "portfolio.agents-cli.json"
    if target_dataset.exists():
        target_cases = json.loads(target_dataset.read_text())["eval_cases"]
        assert {c["eval_case_id"] for c in target_cases} == {r["id"] for r in golden}
        assert len(target_cases) == len(golden)
        for case in target_cases:
            row = by_id[case["eval_case_id"]]
            turn = row["turns"][0]
            assert case["reference"]["response"] == {
                "role": "model",
                "parts": [{"text": turn["reference_answer"]}],
            }
            if row["history"]:
                events = case["agent_data"]["turns"][0]["events"]
                pairs = [*row["history"], [turn["question"], None]]
                expected = []
                for question, answer in pairs:
                    expected.append(
                        {
                            "author": "user",
                            "content": {"role": "user", "parts": [{"text": question}]},
                        }
                    )
                    if answer is not None:
                        expected.append(
                            {
                                "author": "agent",
                                "content": {
                                    "role": "model",
                                    "parts": [{"text": answer}],
                                },
                            }
                        )
                assert events == expected
                assert "prompt" not in case
            else:
                assert case["prompt"] == {
                    "role": "user",
                    "parts": [{"text": turn["question"]}],
                }
                assert "agent_data" not in case
        alignment = json.loads((folder / "target_corpus_alignment.json").read_text())
        known_chunks = {c["chunk_id"]: c for c in alignment["chunk_inventory"]}
        assert len(known_chunks) == alignment["included_chunks"]
        for case in alignment["cases"]:
            assert case["expected_source_ids"] == []
            assert not case["scorable_retrieval_ground_truth"]
            for candidate in case["candidate_sources"]:
                assert candidate["chunk_id"] in known_chunks
                actual = known_chunks[candidate["chunk_id"]]
                assert actual["doc_id"] == candidate["doc_id"]
                assert actual["content_hash"] == candidate["content_hash"]
    for path in folder.iterdir():
        if path.suffix in {".json", ".jsonl", ".py", ".md"}:
            assert chr(0x2014) not in path.read_text(), path.name
    if use_adk:
        from google.adk.evaluation.eval_config import EvalConfig
        from google.adk.evaluation.eval_set import EvalSet

        EvalSet.model_validate(evalset)
        EvalConfig.model_validate_json((folder / "test_config.json").read_text())
    if use_agents_cli:
        from google.agents.cli._agent_platform_types import types
        from google.agents.cli.eval.cmd_generate import split_case_history

        typed = types.EvaluationDataset.model_validate_json(target_dataset.read_text())
        assert len(typed.eval_cases) == len(golden)
        for case in typed.eval_cases:
            prior, prompt = split_case_history(case)
            row = by_id[case.eval_case_id]
            assert prompt.parts[0].text == row["turns"][0]["question"]
            assert len(prior) == len(row["history"]) * 2
    return {
        "validated": True,
        "adk_schema_validated": use_adk,
        "agents_cli_schema_validated": use_agents_cli,
        "reference_cases": len(golden),
        "test_functions": len(implementation),
        "input_and_observation_cases": len(inputs),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adk", action="store_true", help="Also validate with installed google-adk"
    )
    parser.add_argument(
        "--agents-cli",
        action="store_true",
        help="Also validate using installed agents-cli models and history parser",
    )
    arguments = parser.parse_args()
    print(
        json.dumps(
            validate(use_adk=arguments.adk, use_agents_cli=arguments.agents_cli),
            indent=2,
        )
    )
