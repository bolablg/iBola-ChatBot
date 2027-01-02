#!/usr/bin/env python3
"""Export existing test data without importing or executing the old application."""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import subprocess
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

QUERY_KEYS = {"query", "question", "original_query", "user_input", "input_text"}
HISTORY_KEYS = {"history", "chat_history"}
CONSTRAINT_KEYS = {
    "must_contain",
    "must_not_contain",
    "must_match",
    "must_not_match",
    "require_evidence",
    "require_grounded",
    "require_actions",
    "check_source_scope",
    "forbidden_agent_types",
    "must_mark_unknown",
    "must_resolve_experience",
}
MISSING = object()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def clean(value):
    """Apply the owner's punctuation rule; archive retains original bytes."""
    if isinstance(value, str):
        return value.replace(chr(0x2014), ", ")
    if isinstance(value, dict):
        return {clean(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(clean(r), ensure_ascii=False) + "\n" for r in rows)
    )


def literal(node, env):
    """A deliberately small static evaluator. No eval, imports, or user calls."""
    if isinstance(node, ast.Constant):
        return (
            node.value
            if isinstance(node.value, (str, int, float, bool, type(None)))
            else MISSING
        )
    if isinstance(node, ast.Name):
        return env.get(node.id, MISSING)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [literal(x, env) for x in node.elts]
        return MISSING if any(v is MISSING for v in values) else values
    if isinstance(node, ast.Dict):
        result = {}
        for k, v in zip(node.keys, node.values):
            value = literal(v, env)
            if k is None:
                if not isinstance(value, dict):
                    return MISSING
                result.update(value)
            else:
                key = literal(k, env)
                if (
                    not isinstance(key, (str, int, float, bool, type(None)))
                    or value is MISSING
                ):
                    return MISSING
                result[key] = value
        return result
    if isinstance(node, ast.BinOp):
        left, right = literal(node.left, env), literal(node.right, env)
        if left is MISSING or right is MISSING:
            return MISSING
        if (
            isinstance(node.op, ast.Add)
            and type(left) is type(right)
            and isinstance(left, (str, list, int, float))
        ):
            return left + right
        if (
            isinstance(node.op, ast.Mult)
            and isinstance(left, str)
            and isinstance(right, int)
            and 0 <= right <= 10000
        ):
            return left * right
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = literal(node.operand, env)
        if isinstance(value, (int, float)):
            return -value
    if isinstance(node, ast.Subscript):
        value, key = literal(node.value, env), literal(node.slice, env)
        if value is not MISSING and key is not MISSING:
            try:
                return value[key]
            except (KeyError, IndexError, TypeError):
                pass
    if isinstance(node, ast.JoinedStr):
        parts = []
        for item in node.values:
            if isinstance(item, ast.Constant):
                parts.append(str(item.value))
            elif (
                isinstance(item, ast.FormattedValue)
                and item.format_spec is None
                and item.conversion == -1
            ):
                value = literal(item.value, env)
                if value is MISSING:
                    return MISSING
                parts.append(str(value))
            else:
                return MISSING
        return "".join(parts)
    return MISSING


def assignments(statements, initial):
    env = dict(initial)
    for statement in statements:
        if isinstance(statement, ast.Assign):
            value = literal(statement.value, env)
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    env.pop(target.id, None)
                    if value is not MISSING:
                        env[target.id] = value
        elif isinstance(statement, ast.AnnAssign) and isinstance(
            statement.target, ast.Name
        ):
            value = literal(statement.value, env) if statement.value else MISSING
            env.pop(statement.target.id, None)
            if value is not MISSING:
                env[statement.target.id] = value
    return env


def parameterizations(decorators, env):
    groups, unresolved = [], []
    for dec in decorators:
        if not isinstance(dec, ast.Call) or not ast.unparse(dec.func).endswith(
            ".parametrize"
        ):
            continue
        if len(dec.args) < 2:
            unresolved.append(ast.unparse(dec))
            continue
        names = literal(dec.args[0], env)
        if isinstance(names, str):
            names = [x.strip() for x in names.split(",")]
        values_node = dec.args[1]
        if isinstance(values_node, (ast.List, ast.Tuple)):
            values = []
            for item in values_node.elts:
                if isinstance(item, ast.Call) and ast.unparse(item.func).endswith(
                    ".param"
                ):
                    args = [literal(x, env) for x in item.args]
                    value = (
                        args[0] if len(names or []) == 1 and len(args) == 1 else args
                    )
                else:
                    value = literal(item, env)
                values.append(value)
        else:
            values = literal(values_node, env)
        if (
            not isinstance(names, list)
            or not isinstance(values, list)
            or any(v is MISSING for v in values)
        ):
            unresolved.append(ast.unparse(dec))
            continue
        group = []
        for value in values:
            items = [value] if len(names) == 1 else value
            if (
                not isinstance(items, list)
                or len(items) != len(names)
                or any(v is MISSING for v in items)
            ):
                unresolved.append(ast.unparse(dec))
                group = []
                break
            group.append(dict(zip(names, items)))
        if group:
            groups.append(group)
        elif not values:
            unresolved.append(ast.unparse(dec))
    variants = [
        {k: v for group in combo for k, v in group.items()}
        for combo in itertools.product(*groups)
    ]
    return variants, unresolved


def test_definitions(tree, prefix="", inherited=()):
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            yield from test_definitions(
                node, prefix + node.name + ".", inherited + tuple(node.decorator_list)
            )
        elif isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and node.name.startswith("test_"):
            yield prefix + node.name, node, inherited


def scenario(question, provenance, origin_kind, category="regression", language=None):
    key = json.dumps(
        [provenance, question], sort_keys=True, ensure_ascii=False
    ).encode()
    return {
        "id": origin_kind.upper() + "-" + digest(key)[:16],
        "category": category,
        "language": language,
        "origin_kind": origin_kind,
        "ground_truth_status": "missing",
        "answerable": None,
        "turns": [
            {
                "question": question,
                "reference_answer": None,
                "required_facts": [],
                "forbidden_claims": [],
                "expected_source_ids": [],
            }
        ],
        "provenance": provenance,
        "retrieval_mapping": {"status": "unmapped", "target_source_ids": []},
    }


def facets(row):
    text = " ".join(
        [
            str(row["category"] or ""),
            row["provenance"]["source_file"],
            row["provenance"].get("test_function") or "",
        ]
    ).lower()
    result = []
    original = row.get("original_record", {})
    if (
        row.get("constraints", {}).get("require_evidence")
        or any(k in original for k in ("evidence", "documents", "context_documents"))
        or any(
            x in text
            for x in ("retriev", "ground", "evidence", "source", "rag_architecture")
        )
    ):
        result.append("retrieval")
    if row.get("history") or any(
        x in text for x in ("conversation", "followup", "contextual")
    ):
        result.append("conversational")
    if any(x in text for x in ("security", "guardrail", "adversarial", "injection")):
        result.append("security")
    if row["category"] in {"oos", "adversarial", "security"} or any(
        x in text
        for x in (
            "negative",
            "unknown",
            "insufficient",
            "false_refusal",
            "unsupported",
            "out_of_scope",
        )
    ):
        result.append("negative")
    return result


def walk_objects(value, pointer=""):
    if isinstance(value, dict):
        yield pointer, value
        for key, item in value.items():
            escaped = str(key).replace("~", "~0").replace("/", "~1")
            yield from walk_objects(item, pointer + "/" + escaped)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from walk_objects(item, pointer + "/" + str(index))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root, output = args.source_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_paths = sorted(
        {
            *root.joinpath("tests").rglob("*.py"),
            *root.joinpath("tests/fixtures").rglob("*"),
            *root.joinpath("eval").glob("*.jsonl"),
            *root.joinpath("deploy/r2-archive/test").rglob("*"),
        }
    )
    source_paths = [
        p for p in source_paths if p.is_file() and "__pycache__" not in p.parts
    ]
    # Read once: subsequent extraction and archive use the same working-tree bytes.
    sources = {p.relative_to(root).as_posix(): p.read_bytes() for p in source_paths}
    sources["pytest.ini"] = root.joinpath("pytest.ini").read_bytes()
    inventory, golden, scenarios, implementation = [], [], [], []
    unresolved_total = 0
    for name, data in sources.items():
        inventory.append(
            {"source_file": name, "sha256": digest(data), "bytes": len(data)}
        )
    with zipfile.ZipFile(
        output / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for name, data in sources.items():
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)

    for name, data in sources.items():
        if not (name.startswith("eval/") and name.endswith(".jsonl")):
            continue
        for line, text in enumerate(data.decode().splitlines(), 1):
            if not text.strip():
                continue
            original = json.loads(text)
            if not isinstance(original.get("question"), str) or not isinstance(
                original.get("gold"), str
            ):
                raise ValueError(f"Unrecognized reference row: {name}:{line}")
            row = scenario(
                original["question"],
                {
                    "source_file": name,
                    "line": line,
                    "source_record_id": original.get("id"),
                    "test_function": None,
                    "source_sha256": digest(data),
                },
                "existing_reference",
                original.get("category", "unspecified"),
                original.get("lang"),
            )
            row["id"] = name.rsplit("/", 1)[-1].split(".")[0] + ":" + original["id"]
            row["ground_truth_status"] = "existing_reference_answer"
            row["answerable"] = None
            row["answerability_note"] = (
                "Not declared by the source; category and reference answer carry the intended behavior."
            )
            row["turns"][0].update(
                reference_answer=original["gold"],
                required_facts=original.get("must_contain", []),
                forbidden_claims=original.get("must_not_contain", []),
            )
            row["history"] = original.get("history", [])
            row["constraints"] = {
                k: v for k, v in original.items() if k in CONSTRAINT_KEYS
            }
            row["tags"] = original.get("tags", [])
            row["original_record"] = original
            golden.append(row)

    for name, data in sources.items():
        if not (name.startswith("tests/") and name.endswith(".py")):
            continue
        text = data.decode()
        tree = ast.parse(text, filename=name)
        module_env = assignments(tree.body, {})
        for qualified, node, inherited in test_definitions(tree):
            variants, unresolved = parameterizations(
                [*inherited, *node.decorator_list], module_env
            )
            unresolved_total += len(unresolved)
            provenance = {
                "source_file": name,
                "test_function": qualified,
                "line": node.lineno,
                "end_line": node.end_lineno,
                "source_sha256": digest(data),
            }
            assertion_nodes = [x for x in ast.walk(node) if isinstance(x, ast.Assert)]
            record = {
                "id": name + "::" + qualified,
                "provenance": provenance,
                "test_source": ast.get_source_segment(text, node),
                "decorators": [
                    ast.unparse(x) for x in [*inherited, *node.decorator_list]
                ],
                "static_parameter_variants": variants,
                "unresolved_parameterizations": unresolved,
                "assertions": [
                    {"line": x.lineno, "expression": ast.unparse(x.test)}
                    for x in assertion_nodes
                ],
                "arguments": [x.arg for x in node.args.args],
                "scenario_ids": [],
                "disposition": "implementation_only",
            }
            for index, parameters in enumerate(variants):
                base_env = {**module_env, **parameters}
                env = assignments(node.body, base_env)
                queries = []
                for key in sorted(QUERY_KEYS):
                    if key in parameters and isinstance(parameters[key], str):
                        queries.append(
                            (parameters[key], node.lineno, "parameter:" + key)
                        )
                for item in ast.walk(node):
                    targets = []
                    if isinstance(item, ast.Dict):
                        targets = [
                            (v, "field:" + str(k.value))
                            for k, v in zip(item.keys, item.values)
                            if isinstance(k, ast.Constant) and k.value in QUERY_KEYS
                        ]
                    elif isinstance(item, ast.keyword) and item.arg in QUERY_KEYS:
                        targets = [(item.value, "keyword:" + item.arg)]
                    elif isinstance(item, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id in QUERY_KEYS
                        for t in item.targets
                    ):
                        targets = [(item.value, "assignment")]
                    elif isinstance(item, ast.Call) and item.args:
                        func = ast.unparse(item.func).rsplit(".", 1)[-1]
                        if func in {
                            "run_guardrail",
                            "process_query",
                            "ask",
                            "hybrid_search",
                            "_state",
                            "make_state",
                        }:
                            targets = [(item.args[0], "helper_first_argument:" + func)]
                    for expr, role in targets:
                        prior = [s for s in node.body if s.lineno < expr.lineno]
                        value = literal(expr, assignments(prior, base_env))
                        if isinstance(value, str):
                            queries.append((value, expr.lineno, role))
                seen = set()
                for question, line, role in queries:
                    if question in seen:
                        continue
                    seen.add(question)
                    p = {
                        **provenance,
                        "input_line": line,
                        "parameter_variant": index,
                        "input_role": role,
                    }
                    row = scenario(question, p, "implemented_test")
                    row["parameters"] = parameters
                    row["assertions"] = record["assertions"]
                    row["implementation_record_id"] = record["id"]
                    row["portability"] = (
                        "needs_review_of_assertions_and_test_dependencies"
                    )
                    row["unresolved_parameterizations"] = unresolved
                    histories = [
                        env[k]
                        for k in sorted(HISTORY_KEYS)
                        if isinstance(env.get(k), list)
                    ]
                    row["history"] = histories[0] if len(histories) == 1 else []
                    row["history_status"] = (
                        "static_local_value_needs_review"
                        if histories
                        else "not_resolved"
                    )
                    scenarios.append(row)
                    record["scenario_ids"].append(row["id"])
            if record["scenario_ids"]:
                record["disposition"] = "static_inputs_extracted_requires_review"
            if unresolved:
                record["disposition"] += ";unresolved_dynamic_parameters"
            implementation.append(record)

    for name, data in sources.items():
        if not (name.startswith("tests/fixtures/") and name.endswith(".json")):
            continue
        fixture = json.loads(data)
        consumers = [
            {
                "source_file": r["provenance"]["source_file"],
                "test_function": r["provenance"]["test_function"],
            }
            for r in implementation
            if Path(name).name in sources[r["provenance"]["source_file"]].decode()
        ]
        for pointer, obj in walk_objects(fixture):
            key = next(
                (
                    k
                    for k in ("original_query", "question", "query")
                    if isinstance(obj.get(k), str)
                ),
                None,
            )
            if key is None:
                continue
            row = scenario(
                obj[key],
                {
                    "source_file": name,
                    "json_pointer": pointer,
                    "source_sha256": digest(data),
                    "test_function": None,
                    "consumer_tests": consumers,
                },
                "fixture_observation",
                obj.get("category", "regression"),
                obj.get("lang"),
            )
            row["original_record"] = obj
            row["history"] = obj.get("history", obj.get("chat_history", []))
            row["observed_response"] = obj.get(
                "answer", obj.get("candidate", obj.get("response"))
            )
            row["constraints"] = {k: v for k, v in obj.items() if k in CONSTRAINT_KEYS}
            row["portability"] = "historical_or_synthetic_observation_requires_review"
            scenarios.append(row)

    all_rows = golden + scenarios
    groups = defaultdict(list)
    for row in all_rows:
        row["facets"] = facets(row)
        signature = clean(
            {"question": row["turns"][0]["question"], "history": row.get("history", [])}
        )
        groups[json.dumps(signature, sort_keys=True, ensure_ascii=False)].append(
            row["id"]
        )
    duplicates = [ids for ids in groups.values() if len(ids) > 1]
    for ids in duplicates:
        group_id = "DUP-" + digest("\n".join(sorted(ids)).encode())[:12]
        for row in all_rows:
            if row["id"] in ids:
                row["duplicate_group"] = group_id
    write_jsonl(output / "golden_dataset.jsonl", golden)
    write_jsonl(output / "test_inputs_dataset.jsonl", scenarios)
    write_jsonl(output / "implementation_dataset.jsonl", implementation)
    for facet in ("retrieval", "conversational", "negative", "security"):
        write_jsonl(
            output / (facet + "_dataset.jsonl"),
            [r for r in all_rows if facet in r["facets"]],
        )

    # No legacy tool calls or source paths become ADK runtime requirements.
    cases = []
    for row in golden:
        conversation = []
        pairs = [
            *row["history"],
            [row["turns"][0]["question"], row["turns"][0]["reference_answer"]],
        ]
        for i, pair in enumerate(pairs):
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(isinstance(v, str) and v for v in pair)
            ):
                raise ValueError(f"Invalid reference/history pair in {row['id']}")
            question, answer = pair
            conversation.append(
                {
                    "invocation_id": row["id"] + ":" + str(i + 1),
                    "user_content": {"role": "user", "parts": [{"text": question}]},
                    "final_response": {"role": "model", "parts": [{"text": answer}]},
                }
            )
        cases.append({"eval_id": row["id"], "conversation": conversation})
    write_json(
        output / "portfolio.evalset.json",
        {
            "eval_set_id": "ibola_portfolio_extracted",
            "name": "Existing portfolio references",
            "description": "Existing labeled answers only. See README for history replay and assertion limitations.",
            "eval_cases": cases,
        },
    )
    write_json(output / "test_config.json", {"criteria": {"response_match_score": 0.8}})
    write_json(
        output / "retrieval_source_mapping.json",
        {
            "status": "pending_new_project_inspection",
            "mappings": [],
            "note": "Legacy source/chunk IDs in observations are provenance only. Map to the new corpus before scoring retrieval. Never treat observed retrieved IDs as relevance labels.",
        },
    )
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    artifacts = [
        {"file": p.name, "sha256": digest(p.read_bytes()), "bytes": p.stat().st_size}
        for p in sorted(output.iterdir())
        if p.is_file()
        and p.suffix in {".json", ".jsonl", ".zip"}
        and p.name != "extraction_manifest.json"
    ]
    manifest = {
        "format_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "requirements_source": "https://chatgpt.com/share/6b15f433-7fa8-83e9-a514-ac09f9763d94",
        "source_root_role": "Provenance only, all artifact paths are relative to this directory.",
        "source_commit": commit,
        "source_state": "working_tree_snapshot_not_committed_HEAD",
        "scope": {
            "python": "tests/**/*.py",
            "fixtures": "tests/fixtures/**/*",
            "reference_datasets": "eval/*.jsonl",
            "archive_backend": "deploy/r2-archive/test/**/*",
        },
        "counts": {
            "source_files": len(sources),
            "test_functions": len(implementation),
            "reference_cases": len(golden),
            "static_input_and_observation_cases": len(scenarios),
            "adk_cases": len(cases),
            "duplicate_groups": len(duplicates),
            "unresolved_parameterizations": unresolved_total,
            "test_dispositions": dict(
                Counter(r["disposition"] for r in implementation)
            ),
            "facets": {
                f: sum(f in r["facets"] for r in all_rows)
                for f in ("retrieval", "conversational", "negative", "security")
            },
        },
        "coverage_note": "Every Python test definition is retained. Only statically recognized inputs are normalized. Dynamic fixtures, helper-generated questions, class attributes and comprehensions may require review; original files are retained in source_snapshot.zip. TypeScript tests are archived without conversion.",
        "source_files": inventory,
        "artifacts": artifacts,
        "duplicate_policy": "Same question and history grouped, no records deleted; split by group to avoid leakage.",
        "duplicate_groups": duplicates,
        "transformations": [
            "JSON text replaces U+2014 with comma-space per owner rule. source_snapshot.zip retains exact original bytes.",
            "Dataset IDs prefixed with original dataset stem; original IDs retained in provenance.",
            "Mocks, observed responses and assertion snippets never promoted to reference answers.",
        ],
        "adk": {
            "criteria": "response_match_score >= 0.8 is a starting threshold, not a calibrated quality gate.",
            "history_replay": "ADK regenerates earlier assistant turns; reference history is not injected verbatim.",
            "assertion_coverage": "Native response matching does not enforce the sidecar constraints or retrieval grounding.",
            "tool_trajectory": "Unspecified; no architecture-specific tool sequence invented.",
            "runtime_source_paths": False,
        },
        "target_project": {"status": "not_inspected", "retrieval_mapping": "pending"},
    }
    write_json(output / "extraction_manifest.json", manifest)
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
