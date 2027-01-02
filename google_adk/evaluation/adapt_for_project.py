#!/usr/bin/env python3
"""Inspect a target project locally and export its agents-cli dataset shape."""

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def normalized(value):
    value = unicodedata.normalize("NFKD", value.lower())
    return "".join(c for c in value if not unicodedata.combining(c))


def tokens(value):
    return set(re.findall(r"[a-z0-9]{3,}", normalized(value)))


def write(path, obj):
    text = json.dumps(obj, ensure_ascii=False, indent=2).replace(chr(0x2014), ", ")
    path.write_text(text + "\n")


def content(role, text):
    return {"role": role, "parts": [{"text": text}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-root", required=True, type=Path)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    target, folder = args.target_root.resolve(), args.bundle.resolve()
    evidence_paths = [
        "tests/eval/datasets/README.md",
        "tests/eval/datasets/basic-dataset.json",
        "tests/eval/eval_config.yaml",
        "tests/eval/response_quality.py",
        "pyproject.toml",
        "app/tools.py",
        "kb/sync/models.py",
        "kb/sync/chunker.py",
        "kb/sync/local_connector.py",
        "kb/sync/site_connector.py",
    ]
    checked = []
    for name in evidence_paths:
        data = (target / name).read_bytes()
        checked.append({"file": name, "sha256": hashlib.sha256(data).hexdigest()})
    template = json.loads(
        (target / "tests/eval/datasets/basic-dataset.json").read_text()
    )
    assert isinstance(template["eval_cases"], list)
    assert any("prompt" in c and "reference" in c for c in template["eval_cases"])
    assert any("agent_data" in c for c in template["eval_cases"])
    rows = [
        json.loads(s)
        for s in (folder / "golden_dataset.jsonl").read_text().splitlines()
    ]
    cases = []
    for row in rows:
        turn = row["turns"][0]
        case = {
            "eval_case_id": row["id"],
            "reference": {"response": content("model", turn["reference_answer"])},
        }
        if row["history"]:
            events = []
            for question, answer in row["history"]:
                events.extend(
                    [
                        {"author": "user", "content": content("user", question)},
                        {"author": "agent", "content": content("model", answer)},
                    ]
                )
            events.append(
                {"author": "user", "content": content("user", turn["question"])}
            )
            case["agent_data"] = {"turns": [{"turn_index": 0, "events": events}]}
        else:
            case["prompt"] = content("user", turn["question"])
        cases.append(case)
    write(folder / "portfolio.agents-cli.json", {"eval_cases": cases})

    cache = target / "kb/.cache/kb_chunks.json"
    # Read a local cache only. No Drive, website, GCS, embedder or target imports run.
    # Drive-derived chunks are excluded from the exported alignment candidates.
    chunks = json.loads(cache.read_text()) if cache.exists() else []
    chunks = [
        c for c in chunks if c.get("source_type") in {"local", "resume", "website"}
    ]
    chunk_tokens = [tokens(c["text"] + " " + c["title"]) for c in chunks]
    frequencies = Counter(t for words in chunk_tokens for t in words)
    alignment = []
    for row in rows:
        turn = row["turns"][0]
        words = tokens(turn["question"] + " " + turn["reference_answer"])
        scores = []
        for chunk, words_in_chunk in zip(chunks, chunk_tokens):
            score = sum(
                math.log((len(chunks) + 1) / (frequencies[t] + 1))
                for t in words & words_in_chunk
            )
            if score:
                scores.append((score / math.sqrt(max(1, len(words_in_chunk))), chunk))
        scores.sort(key=lambda x: (-x[0], x[1]["chunk_id"]))
        candidates = [
            {
                "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"],
                "title": c["title"],
                "source_type": c["source_type"],
                "source_url": c.get("source_url", ""),
                "content_hash": c["content_hash"],
                "lexical_alignment_score": round(score, 6),
            }
            for score, c in scores[:5]
        ]
        alignment.append(
            {
                "id": row["id"],
                "question": turn["question"],
                "expected_source_ids": [],
                "candidate_sources": candidates,
                "status": "lexical_candidates_require_semantic_relevance_review",
                "scorable_retrieval_ground_truth": False,
            }
        )
    write(
        folder / "target_corpus_alignment.json",
        {
            "method": "Deterministic IDF-weighted token overlap of existing question/reference with target cached chunks; not a retrieval run or relevance judgment.",
            "source_file": "kb/.cache/kb_chunks.json",
            "source_sha256": (
                hashlib.sha256(cache.read_bytes()).hexdigest()
                if cache.exists()
                else None
            ),
            "included_source_types": ["local", "resume", "website"],
            "included_chunks": len(chunks),
            "chunk_inventory": [
                {
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "content_hash": c["content_hash"],
                }
                for c in chunks
            ],
            "cases": alignment,
        },
    )
    write(
        folder / "retrieval_source_mapping.json",
        {
            "status": "target_inspected_no_verified_equivalences",
            "mappings": [],
            "candidate_alignment_file": "target_corpus_alignment.json",
            "legacy_id_format": "filename.txt::index",
            "target_id_format": "doc_id__index",
            "note": "No exact equivalence between old and new chunk boundaries established. Candidate IDs exist in the target local cache, but are not relevance labels.",
            "runtime_limitation": "app/tools.py search_knowledge_base returns title/source_type/source_url/score/snippet, without doc_id or chunk_id. Score by source_url/title or expose IDs in the new project before ID-based retrieval evaluation.",
        },
    )
    write(
        folder / "target_project_compatibility.json",
        {
            "target_project": target.name,
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "checked_files": checked,
            "agents_cli_dataset": "portfolio.agents-cli.json",
            "cases": len(cases),
            "single_prompt_cases": sum("prompt" in c for c in cases),
            "continued_conversation_cases": sum("agent_data" in c for c in cases),
            "new_project_install_destination": "tests/eval/datasets/portfolio-imported.json",
            "run_from_target_root": "agents-cli eval run --dataset tests/eval/datasets/portfolio-imported.json --metrics custom_response_quality",
            "native_adk_alternative": "adk eval ./app PATH_TO_BUNDLE/portfolio.evalset.json --config_file_path PATH_TO_BUNDLE/test_config.json",
            "path_policy": "Old source paths are relative provenance within source_snapshot.zip. Neither runner dataset contains old absolute paths or requires the original project.",
            "reference_policy": "Old reference answers retained, not re-certified against the target corpus. Alignment candidates do not verify factual agreement or completeness.",
            "configured_metric": {
                "name": "custom_response_quality",
                "threshold": 4.0,
                "scale": "1 to 5",
                "constraints_enforced_deterministically": False,
            },
            "history_policy": "agents-cli uses continued-conversation events containing original assistant history. Native ADK replays history user prompts and regenerates previous replies.",
            "source_id_policy": "No old source/chunk IDs injected as target expectations. Source mapping remains reviewable in separate sidecars.",
            "target_files_modified": False,
            "agent_run_or_external_calls_performed": False,
        },
    )
    manifest_path = folder / "extraction_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["target_project"] = {
        "status": "inspected_locally",
        "name": target.name,
        "compatibility_report": "target_project_compatibility.json",
        "retrieval_mapping": "candidate_only_not_relevance_labels",
    }
    manifest["artifacts"] = [
        {
            "file": p.name,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "bytes": p.stat().st_size,
        }
        for p in sorted(folder.iterdir())
        if p.is_file()
        and p.suffix in {".json", ".jsonl", ".zip"}
        and p.name != "extraction_manifest.json"
    ]
    write(manifest_path, manifest)
    print(
        json.dumps(
            {
                "agents_cli_cases": len(cases),
                "continued_conversation_cases": sum("agent_data" in c for c in cases),
                "target_chunks_considered": len(chunks),
                "target_modified": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
