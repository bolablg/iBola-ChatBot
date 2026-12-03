"""Archive minimization and reconstruction are independent of live chat history."""

import json
from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
from pydantic import ValidationError

from app.services.chat_archive import (
    ArchiveRecordError,
    ArchiveTurn,
    build_archive_turn,
    group_archive_turns,
)

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
KEY = b"fictional-private-archive-key-00001"
SESSION = "fictional-visitor-conversation"


def record(*, result=None, question="What work can the candidate perform?", **changes):
    values = {
        "session_id": SESSION,
        "question": question,
        "result": (
            result
            if result is not None
            else {
                "answer": "They design data models.",
                "agent_type": "professional",
                "language": "en",
                "grounding_checked": True,
                "verification_method": "llm_claim_grounding",
                "response_time": 0.25,
                "evidence": [
                    {
                        "source": "skills.txt",
                        "chunk_id": "skills.txt::2",
                        "retrieval_rank": 1,
                        "retrieval_score": 0.42,
                        "content_preview": "PRIVATE CONTEXT",
                    }
                ],
            }
        ),
        "key": KEY,
        "known_sources": frozenset({"skills.txt", "projects/apps.txt"}),
        "started_at": NOW,
        "completed_at": NOW + timedelta(seconds=1),
        "endpoint": "/chat",
        "delivery_observation": "response_prepared",
        "turn_id": UUID(int=1),
    }
    values.update(changes)
    return build_archive_turn(**values)


def test_final_record_is_deterministic_and_does_not_store_context_or_raw_identity():
    item = record()
    data = item.to_bytes()
    assert data == record().to_bytes()
    assert SESSION.encode() not in data
    assert KEY not in data
    assert b"PRIVATE CONTEXT" not in data
    assert item.evidence[0].source == "skills.txt"
    assert item.evidence[0].chunk_index == 2
    assert item.evidence[0].retrieval_score == 0.42
    assert item.response_time_ms == 250
    assert item.delivery_observation == "response_prepared"
    assert ArchiveTurn.model_validate_json(data) == item
    assert (
        record(key=b"another-fictional-private-key-00002").conversation_id
        != item.conversation_id
    )


@pytest.mark.parametrize(
    "secret",
    [
        "alice@example.invalid",
        "+1 (312) 555-1212",
        "phone: 3125551212",
        "Bearer fictional-credential-value",
        "sk-proj-abcdefghijklmnopqrstuvwx",
        "AIza" + "a" * 35,
        "API_KEY=abcdefghijklmnopqrstuvwx",
        "192.0.2.25",
        "2001:db8::1",
        "-----BEGIN PRIVATE KEY-----\nfictional-material\n-----END PRIVATE KEY-----",
        SESSION,
    ],
)
def test_sensitive_text_is_minimized_before_serialization(secret):
    item = record(question="Question: " + secret)
    assert secret not in item.question
    assert item.question_redactions >= 1
    assert "[redacted]" in item.question


def test_arbitrary_result_fields_never_enter_the_record():
    item = record(
        result={
            "answer": "Final response.",
            "language": "Bearer secret-value",
            "agent_type": "API_KEY=secret-value",
            "verification_method": SESSION,
            "grounding_checked": "true",
            "cached": "true",
            "response_time": True,
            "workflow_errors": ["INTERNAL PROMPT AND CREDENTIAL"],
            "rejected_draft": "REJECTED DRAFT",
            "request_info": {
                "ip_address": "192.0.2.25",
                "user_agent": "VISITOR FINGERPRINT",
            },
            "context_documents": ["RAW CONTEXT"],
        }
    )
    data = item.to_bytes()
    assert item.language == item.agent_type == "unknown"
    assert item.verification_method is None
    assert item.grounding_checked is False and item.cached is False
    assert item.response_time_ms is None
    assert item.workflow_error_count == 1
    assert all(
        v not in data
        for v in [
            b"secret-value",
            SESSION.encode(),
            b"INTERNAL PROMPT",
            b"REJECTED DRAFT",
            b"RAW CONTEXT",
            b"FINGERPRINT",
            b"192.0.2.25",
        ]
    )


def test_source_identifiers_require_owned_inventory_and_structural_validation():
    item = record(
        result={
            "answer": "A final response.",
            "evidence": [
                {"source": "unknown.txt", "chunk_id": "unknown.txt::3"},
                {"source": "../skills.txt"},
                {"source": "https://example.invalid/data?token=private"},
                {"source": SESSION},
                {
                    "source": "skills.txt",
                    "chunk_id": "Bearer private-token",
                    "retrieval_rank": True,
                    "retrieval_score": float("nan"),
                },
                {
                    "source": "projects/apps.txt",
                    "chunk_id": "skills.txt::2",
                    "retrieval_score": 0.5,
                },
            ],
        }
    )
    assert [x.source for x in item.evidence] == ["skills.txt", "projects/apps.txt"]
    assert item.omitted_evidence_count == 4
    assert item.evidence[0].chunk_index is None
    assert item.evidence[0].retrieval_rank is None
    assert item.evidence[0].retrieval_score is None
    assert item.evidence[1].chunk_index is None
    assert b"private-token" not in item.to_bytes()


def test_source_path_cannot_embed_the_session_reference():
    item = record(
        session_id="skills.txt",
        known_sources=frozenset({"projects/skills.txt"}),
        result={
            "answer": "A final response.",
            "evidence": [{"source": "projects/skills.txt"}],
        },
    )
    assert item.evidence == ()
    assert item.omitted_evidence_count == 1
    assert b"skills.txt" not in item.to_bytes()


def test_contact_flow_content_is_omitted_for_retrieval_analysis():
    item = record(
        question="My name is Alice.",
        result={"answer": "What is your contact detail?", "agent_type": "lead_capture"},
    )
    assert item.question == item.answer == ""
    assert item.text_omitted_reason == "contact_flow"
    assert b"Alice" not in item.to_bytes()


@pytest.mark.parametrize("session_id", ["", "a", "1234567", "a" * 101, True])
def test_unsupported_session_references_fail_without_corrupting_text(session_id):
    with pytest.raises(ArchiveRecordError, match="invalid_session_reference"):
        record(session_id=session_id)


@pytest.mark.parametrize(
    "changes",
    [
        {
            "agent_type": "lead_capture",
            "text_omitted_reason": "contact_flow",
            "question": "My name is Alice.",
        },
        {
            "agent_type": "lead_capture",
            "text_omitted_reason": "contact_flow",
            "question": "",
            "answer": "Contact form",
        },
        {
            "agent_type": "lead_capture",
            "text_omitted_reason": None,
            "question": "",
            "answer": "",
        },
        {
            "agent_type": "professional",
            "text_omitted_reason": "contact_flow",
            "question": "",
            "answer": "",
        },
    ],
)
def test_imported_records_cannot_restore_contact_flow_text(changes):
    data = json.loads(record().to_bytes())
    data.update(changes)
    with pytest.raises(ValidationError):
        ArchiveTurn.model_validate_json(json.dumps(data))


@pytest.mark.parametrize(
    "field,value",
    [
        ("question", "Bearer unredacted-value"),
        ("endpoint", "/private"),
        ("agent_type", SESSION),
        ("started_at", "2026-11-29T12:00:00"),
        ("response_time_ms", float("inf")),
        ("login_id", "alice"),
        ("schema_version", True),
    ],
)
def test_untrusted_serialized_records_cannot_bypass_the_schema(field, value):
    data = json.loads(record().to_bytes())
    data[field] = value
    with pytest.raises(ValidationError):
        ArchiveTurn.model_validate_json(json.dumps(data))


def test_byte_limit_rejects_oversized_unicode_without_silent_truncation():
    with pytest.raises(ArchiveRecordError, match="record_too_large"):
        record(question="😀" * 40_000)


def test_unvalidated_model_copy_cannot_bypass_serialization_privacy():
    forged = record().model_copy(update={"question": "Bearer private-token-value"})
    with pytest.raises(ArchiveRecordError, match="invalid_archive_record") as error:
        forged.to_bytes()
    assert "private-token-value" not in str(error.value)


def test_request_times_order_exports_and_identical_retries_deduplicate():
    early = record(turn_id=UUID(int=3))
    late = record(
        turn_id=UUID(int=2),
        started_at=NOW + timedelta(seconds=5),
        completed_at=NOW + timedelta(seconds=6),
    )
    exported = group_archive_turns([late, early, early])
    assert len(exported) == 1
    assert [t["turn_id"] for t in exported[0]["turns"]] == [
        UUID(int=3).hex,
        UUID(int=2).hex,
    ]
    assert all(
        t["delivery_observation"] == "response_prepared" for t in exported[0]["turns"]
    )


def test_conflicting_id_reuse_is_rejected_even_across_conversations():
    with pytest.raises(ArchiveRecordError, match="conflicting_turn_id"):
        group_archive_turns([record(), record(question="A different question.")])
    with pytest.raises(ArchiveRecordError, match="conflicting_turn_id"):
        group_archive_turns(
            [record(), record(session_id="different-fictional-visitor")]
        )


def test_distinct_conversations_remain_separate():
    exported = group_archive_turns(
        [record(), record(session_id="other-fictional-visitor", turn_id=UUID(int=2))]
    )
    assert len(exported) == 2
    assert all(len(item["turns"]) == 1 for item in exported)


def test_local_export_reconstructs_private_conversations_without_overwrite(tmp_path):
    import stat

    from scripts.inspect_chat_archives import export_archives

    source = tmp_path / "turns"
    source.mkdir()
    (source / "01.json").write_bytes(record().to_bytes())
    (source / "02.json").write_bytes(record().to_bytes())
    destination = tmp_path / "conversations.jsonl"
    assert export_archives(source, destination) == {"conversations": 1, "turns": 1}
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    data = json.loads(destination.read_text())
    assert data["turns"][0]["question"] == record().question
    assert SESSION not in destination.read_text()
    before = destination.read_bytes()
    with pytest.raises(FileExistsError):
        export_archives(source, destination)
    assert destination.read_bytes() == before


@pytest.mark.parametrize(
    "kind", ["duplicate_key", "symlink", "extra_content", "conflicting_turns"]
)
def test_export_rejects_invalid_inputs_before_creating_output(tmp_path, kind):
    from scripts.inspect_chat_archives import export_archives

    source = tmp_path / "input.json"
    original = record().to_bytes()
    if kind == "duplicate_key":
        source.write_bytes(original[:-1] + b',"question":"duplicate"}')
    elif kind == "symlink":
        target = tmp_path / "target.json"
        target.write_bytes(original)
        source.symlink_to(target)
    elif kind == "extra_content":
        data = json.loads(original)
        data["context_documents"] = ["PRIVATE KB"]
        source.write_text(json.dumps(data))
    else:
        data = {
            "schema_version": 1,
            "conversation_id": record().conversation_id,
            "turns": [
                json.loads(original),
                json.loads(record(question="Changed question.").to_bytes()),
            ],
        }
        source.write_text(json.dumps(data))
    destination = tmp_path / "out.jsonl"
    with pytest.raises((ArchiveRecordError, ValidationError)):
        export_archives(source, destination)
    assert not destination.exists()


@pytest.mark.parametrize("identifier", [None, 12, "", "z" * 64, "a" * 63, "a" * 64])
def test_conversation_wrapper_requires_valid_matching_identity(tmp_path, identifier):
    from scripts.inspect_chat_archives import export_archives

    source = tmp_path / "conversation.json"
    source.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "conversation_id": identifier,
                "turns": [json.loads(record().to_bytes())],
            }
        )
    )
    destination = tmp_path / "out.jsonl"
    with pytest.raises(ArchiveRecordError):
        export_archives(source, destination)
    assert not destination.exists()


def test_valid_conversation_wrapper_is_exported(tmp_path):
    from scripts.inspect_chat_archives import export_archives

    source = tmp_path / "conversation.json"
    source.write_text(json.dumps(group_archive_turns([record()])[0]))
    destination = tmp_path / "out.jsonl"
    assert export_archives(source, destination) == {"conversations": 1, "turns": 1}


def test_downloaded_session_prefixes_reconstruct_multiple_conversations(tmp_path):
    from scripts.inspect_chat_archives import export_archives

    source = tmp_path / "downloaded"
    a = record()
    b = record(session_id="other-fictional-session", turn_id=UUID(int=2))
    for item in [b, a]:
        folder = source / "ibola" / "archives" / "v1" / item.conversation_id
        folder.mkdir(parents=True)
        (folder / (item.turn_id + ".json")).write_bytes(item.to_bytes())
    destination = tmp_path / "conversations.jsonl"
    assert export_archives(source, destination) == {"conversations": 2, "turns": 2}
    assert {
        json.loads(line)["conversation_id"]
        for line in destination.read_text().splitlines()
    } == {a.conversation_id, b.conversation_id}


def test_nested_directory_symlink_is_rejected_without_following_it(tmp_path):
    from scripts.inspect_chat_archives import export_archives

    source = tmp_path / "input"
    source.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "turn.json").write_bytes(record().to_bytes())
    (source / "session-link").symlink_to(outside, target_is_directory=True)
    destination = tmp_path / "conversations.jsonl"
    with pytest.raises(ArchiveRecordError, match="symlink_input"):
        export_archives(source, destination)
    assert not destination.exists()


def test_inspection_directory_entry_bound_is_enforced_before_output(
    tmp_path, monkeypatch
):
    from scripts import inspect_chat_archives as cli

    source = tmp_path / "input"
    source.mkdir()
    for i in range(4):
        (source / str(i)).mkdir()
    monkeypatch.setattr(cli, "MAX_ENTRIES", 3)
    destination = tmp_path / "conversations.jsonl"
    with pytest.raises(ArchiveRecordError, match="too_many_directory_entries"):
        cli.export_archives(source, destination)
    assert not destination.exists()
