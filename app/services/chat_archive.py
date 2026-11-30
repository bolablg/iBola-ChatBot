"""Minimized anonymous-conversation records, without a serving-history backend."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import math
import re
from datetime import datetime, timezone
from typing import Annotated, Any, Iterable, Literal
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

MAX_TURN_BYTES = 128_000
MAX_EVIDENCE = 10
HexId = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
TurnId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
ArchiveEndpoint = Literal["/chat", "/ask-agentic", "/ask"]
_SOURCE = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.(?:txt|md|pdf|html)")
_AGENTS = frozenset(
    {
        "professional",
        "education",
        "learning",
        "redirect",
        "identity",
        "contact",
        "lead_capture",
        "timeout",
        "error",
        "simple_rag",
    }
)
_METHODS = frozenset(
    {"llm_claim_grounding", "retrieved_inventory_conversation_coverage", "unverified"}
)
_REDACTIONS = (
    re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S
    ),
    re.compile(r"\bBearer\s+[^\s,;\"']+", re.I),
    re.compile(r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{16,}|AIza[A-Za-z0-9_-]{25,})\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    re.compile(
        r"\b(?:[A-Z0-9_]*(?:API_KEY|ACCESS_TOKEN|AUTH_TOKEN|SECRET|PASSWORD)|authorization)\s*[:=]\s*[\"']?[^\s\"';,]{8,}",
        re.I,
    ),
    re.compile(
        r"\b[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9](?:[A-Z0-9.-]*[A-Z0-9])?\.[A-Z]{2,}\b",
        re.I,
    ),
    re.compile(r"(?<!\w)\+\d[\d ()-]{7,22}\d(?!\w)"),
    re.compile(
        r"\b(?:phone|telephone|téléphone|mobile)\s*[:=]\s*[\d ()+-]{7,25}\d", re.I
    ),
)
_IP_CANDIDATE = re.compile(
    r"(?<!\w)(?:\d{1,3}(?:\.\d{1,3}){3}|[A-Fa-f0-9]*:[A-Fa-f0-9:]+)(?!\w)"
)


class ArchiveRecordError(ValueError):
    """A bounded reason code, never a copy of rejected content."""


def redact_text(value: str) -> tuple[str, int]:
    """Minimize known credentials/contact data; this is not perfect anonymization."""
    if type(value) is not str or len(value) > 50_000:
        raise ArchiveRecordError("invalid_text")
    count = 0
    for pattern in _REDACTIONS:
        value, hits = pattern.subn("[redacted]", value)
        count += hits

    def replace_ip(match):
        nonlocal count
        try:
            ipaddress.ip_address(match.group())
        except ValueError:
            return match.group()
        count += 1
        return "[redacted]"

    return _IP_CANDIDATE.sub(replace_ip, value), count


def _safe_source(value: str) -> bool:
    return (
        type(value) is str
        and len(value) <= 256
        and _SOURCE.fullmatch(value) is not None
        and not any(part in {".", ".."} for part in value.split("/"))
        and redact_text(value)[0] == value
    )


class _Frozen(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", hide_input_in_errors=True
    )


class ArchiveEvidence(_Frozen):
    source: str
    chunk_index: Annotated[int, Field(ge=0, le=999_999)] | None = None
    retrieval_rank: Annotated[int, Field(ge=1, le=1_000_000)] | None = None
    retrieval_score: float | None = None

    @field_validator("source")
    @classmethod
    def safe_source(cls, value):
        if not _safe_source(value):
            raise ValueError("invalid_source_identifier")
        return value

    @field_validator("retrieval_score", mode="before")
    @classmethod
    def finite_score(cls, value):
        if value is not None and (
            type(value) not in {int, float} or not math.isfinite(value)
        ):
            raise ValueError("invalid_score")
        return value


class ArchiveTurn(_Frozen):
    schema_version: Literal[1] = 1
    conversation_id: HexId
    turn_id: TurnId
    started_at: datetime
    completed_at: datetime
    endpoint: ArchiveEndpoint
    question: Annotated[str, Field(max_length=50_000)]
    answer: Annotated[str, Field(max_length=50_000)]
    language: Literal["en", "fr", "unknown"]
    agent_type: Literal[
        "professional",
        "education",
        "learning",
        "redirect",
        "identity",
        "contact",
        "lead_capture",
        "timeout",
        "error",
        "simple_rag",
        "unknown",
    ]
    grounding_checked: bool
    verification_method: (
        Literal[
            "llm_claim_grounding",
            "retrieved_inventory_conversation_coverage",
            "unverified",
        ]
        | None
    ) = None
    retryable: bool
    cached: bool
    response_time_ms: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    delivery_observation: Literal[
        "response_prepared", "stream_completed", "stream_interrupted"
    ]
    workflow_error_count: Annotated[int, Field(ge=0)]
    question_redactions: Annotated[int, Field(ge=0)]
    answer_redactions: Annotated[int, Field(ge=0)]
    text_omitted_reason: Literal["contact_flow"] | None = None
    omitted_evidence_count: Annotated[int, Field(ge=0)]
    evidence: Annotated[tuple[ArchiveEvidence, ...], Field(max_length=MAX_EVIDENCE)]

    @field_validator("schema_version", mode="before")
    @classmethod
    def exact_version(cls, value):
        if type(value) is not int or value != 1:
            raise ValueError("invalid_schema_version")
        return value

    @field_validator("started_at", "completed_at")
    @classmethod
    def aware_timestamp(cls, value):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timezone_required")
        return value.astimezone(timezone.utc)

    @field_validator("question", "answer")
    @classmethod
    def minimized_text(cls, value):
        if redact_text(value)[0] != value:
            raise ValueError("unredacted_text")
        return value

    @model_validator(mode="after")
    def consistent_contact_omission(self):
        if self.agent_type == "lead_capture":
            if (
                self.text_omitted_reason != "contact_flow"
                or self.question
                or self.answer
            ):
                raise ValueError("contact_text_must_be_omitted")
        elif self.text_omitted_reason is not None:
            raise ValueError("inconsistent_contact_omission")
        return self

    def to_bytes(self) -> bytes:
        try:
            data = json.dumps(
                self.model_dump(mode="json", warnings="error"),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (ValueError, UnicodeError):
            raise ArchiveRecordError("invalid_encoding") from None
        if len(data) > MAX_TURN_BYTES:
            raise ArchiveRecordError("record_too_large")
        try:
            # model_copy/model_construct deliberately bypass Pydantic validation.
            # Serialization is a boundary, so do not trust such instances.
            ArchiveTurn.model_validate_json(data)
        except ValidationError:
            raise ArchiveRecordError("invalid_archive_record") from None
        return data


def _evidence_refs(items, known_sources, raw_session_id):
    refs = []
    if type(items) not in {tuple, list}:
        return (), 0
    for item in items[:MAX_EVIDENCE]:
        if type(item) is not dict:
            continue
        source = item.get("source")
        if (
            not _safe_source(source)
            or source not in known_sources
            or raw_session_id in source
        ):
            continue
        chunk_id = item.get("chunk_id")
        match = (
            re.fullmatch(re.escape(source) + r"::(0|[1-9][0-9]{0,5})", chunk_id)
            if type(chunk_id) is str
            else None
        )
        rank = item.get("retrieval_rank")
        score = item.get("retrieval_score")
        refs.append(
            ArchiveEvidence(
                source=source,
                chunk_index=int(match.group(1)) if match else None,
                retrieval_rank=(
                    rank if type(rank) is int and 1 <= rank <= 1_000_000 else None
                ),
                retrieval_score=(
                    float(score)
                    if type(score) in {int, float} and math.isfinite(score)
                    else None
                ),
            )
        )
    return tuple(refs), len(items) - len(refs)


def build_archive_turn(
    session_id: str,
    question: str,
    result: dict[str, Any],
    *,
    key: bytes,
    known_sources: frozenset[str],
    started_at: datetime,
    completed_at: datetime,
    endpoint: ArchiveEndpoint,
    delivery_observation: Literal[
        "response_prepared", "stream_completed", "stream_interrupted"
    ],
    turn_id: UUID | None = None,
) -> ArchiveTurn:
    """Capture only explicit final-response fields, never arbitrary diagnostics."""
    if type(key) is not bytes or len(key) < 32:
        raise ArchiveRecordError("invalid_archive_key")
    if type(session_id) is not str or not 8 <= len(session_id) <= 100:
        raise ArchiveRecordError("invalid_session_reference")
    if type(result) is not dict or type(known_sources) is not frozenset:
        raise ArchiveRecordError("invalid_capture_input")
    if turn_id is not None and not isinstance(turn_id, UUID):
        raise ArchiveRecordError("invalid_turn_reference")
    try:
        encoded_id = session_id.encode("utf-8")
    except UnicodeError:
        raise ArchiveRecordError("invalid_session_reference") from None
    conversation = hmac.new(
        key, b"ibola/conversation-archive/v1\x00" + encoded_id, hashlib.sha256
    ).hexdigest()
    agent = result.get("agent_type")
    agent = agent if type(agent) is str and agent in _AGENTS else "unknown"
    omitted = agent == "lead_capture"
    raw_answer = result.get("answer", "")
    question, question_redactions = redact_text("" if omitted else question)
    answer, answer_redactions = redact_text("" if omitted else raw_answer)
    if len(session_id) >= 8:
        for field in ("question", "answer"):
            value = question if field == "question" else answer
            count = value.count(session_id)
            value = value.replace(session_id, "[redacted]")
            if field == "question":
                question, question_redactions = value, question_redactions + count
            else:
                answer, answer_redactions = value, answer_redactions + count
    refs, skipped = _evidence_refs(
        result.get("evidence", ()), known_sources, session_id
    )
    elapsed = result.get("response_time")
    method = result.get("verification_method")
    language = result.get("language")
    language = language.casefold() if type(language) is str else "unknown"
    language = {"english": "en", "french": "fr"}.get(language, language)
    errors = result.get("workflow_errors", ())
    record = ArchiveTurn(
        conversation_id=conversation,
        turn_id=(turn_id or uuid4()).hex,
        started_at=started_at,
        completed_at=completed_at,
        endpoint=endpoint,
        question=question,
        answer=answer,
        language=language if language in {"en", "fr"} else "unknown",
        agent_type=agent,
        grounding_checked=result.get("grounding_checked") is True,
        verification_method=(
            method if type(method) is str and method in _METHODS else None
        ),
        retryable=result.get("_retryable") is True,
        cached=result.get("cached") is True,
        response_time_ms=(
            float(elapsed) * 1000
            if type(elapsed) in {int, float} and math.isfinite(elapsed) and elapsed >= 0
            else None
        ),
        delivery_observation=delivery_observation,
        workflow_error_count=len(errors) if type(errors) in {tuple, list} else 0,
        question_redactions=question_redactions,
        answer_redactions=answer_redactions,
        text_omitted_reason="contact_flow" if omitted else None,
        omitted_evidence_count=skipped,
        evidence=refs,
    )
    record.to_bytes()
    return record


def group_archive_turns(records: Iterable[ArchiveTurn]) -> list[dict[str, Any]]:
    """Reconstruct conversations, detecting conflicting reuse instead of hiding it."""
    groups: dict[str, dict[str, ArchiveTurn]] = {}
    seen: dict[str, bytes] = {}
    for record in records:
        if not isinstance(record, ArchiveTurn):
            raise ArchiveRecordError("invalid_archive_record")
        data = record.to_bytes()
        if record.turn_id in seen and seen[record.turn_id] != data:
            raise ArchiveRecordError("conflicting_turn_id")
        seen[record.turn_id] = data
        turns = groups.setdefault(record.conversation_id, {})
        turns[record.turn_id] = record
    return [
        {
            "schema_version": 1,
            "conversation_id": identifier,
            "turns": [
                r.model_dump(mode="json")
                for r in sorted(turns.values(), key=lambda r: (r.started_at, r.turn_id))
            ],
        }
        for identifier, turns in sorted(groups.items())
    ]
