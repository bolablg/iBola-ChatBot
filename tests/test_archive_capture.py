"""Lifecycle checks use a fictional publisher, not a hosted R2 receipt."""

import asyncio
import base64
import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import SecretStr
from starlette.requests import Request

from app.services import archive_capture
from app.services.archive_transport import ArchiveReply


def request(headers=None):
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/chat",
            "headers": [(n.encode(), v.encode()) for n, v in (headers or {}).items()],
        }
    )


@pytest.fixture
def publisher(monkeypatch):
    class Publisher:
        def __init__(self):
            self.events = []
            self.records = []
            self.begin_outcome = "begun"
            self.put_outcome = "stored"

        async def begin(self, conversation, turn):
            self.events.append(("begin", conversation, turn))
            return ArchiveReply(self.begin_outcome)

        async def put(self, record):
            self.events.append(("put", record.conversation_id, record.turn_id))
            self.records.append(record)
            return ArchiveReply(
                self.put_outcome, hashlib.sha256(record.to_bytes()).hexdigest()
            )

        async def abort(self, conversation, turn):
            self.events.append(("abort", conversation, turn))
            return ArchiveReply("aborted")

    writer = Publisher()
    settings = SimpleNamespace(
        enabled=True,
        auth_key=SecretStr(base64.b64encode(bytes(32)).decode()),
        worker_version="00000000-0000-4000-8000-000000000001",
        timeout_seconds=0.2,
    )
    monkeypatch.setattr(archive_capture, "get_archive_settings", lambda: settings)
    monkeypatch.setattr(archive_capture, "ArchiveTransport", lambda _connection: writer)
    monkeypatch.setattr(archive_capture, "_sources", lambda: frozenset({"skills.txt"}))
    writer.settings = settings
    return writer


@pytest.fixture
def service(monkeypatch, publisher):
    from app import history_store, main
    from app.routes import streaming

    model = Mock(session_data={})
    result = {
        "answer": "They design data models.",
        "language": "en",
        "agent_type": "professional",
        "grounding_checked": True,
        "verification_method": "llm_claim_grounding",
        "evidence": [
            {
                "source": "skills.txt",
                "chunk_id": "skills.txt::1",
                "retrieval_rank": 1,
                "retrieval_score": 0.4,
            }
        ],
    }

    def process(*_args):
        assert publisher.events and publisher.events[-1][0] == "begin"
        return dict(result)

    model.process_query.side_effect = process
    monkeypatch.setattr(main, "get_agentic_service", lambda: model)
    monkeypatch.setattr(streaming, "_agentic_service", model)
    monkeypatch.setattr(history_store, "_redis_client", None)
    monkeypatch.setattr(history_store, "_firestore_client", None)
    monkeypatch.setattr(history_store, "_chat_histories", {})
    monkeypatch.setattr(
        streaming.cache_service, "get_cached_response", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(streaming.cache_service, "set_cached_response", AsyncMock())
    return model, result


@pytest.mark.parametrize(
    "path,stream",
    [
        ("/chat", False),
        ("/ask-agentic", False),
        ("/ask-agentic", True),
        ("/ask", False),
    ],
)
def test_final_response_is_captured_once_after_begin_in_each_endpoint(
    test_client, publisher, service, path, stream
):
    response = test_client.post(
        path,
        json={
            "session_id": "fictional-session-123",
            "user_input": "Which work can the candidate do?",
            "stream": stream,
        },
    )
    assert response.status_code == 200
    assert [event[0] for event in publisher.events] == ["begin", "put"]
    record = publisher.records[0]
    assert record.endpoint == path
    assert record.agent_type == ("simple_rag" if path == "/ask" else "professional")
    assert record.answer == service[1]["answer"]
    assert record.delivery_observation == (
        "stream_completed" if stream else "response_prepared"
    )
    assert record.evidence[0].chunk_index == 1
    assert b"fictional-session-123" not in record.to_bytes()


@pytest.mark.parametrize("path", ["/chat", "/ask-agentic", "/ask"])
def test_cached_responses_are_archived_without_reusing_original_latency(
    test_client, publisher, service, path
):
    from app.routes import streaming

    old = {**service[1], "response_time": 99999, "cached": False}
    streaming.cache_service.get_cached_response.return_value = old
    response = test_client.post(
        path, json={"session_id": "fictional-cache-123", "user_input": "Which work?"}
    )
    assert response.status_code == 200 and response.json()["cached"]
    service[0].process_query.assert_not_called()
    assert len(publisher.records) == 1 and publisher.records[0].cached
    assert publisher.records[0].response_time_ms < 5000


@pytest.mark.parametrize(
    "header", ["x-ibola-no-archive", "x-ibola-no-trace", "x-ibola-no-notifications"]
)
@pytest.mark.asyncio
async def test_qa_and_privacy_optouts_skip_even_settings_and_provider_construction(
    monkeypatch, publisher, header
):
    monkeypatch.setattr(
        archive_capture,
        "get_archive_settings",
        Mock(side_effect=AssertionError("No configuration lookup")),
    )
    async with archive_capture.capture_request(
        request({header: "1"}), "fictional-session", "Question?", "/chat"
    ) as scope:
        await scope.complete({"answer": "A reply."})
    assert publisher.events == []


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.asyncio
async def test_application_exceptions_propagate_once_and_only_open_begins_abort(
    publisher, enabled
):
    publisher.settings.enabled = enabled
    with pytest.raises(RuntimeError, match="fictional application failure"):
        async with archive_capture.capture_request(
            request(), "fictional-session", "Question?", "/chat"
        ):
            raise RuntimeError("fictional application failure")
    assert [event[0] for event in publisher.events] == (
        ["begin", "abort"] if enabled else []
    )


@pytest.mark.parametrize(
    "outcome,events",
    [("held", ["begin", "put", "abort"]), ("uncertain", ["begin", "put"])],
)
@pytest.mark.asyncio
async def test_only_a_verified_pre_submission_hold_may_abort_the_registration(
    publisher, outcome, events
):
    publisher.put_outcome = outcome
    async with archive_capture.capture_request(
        request(), "fictional-session", "Question?", "/chat"
    ) as scope:
        await scope.complete({"answer": "A final reply."})
        await scope.complete({"answer": "Do not submit twice."})
    assert [event[0] for event in publisher.events] == events


@pytest.mark.asyncio
async def test_invalid_records_abort_without_transmitting_rejected_text(
    publisher, caplog
):
    async with archive_capture.capture_request(
        request(), "fictional-session", "😀" * 40000, "/chat"
    ) as scope:
        await scope.complete({"answer": "A reply."})
    assert [event[0] for event in publisher.events] == ["begin", "abort"]
    assert not publisher.records
    messages = [r.getMessage() for r in caplog.records if r.name == "iBola.archive"]
    assert any("archive_invalid_record" in message for message in messages)
    assert "😀" not in " ".join(messages)


@pytest.mark.asyncio
async def test_retry_diagnostics_survive_public_response_filtering_and_never_store_bodies(
    publisher,
):
    async with archive_capture.capture_request(
        request(), "fictional-session", "Question?", "/chat"
    ) as scope:
        scope.observe(
            {"_retryable": True, "workflow_errors": ["PRIVATE INTERNAL DIAGNOSTIC"]}
        )
        await scope.complete({"answer": "Try again."})
    assert publisher.records[0].retryable
    assert publisher.records[0].workflow_error_count == 1
    assert b"PRIVATE INTERNAL DIAGNOSTIC" not in publisher.records[0].to_bytes()


@pytest.mark.asyncio
async def test_interrupted_stream_records_full_generated_answer_not_a_partial_token_draft(
    publisher, service
):
    from app.routes.streaming import _stream_agentic

    async with archive_capture.capture_request(
        request(), "fictional-session", "Question?", "/ask-agentic"
    ) as scope:
        capture = scope.detach()
        stream = _stream_agentic(
            service[0], "Question?", [], "fictional-session", "en", {}, capture
        )
        assert "started" in await anext(stream)
        assert "event: token" in await anext(stream)
        await stream.aclose()
    assert [event[0] for event in publisher.events] == ["begin", "put"]
    assert publisher.records[0].answer == service[1]["answer"]
    assert publisher.records[0].delivery_observation == "stream_interrupted"


@pytest.mark.asyncio
async def test_stream_failure_before_final_generation_closes_without_fabricating_answer(
    publisher, service
):
    from app.routes.streaming import _stream_agentic

    service[0].process_query.side_effect = RuntimeError("fictional generation error")
    async with archive_capture.capture_request(
        request(), "fictional-session", "Question?", "/ask-agentic"
    ) as scope:
        stream = _stream_agentic(
            service[0], "Question?", [], "fictional-session", "en", {}, scope.detach()
        )
        await anext(stream)
        with pytest.raises(RuntimeError):
            await anext(stream)
    assert [event[0] for event in publisher.events] == ["begin", "abort"]
    assert publisher.records == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["before_response_call", "before_first_body_send"])
async def test_asgi_cleanup_covers_a_stream_never_advanced(publisher, service, failure):
    from app.routes.streaming import AskInput, ask_agentic

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/ask-agentic",
        "headers": [],
        "asgi": {"spec_version": "2.4"},
    }

    async def app(raw_scope, receive, send):
        response = await ask_agentic(
            AskInput(
                session_id="fictional-session", user_input="Question?", stream=True
            ),
            Request(raw_scope),
        )
        if failure == "before_response_call":
            raise RuntimeError("fictional response handling failure")
        await response(raw_scope, receive, send)

    async def receive():
        return {"type": "http.disconnect"}

    async def send(_message):
        raise OSError("fictional early disconnect")

    with pytest.raises(Exception):
        await archive_capture.CaptureCleanupMiddleware(app)(scope, receive, send)
    assert [event[0] for event in publisher.events] == ["begin", "abort"]
    assert publisher.records == []
    service[0].process_query.assert_not_called()
