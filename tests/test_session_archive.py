"""Complete session capture, signing, privacy, cancellation and analysis controls."""

import asyncio
import base64
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.documents import Document
from pydantic import SecretStr
from starlette.requests import Request

from app.services import archive_capture, session_archive
from app.services.archive_transport import RESPONSE_DOMAIN, _mac
from app.services.session_archive import (
    ArchiveUnavailable,
    SessionCapture,
    SessionTransport,
    sanitize,
)

KEY = bytes(32)
VERSION = "00000000-0000-4000-8000-000000000001"


@pytest.fixture
def writer(monkeypatch):
    class Writer:
        def __init__(self):
            self.events = []
            self.flushes = []

        async def event(self, record):
            self.events.append(json.loads(json.dumps(record)))
            return {"outcome": "accepted"}

        async def flush(self, conversation):
            self.flushes.append(conversation)
            return {"outcome": "materialized"}

    settings = SimpleNamespace(
        identity_key=SecretStr(base64.b64encode(b"i" * 32).decode()),
        auth_key=SecretStr(base64.b64encode(KEY).decode()),
        worker_version=VERSION,
    )
    backend = Writer()
    backend.settings = settings
    monkeypatch.setenv("ARCHIVE_SESSION_ENABLED", "true")
    monkeypatch.setattr(archive_capture, "get_archive_settings", lambda: settings)
    monkeypatch.setattr(session_archive, "SessionTransport", lambda *_args: backend)
    return backend


@pytest.fixture
def model(monkeypatch, writer):
    from app import history_store, main
    from app.routes import streaming

    service = Mock(session_data={})

    def process(question, _history, _session, _language, request_info):
        observer = request_info["archive_observer"]
        assert writer.events[0]["kind"] == "request"
        observer.checkpoint(
            "search",
            {
                "query": question,
                "documents": [
                    Document(
                        page_content="Complete fictional chunk.",
                        metadata={
                            "source": "fictional.txt",
                            "retrieval_score": 0.9,
                            "nested": {"tags": ["one", "two"]},
                        },
                    )
                ],
            },
        )
        return {
            "answer": "A verified fictional answer.",
            "agent_type": "professional",
            "grounding_checked": True,
            "evidence": [{"source": "fictional.txt", "retrieval_score": 0.9}],
            "_archive_snapshot": observer.snapshot(),
        }

    service.process_query.side_effect = process
    monkeypatch.setattr(main, "get_agentic_service", lambda: service)
    monkeypatch.setattr(streaming, "_agentic_service", service)
    monkeypatch.setattr(history_store, "_redis_client", None)
    monkeypatch.setattr(history_store, "_firestore_client", None)
    monkeypatch.setattr(history_store, "_chat_histories", {})
    monkeypatch.setattr(
        streaming.cache_service, "get_cached_response", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(streaming.cache_service, "set_cached_response", AsyncMock())
    return service


@pytest.mark.parametrize(
    "path,stream",
    [
        ("/ask-agentic", False),
        ("/ask-agentic", True),
        ("/ask", False),
        ("/chat", False),
    ],
)
def test_all_endpoints_have_one_request_result_and_complete_retrieval(
    test_client, writer, model, path, stream
):
    response = test_client.post(
        path,
        json={"session_id": "x", "user_input": "What is documented?", "stream": stream},
        headers={
            "X-Ibola-No-Archive": "1",
            "X-Ibola-No-Trace": "1",
            "X-Ibola-No-Notifications": "1",
        },
    )
    assert response.status_code == 200, response.text
    kinds = [event["kind"] for event in writer.events]
    assert kinds == ["request", "search", "result", "delivery"]
    assert writer.events[0]["payload"]["endpoint"] == path
    assert writer.events[2]["payload"]["answer"] == "A verified fictional answer."
    assert (
        writer.events[1]["payload"]["documents"][0]["page_content"]
        == "Complete fictional chunk."
    )
    assert writer.events[1]["payload"]["documents"][0]["metadata"]["nested"] == {
        "tags": ["one", "two"]
    }
    assert "_archive_snapshot" not in response.text
    assert "Complete fictional chunk." not in response.text
    assert len({event["turn_id"] for event in writer.events}) == 1
    assert [event["index"] for event in writer.events] == list(range(4))
    assert writer.flushes == []


def test_admission_failure_prevents_generation(test_client, writer, model):
    writer.event = AsyncMock(side_effect=ArchiveUnavailable("fictional outage"))
    response = test_client.post(
        "/ask-agentic", json={"session_id": "x", "user_input": "Question?"}
    )
    assert response.status_code == 503
    model.process_query.assert_not_called()


@pytest.mark.parametrize("path", ["/ask-agentic", "/ask", "/chat"])
def test_terminal_journal_failure_never_returns_a_successful_json_answer(
    test_client, writer, model, path
):
    original = writer.event

    async def fail_terminal(record):
        if record["kind"] == "delivery":
            raise ArchiveUnavailable("fictional journal failure")
        return await original(record)

    writer.event = fail_terminal
    response = test_client.post(
        path, json={"session_id": "x", "user_input": "Question?"}
    )
    assert response.status_code == 503
    assert "A verified fictional answer." not in response.text
    assert any(event["kind"] == "result" for event in writer.events)


@pytest.mark.parametrize("path", ["/ask-agentic", "/ask", "/chat"])
def test_cache_with_missing_retrieval_is_a_miss(test_client, writer, model, path):
    from app.routes import streaming

    streaming.cache_service.get_cached_response.return_value = {
        "answer": "Old answer without diagnostic snapshot.",
        "evidence": [],
    }
    result = test_client.post(path, json={"session_id": "x", "user_input": "Question?"})
    assert result.status_code == 200
    model.process_query.assert_called_once()


@pytest.mark.parametrize("path", ["/ask-agentic", "/ask", "/chat"])
def test_cache_hit_is_new_turn_with_full_origin_snapshot(
    test_client, writer, model, path
):
    from app.routes import streaming

    snapshot = [
        {
            "kind": "search",
            "payload": {
                "documents": [
                    {
                        "page_content": "Full cached chunk.",
                        "metadata": {"source": "fictional.txt"},
                    }
                ]
            },
        }
    ]
    streaming.cache_service.get_cached_response.return_value = {
        "answer": "Cached answer.",
        "agent_type": "professional",
        "grounding_checked": True,
        "_archive_snapshot": snapshot,
        "provenance": {"model": "fictional"},
    }
    response = test_client.post(
        path, json={"session_id": "x", "user_input": "Question?"}
    )
    assert response.status_code == 200, response.text
    assert [e["kind"] for e in writer.events] == [
        "request",
        "cache",
        "result",
        "delivery",
    ]
    replay = writer.events[1]["payload"]
    assert {key: value for key, value in replay.items() if key != "_cache"} == snapshot[
        0
    ]["payload"]
    assert replay["_cache"]["original_kind"] == snapshot[0]["kind"]
    assert "_archive_snapshot" not in response.text
    model.process_query.assert_not_called()


@pytest.mark.asyncio
async def test_persists_before_first_answer_token_and_records_interruptions(writer):
    from app.routes.streaming import _stream_agentic

    capture = SessionCapture("x", "Question?", "/ask-agentic", writer.settings)
    await capture.emit("request", {"question": "Question?", "endpoint": "/ask-agentic"})
    service = Mock()
    service.process_query.return_value = {
        "answer": "A complete answer with several words.",
        "agent_type": "professional",
    }
    stream = _stream_agentic(service, "Question?", [], "x", "en", {}, capture)
    await anext(stream)
    token = await anext(stream)
    assert "event: token" in token
    assert any(event["kind"] == "result" for event in writer.events)
    assert writer.flushes == []
    await stream.aclose()
    assert writer.events[-1]["payload"]["observation"] == "stream_interrupted"
    assert (
        writer.events[-2]["payload"]["answer"]
        == "A complete answer with several words."
    )


@pytest.mark.asyncio
async def test_early_stream_disconnect_retains_question_and_fences_late_work(writer):
    capture = SessionCapture("x", "Question x?", "/ask-agentic", writer.settings)
    await capture.emit(
        "request", {"question": "Question x?", "endpoint": "/ask-agentic"}
    )
    await capture.finish_stream(False)
    await asyncio.to_thread(capture.checkpoint, "node", {"node": "late_generation"})
    await capture.finish_stream(False)
    assert [e["kind"] for e in writer.events] == ["request", "failure", "delivery"]
    assert writer.events[0]["payload"]["question"] == "Question x?"
    assert writer.events[1]["payload"]["answer"] is None


def test_recursive_redaction_preserves_unknown_metadata_and_long_chunk():
    redactions = []
    value = {
        "page_content": "a" * 49_990
        + " Bearer fictional-sensitive-token "
        + "漢" * 5000,
        "metadata": {
            "api_key": "fictional-api-key",
            "unknown": {"list": [1, False, "plain"]},
            "url": "https://example.invalid/path?token=fictional-secret&safe=yes",
        },
    }
    safe = sanitize(value, redactions=redactions)
    assert "fictional-sensitive-token" not in json.dumps(safe)
    assert safe["metadata"]["api_key"] == "[redacted]"
    assert safe["metadata"]["unknown"] == value["metadata"]["unknown"]
    assert safe["page_content"].endswith("漢" * 5000)
    assert "fictional-secret" not in safe["metadata"]["url"]
    assert redactions


def test_all_archive_credentials_are_redacted_in_nested_metadata():
    original = {
        "nested": {
            name: "fictional-private-value"
            for name in [
                "OWNER_KEY",
                "ADMIN_KEY",
                "AUTH_KEY",
                "SESSION_AUTH_KEY",
                "identityKey",
                "private_key",
                "token",
            ]
        }
    }
    assert all(value == "[redacted]" for value in sanitize(original)["nested"].values())
    assert "fictional-private-value" not in sanitize(
        "OWNER_KEY=fictional-private-value ADMIN_KEY=fictional-private-value"
    )


@pytest.mark.parametrize(
    "text",
    [
        '{"OWNER_KEY": "fictional-private-value"}',
        "ownerKey=fictional-private-value",
        '{"api_key":"fictional-private-value"}',
    ],
)
def test_secret_assignments_in_free_text_are_redacted(text):
    assert "fictional-private-value" not in sanitize(text)


@pytest.mark.asyncio
async def test_cache_replay_preserves_the_supported_metadata_nesting_depth(writer):
    nested = {"leaf": "safe"}
    for _ in range(22):
        nested = {"nested": nested}
    payload = {"data": nested}
    snapshot = [{"kind": "node", "payload": payload}]
    assert session_archive.cache_has_complete_snapshot({"_archive_snapshot": snapshot})
    capture = SessionCapture("x", "Question?", "/ask-agentic", writer.settings)
    await capture.complete(
        {"answer": "Answer.", "cached": True, "_archive_snapshot": snapshot}
    )
    assert writer.events[0]["payload"]["data"] == nested


def test_home_release_uses_gcs_archive_configuration():
    from pathlib import Path

    workflow = (
        Path(__file__).resolve().parents[1] / ".github/workflows/deploy.yml"
    ).read_text()
    for value in [
        "ARCHIVE_SESSION_ENABLED=true",
        "ARCHIVE_STORAGE_BACKEND=gcs",
        "ARCHIVE_PREFIX=ibola/archives/v3/sessions",
        "ARCHIVE_CREDENTIALS_PATH=/secrets/gcp-sa-key.json",
        "ARCHIVE_IDENTITY_KEY=ibola-archive-identity-key:latest",
    ]:
        assert value in workflow
    assert 'ARCHIVE_GCS_BUCKET="ibola-sessions"' in workflow
    assert "ARCHIVE_OWNER_KEY=" not in workflow


@pytest.mark.asyncio
async def test_large_cache_snapshot_is_replayed_in_separate_bounded_events(writer):
    capture = SessionCapture("x", "Question?", "/ask-agentic", writer.settings)
    await capture.emit("request", {"question": "Question?", "endpoint": "/ask-agentic"})
    snapshot = [
        {
            "kind": "search",
            "payload": {"documents": [{"page_content": "a" * 600_000, "metadata": {}}]},
        }
        for _ in range(2)
    ]
    await capture.complete(
        {"answer": "Answer.", "cached": True, "_archive_snapshot": snapshot}
    )
    cached = [event for event in writer.events if event["kind"] == "cache"]
    assert len(cached) == 2
    assert all(
        len(json.dumps(event).encode()) < session_archive.MAX_EVENT_BYTES
        for event in cached
    )
    assert [
        {key: value for key, value in event["payload"].items() if key != "_cache"}
        for event in cached
    ] == [item["payload"] for item in snapshot]


@pytest.mark.asyncio
async def test_concurrent_cleanup_reuses_one_finalization(writer):
    capture = SessionCapture("x", "Question?", "/ask-agentic", writer.settings)
    await capture.emit("request", {"question": "Question?", "endpoint": "/ask-agentic"})
    await asyncio.gather(capture.finish_stream(False), capture.finish_stream(False))
    assert [event["kind"] for event in writer.events] == [
        "request",
        "failure",
        "delivery",
    ]


@pytest.mark.asyncio
async def test_populated_owner_listing_and_atomic_downloads(tmp_path):
    from scripts.export_session_archives import download

    identifiers = [f"{index:064x}" for index in range(50)]

    class Owner:
        async def request(self, method, path, body=b"", *, maximum=4096):
            if path == "/v2/archive/sessions":
                listing = [
                    {
                        "conversation_id": value,
                        "object_key": "ibola/archives/v2/sessions/" + value + ".json",
                        "revision": 1,
                        "materialized_revision": 1,
                    }
                    for value in identifiers
                ]
                payload = {
                    "outcome": "ready",
                    "listing": json.dumps(listing),
                    "next_cursor": None,
                }
                assert len(json.dumps(payload).encode()) > 4096
                assert len(json.dumps(payload).encode()) < maximum
                return payload
            identifier = path.rsplit("/", 1)[1]
            return {
                "outcome": "materialized",
                "revision": 1,
                "document": json.dumps(
                    {
                        "schema_version": 2,
                        "conversation_id": identifier,
                        "revision": 1,
                        "turns": [],
                    }
                ),
            }

        async def download_file(self, identifier, path):
            from scripts.export_session_archives import write_private

            write_private(
                path,
                json.dumps(
                    {
                        "schema_version": 2,
                        "conversation_id": identifier,
                        "revision": 1,
                        "turns": [],
                    }
                ),
            )
            return True

    assert await download(tmp_path, transport=Owner()) == 50
    assert len(list(tmp_path.glob("*.json"))) == 50


def signed_response(request, data, *, corrupt=False, status=200):
    body = json.dumps(data).encode()
    nonce = request.headers["x-archive-nonce"]
    signature = _mac(
        KEY,
        [
            RESPONSE_DOMAIN,
            VERSION,
            request.headers["x-archive-signature"],
            nonce,
            str(status),
            hashlib.sha256(body).hexdigest(),
        ],
    )
    return httpx.Response(
        status,
        content=body,
        headers={
            "X-Archive-Version": VERSION,
            "X-Archive-Nonce": nonce,
            "X-Archive-Signature": "0" * 64 if corrupt else signature,
        },
    )


@pytest.mark.asyncio
async def test_signed_transport_reconciles_lost_receipt_without_an_unchanged_write():
    saved = {}
    calls = []

    def provider(request):
        calls.append(request.method)
        if request.method == "PUT":
            saved["digest"] = hashlib.sha256(request.content).hexdigest()
            raise httpx.ReadError("fictional response lost")
        return signed_response(
            request, {"outcome": "accepted", "digest": saved["digest"]}
        )

    transport = SessionTransport(KEY, VERSION, transport=httpx.MockTransport(provider))
    record = {"conversation_id": "a" * 64, "turn_id": "b" * 32, "event_id": "c" * 32}
    assert (await transport.event(record))["outcome"] == "accepted"
    assert calls == ["PUT", "GET"]


@pytest.mark.asyncio
async def test_unsigned_or_changed_receipts_never_prove_storage():
    transport = SessionTransport(
        KEY,
        VERSION,
        transport=httpx.MockTransport(
            lambda r: signed_response(r, {"outcome": "accepted"}, corrupt=True)
        ),
    )
    with pytest.raises(ArchiveUnavailable):
        await transport.request("GET", "/v2/archive/health")


@pytest.mark.asyncio
async def test_signed_uncertain_put_is_reconciled_before_next_event():
    saved, calls = {}, []

    def provider(request):
        calls.append(request.method)
        if request.method == "PUT":
            saved["digest"] = hashlib.sha256(request.content).hexdigest()
            return signed_response(request, {"outcome": "uncertain"}, status=503)
        return signed_response(
            request, {"outcome": "accepted", "digest": saved["digest"]}
        )

    transport = SessionTransport(KEY, VERSION, transport=httpx.MockTransport(provider))
    await transport.event(
        {"conversation_id": "a" * 64, "turn_id": "b" * 32, "event_id": "c" * 32}
    )
    assert calls == ["PUT", "GET"]


def test_analysis_pipeline_preserves_turns_and_reports_runtime_measurements(tmp_path):
    from scripts.export_session_archives import analyze

    source = tmp_path / "sessions"
    source.mkdir()
    turn = {
        "turn_id": "b" * 32,
        "sequence": 1,
        "status": "completed",
        "question": "Question?",
        "answer": "Answer.",
        "response": {
            "grounding_checked": True,
            "total_duration_ms": 1250,
            "cached": False,
        },
        "delivery": {"observation": "stream_completed"},
        "events": [
            {
                "kind": "search",
                "payload": {
                    "documents": [
                        {
                            "page_content": "Full chunk.",
                            "metadata": {"source": "fixture.txt"},
                        }
                    ]
                },
            }
        ],
    }
    (source / "session.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "conversation_id": "a" * 64,
                "revision": 3,
                "turns": [turn],
            }
        )
    )
    summary = analyze(source, tmp_path / "analysis")
    assert summary["sessions"] == summary["completed"] == summary["grounded"] == 1
    assert summary["retrieved_chunks"] == 1 and summary["latency_ms_p50"] == 1250
    exported = json.loads((tmp_path / "analysis/turns.jsonl").read_text())
    assert exported["events"] == turn["events"]
    assert (tmp_path / "analysis/turns.jsonl").stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_checkpoint_failure_never_retries_successful_gemini_or_delivers_fallback(
    writer,
):
    from app.graph import nodes
    from app.services.archive_observer import observed_execution

    capture = SessionCapture("x", "Question?", "/ask-agentic", writer.settings)
    client = Mock()
    client.models.generate_content.return_value = SimpleNamespace(usage_metadata=None)

    async def fail_event(_record):
        raise ArchiveUnavailable("archive_connection_unavailable")

    writer.event = fail_event

    class Engine:
        @observed_execution
        def process(self, _question, _history, _session, _language, _request_info):
            try:
                nodes._invoke_with_retry(
                    lambda: nodes._provider_generate(client, model="fictional"),
                    "generation",
                )
            except Exception:
                return {"answer": "Fallback must not escape."}

    with pytest.raises(ArchiveUnavailable):
        await asyncio.to_thread(
            Engine().process, "Question?", [], "x", "en", {"archive_observer": capture}
        )
    assert client.models.generate_content.call_count == 1
    with pytest.raises(ArchiveUnavailable):
        await capture.complete({"answer": "Fallback must not escape."})


@pytest.mark.asyncio
async def test_failed_model_attempts_and_direct_bm25_are_checkpointed(
    writer, monkeypatch
):
    from app.graph import nodes
    from app.services.advanced_rag import BM25Index
    from app.services.archive_observer import observed_execution

    capture = SessionCapture("x", "Question?", "/ask-agentic", writer.settings)
    transient = RuntimeError("fictional provider outage")
    transient.status_code = 503
    client = Mock()
    client.models.generate_content.side_effect = [
        transient,
        SimpleNamespace(usage_metadata=None),
    ]
    monkeypatch.setattr(nodes.time, "sleep", lambda *_: None)
    index = BM25Index()
    index.build(
        [
            Document(
                page_content="A fictional platform engineer.",
                metadata={"source": "fictional.txt"},
            ),
            Document(
                page_content="An unrelated fictional history.",
                metadata={"source": "other.txt"},
            ),
            Document(
                page_content="A different fictional topic.",
                metadata={"source": "third.txt"},
            ),
        ]
    )

    class Engine:
        @observed_execution
        def process(self, _question, _history, _session, _language, _request_info):
            index.search("platform", top_k=1)
            nodes._invoke_with_retry(
                lambda: nodes._provider_generate(client, model="fictional"),
                "generation",
            )
            return {"answer": "Answer."}

    await asyncio.to_thread(
        Engine().process, "Question?", [], "x", "en", {"archive_observer": capture}
    )
    assert writer.events[0]["kind"] == "search"
    assert (
        writer.events[0]["payload"]["documents"][0]["page_content"]
        == "A fictional platform engineer."
    )
    calls = [event["payload"] for event in writer.events if event["kind"] == "node"]
    assert [call["outcome"] for call in calls] == ["error", "success"]


@pytest.mark.asyncio
async def test_signed_stream_download_supports_large_files_and_rejects_tampering(
    tmp_path,
):
    body = (
        '{"schema_version":2,"conversation_id":"'
        + "a" * 64
        + '","revision":1,"padding":"'
        + "x" * 20_000_100
        + '","turns":[]}'
    ).encode()
    digest = hashlib.sha256(body).hexdigest()

    def provider(request):
        signature = _mac(
            KEY,
            [
                RESPONSE_DOMAIN,
                VERSION,
                request.headers["x-archive-signature"],
                request.headers["x-archive-nonce"],
                "200",
                digest,
            ],
        )
        return httpx.Response(
            200,
            content=body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
                "X-Archive-Version": VERSION,
                "X-Archive-Nonce": request.headers["x-archive-nonce"],
                "X-Archive-Signature": signature,
                "X-Archive-Content-Sha256": digest,
            },
        )

    transport = SessionTransport(KEY, VERSION, transport=httpx.MockTransport(provider))
    output = tmp_path / "session.json"
    assert await transport.download_file("a" * 64, output)
    assert hashlib.sha256(output.read_bytes()).hexdigest() == digest
    assert output.stat().st_mode & 0o777 == 0o600
    body = body[:-1] + b"x"
    with pytest.raises(ArchiveUnavailable):
        await transport.download_file("a" * 64, output)
    assert hashlib.sha256(output.read_bytes()).hexdigest() == digest


def test_streamed_analysis_accepts_large_sessions_and_rejects_partial_json(tmp_path):
    from scripts.export_session_archives import analyze

    source = tmp_path / "sessions"
    source.mkdir()
    path = source / "session.json"
    turn = {
        "turn_id": "b" * 32,
        "sequence": 1,
        "status": "started",
        "events": [],
        "padding": "x" * 200_000,
    }
    document = {
        "schema_version": 2,
        "conversation_id": "a" * 64,
        "revision": 1,
        "turns": [turn],
    }
    path.write_text(json.dumps(document))
    assert analyze(source, tmp_path / "analysis")["incomplete"] == 1
    path.write_text(json.dumps(document)[:-1])
    with pytest.raises(ValueError):
        analyze(source, tmp_path / "invalid")
    assert not (tmp_path / "invalid/turns.jsonl").exists()


@pytest.mark.parametrize("outcome", ["accepted", "absent", "expired"])
def test_activity_relay_is_bounded_private_and_does_not_publish(
    test_client, writer, monkeypatch, outcome
):
    from app.routes import session_activity

    monkeypatch.setattr(
        session_activity, "get_archive_settings", lambda: writer.settings
    )
    monkeypatch.setattr(session_activity, "SessionTransport", lambda *_: writer)
    writer.request = AsyncMock(return_value={"outcome": outcome})
    response = test_client.post(
        "/session/activity",
        json={"session_id": "web-opaque", "remaining_ms": 240000},
        headers={"Origin": "https://www.bolablg.com"},
    )
    assert response.status_code == 204
    assert response.content == b""
    args = writer.request.call_args.args
    assert args[0] == "POST" and args[1].endswith("/activity")
    assert "web-opaque" not in args[1]
    assert json.loads(args[2]) == {"remaining_ms": 240000}
    assert writer.events == [] and writer.flushes == []


@pytest.mark.parametrize(
    "body",
    [
        {"session_id": "x", "remaining_ms": 300001},
        {"session_id": "x", "remaining_ms": "300000"},
        {"session_id": "../x", "remaining_ms": 300000},
        {"session_id": "x", "remaining_ms": 300000, "extra": "forbidden"},
    ],
)
def test_activity_rejects_invalid_input(test_client, writer, body):
    response = test_client.post(
        "/session/activity",
        json=body,
        headers={"Origin": "https://chat.bolablg.com"},
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "origin", ["https://evilbolablg.com", "null", "http://[invalid"]
)
def test_activity_rejects_untrusted_origins(test_client, writer, origin):
    response = test_client.post(
        "/session/activity",
        json={"session_id": "x", "remaining_ms": 300000},
        headers={"Origin": origin},
    )
    assert response.status_code == 403


def test_activity_rejects_oversized_body(test_client, writer):
    response = test_client.post(
        "/session/activity",
        content=b"x" * 513,
        headers={
            "Origin": "https://chat.bolablg.com",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 413


def test_sse_done_requires_durable_delivery_receipt(test_client, writer, model):
    original = writer.event

    async def fail_delivery(record):
        if record["kind"] == "delivery":
            raise ArchiveUnavailable("fictional terminal rejection")
        return await original(record)

    writer.event = fail_delivery
    response = test_client.post(
        "/ask-agentic",
        json={"session_id": "x", "user_input": "Question?", "stream": True},
    )
    assert "event: error" in response.text
    assert "event: done" not in response.text
    assert writer.flushes == []
