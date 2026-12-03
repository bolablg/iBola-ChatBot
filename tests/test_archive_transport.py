"""Synthetic private transport receipts never stand in for hosted R2 evidence."""

import asyncio
import hashlib
import hmac
import json
import time
from pathlib import Path

import httpx
import pytest

from app.services.archive_transport import ENDPOINT, ArchiveConnection, ArchiveTransport
from app.services.chat_archive import ArchiveTurn

ROOT = Path(__file__).resolve().parents[1]
VERSION = "00000000-0000-4000-8000-000000000001"
KEY = bytes(32)


@pytest.fixture
def record():
    data = (ROOT / "deploy/r2-archive/test/python-record.json").read_bytes()
    value = ArchiveTurn.model_validate_json(data)
    # The Worker consumes this fixture too. Adding Python schema fields must
    # not leave cross-language tests silently exercising an obsolete body.
    assert value.to_bytes() == data.rstrip(b"\n")
    return value


def mac(fields, key=KEY):
    return hmac.new(key, "\n".join(fields).encode(), hashlib.sha256).hexdigest()


def reply(request, data=None, *, status=200, raw=None, mutate_headers=None):
    header = request.headers
    assert (
        header["x-archive-content-sha256"]
        == hashlib.sha256(request.content).hexdigest()
    )
    assert header["x-archive-signature"] == mac(
        [
            "ibola-private-archive-request-v1",
            VERSION,
            request.method,
            request.url.path,
            header["x-archive-timestamp"],
            header["x-archive-deadline"],
            header["x-archive-nonce"],
            header["x-archive-content-sha256"],
        ]
    )
    assert request.url.host == "ibola-state.bolaji-balogoun.workers.dev"
    assert request.url.scheme == "https" and not request.url.query
    assert (
        int(header["x-archive-deadline"]) - int(header["x-archive-timestamp"]) <= 2000
    )
    assert "authorization" not in header and header["accept-encoding"] == "identity"
    if raw is None:
        raw = json.dumps(data or {"outcome": "begun"}, separators=(",", ":")).encode()
    headers = {
        "X-Archive-Version": VERSION,
        "X-Archive-Nonce": header["x-archive-nonce"],
        "X-Archive-Signature": mac(
            [
                "ibola-private-archive-response-v1",
                VERSION,
                header["x-archive-signature"],
                header["x-archive-nonce"],
                str(status),
                hashlib.sha256(raw).hexdigest(),
            ]
        ),
    }
    if mutate_headers:
        headers.update(mutate_headers)
    return httpx.Response(status, headers=headers, stream=httpx.ByteStream(raw))


@pytest.mark.asyncio
async def test_exact_record_receipt_and_status_require_matching_digest(record):
    calls = []
    digest = hashlib.sha256(record.to_bytes()).hexdigest()

    def handler(request):
        calls.append(request)
        if request.method == "PUT":
            assert request.content == record.to_bytes()
        return reply(request, {"outcome": "stored", "digest": digest})

    client = ArchiveTransport(
        ArchiveConnection(KEY, VERSION), transport=httpx.MockTransport(handler)
    )
    assert (await client.put(record)).outcome == "stored"
    assert (await client.status(record)).outcome == "stored"
    assert [r.method for r in calls] == ["PUT", "GET"]
    assert calls[0].url.path.endswith(record.turn_id)
    assert calls[1].url.path.endswith(record.turn_id + "/status")


@pytest.mark.asyncio
async def test_begin_and_abort_are_empty_private_operations(record):
    calls = []

    def handler(request):
        calls.append(request)
        assert request.content == b""
        return reply(
            request, {"outcome": "begun" if request.method == "POST" else "aborted"}
        )

    client = ArchiveTransport(
        ArchiveConnection(KEY, VERSION), transport=httpx.MockTransport(handler)
    )
    assert (
        await client.begin(record.conversation_id, record.turn_id)
    ).outcome == "begun"
    assert (
        await client.abort(record.conversation_id, record.turn_id)
    ).outcome == "aborted"
    assert [r.method for r in calls] == ["POST", "DELETE"]
    assert all(r.url.path.endswith("/begin") for r in calls)


@pytest.mark.parametrize(
    "headers",
    [
        {"X-Archive-Version": "00000000-0000-4000-8000-000000000002"},
        {"X-Archive-Nonce": "0" * 64},
        {"X-Archive-Signature": "0" * 64},
        {"X-Archive-Signature": "invalid"},
        {"Content-Encoding": "gzip"},
    ],
)
@pytest.mark.asyncio
async def test_invalid_receipt_headers_never_mean_stored(record, headers):
    calls = []

    def handler(request):
        calls.append(request)
        return reply(
            request,
            {
                "outcome": "stored",
                "digest": hashlib.sha256(record.to_bytes()).hexdigest(),
            },
            mutate_headers=headers,
        )

    client = ArchiveTransport(
        ArchiveConnection(KEY, VERSION), transport=httpx.MockTransport(handler)
    )
    assert (await client.put(record)).outcome == "uncertain"
    assert len(calls) == 1


@pytest.mark.parametrize(
    "raw,status",
    [
        (b'{"outcome":"stored","digest":"' + b"0" * 64 + b'"}', 200),
        (b'{"outcome":"stored"}', 200),
        (b'{"outcome":"begun","outcome":"stored"}', 200),
        (b'{"outcome":"stored","request_info":"PRIVATE"}', 200),
        (b'{"outcome":"stored"}', 503),
        (b'{"outcome":"held"}', 200),
        (b'{"outcome":"invented"}', 200),
        (b'{"outcome":"begun","occupied_bytes":true}', 200),
        (b'{"outcome":"begun","occupied_bytes":NaN}', 200),
        (b"PRIVATE-RESPONSE" * 500, 200),
        (b"not-json", 503),
    ],
)
@pytest.mark.asyncio
async def test_even_signed_invalid_or_oversized_replies_are_unknown(
    record, raw, status
):
    client = ArchiveTransport(
        ArchiveConnection(KEY, VERSION),
        transport=httpx.MockTransport(
            lambda request: reply(request, raw=raw, status=status)
        ),
    )
    assert (await client.put(record)).outcome == "uncertain"


@pytest.mark.parametrize("status", [302, 403, 404, 500])
@pytest.mark.asyncio
async def test_unsigned_errors_and_redirects_are_not_followed_or_retried(
    record, status
):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            status,
            headers={"Location": "https://other.invalid/private"},
            content=b"PRIVATE",
        )

    client = ArchiveTransport(
        ArchiveConnection(KEY, VERSION), transport=httpx.MockTransport(handler)
    )
    assert (await client.put(record)).outcome == "uncertain"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_lost_receipt_after_submission_is_not_replayed(record):
    submitted = []

    def handler(request):
        submitted.append(request.content)
        raise httpx.ReadError("Fictional lost acknowledgement")

    client = ArchiveTransport(
        ArchiveConnection(KEY, VERSION), transport=httpx.MockTransport(handler)
    )
    assert (await client.put(record)).outcome == "uncertain"
    assert submitted == [record.to_bytes()]


@pytest.mark.asyncio
async def test_overall_deadline_bounds_a_response_that_keeps_dribbling(record):
    class Dribble(httpx.AsyncByteStream):
        chunks = 0

        async def __aiter__(self):
            for _ in range(100):
                await asyncio.sleep(0.03)
                self.chunks += 1
                yield b" "

    stream = Dribble()

    def handler(request):
        response = reply(request)
        return httpx.Response(200, headers=response.headers, stream=stream)

    client = ArchiveTransport(
        ArchiveConnection(KEY, VERSION, timeout_seconds=0.1),
        transport=httpx.MockTransport(handler),
    )
    started = time.monotonic()
    assert (await client.put(record)).outcome == "uncertain"
    assert time.monotonic() - started < 0.8
    assert stream.chunks < 20


@pytest.mark.asyncio
async def test_cancellation_is_not_a_false_failure_or_second_write(record):
    calls = []

    def handler(request):
        calls.append(request)
        raise asyncio.CancelledError()

    client = ArchiveTransport(
        ArchiveConnection(KEY, VERSION), transport=httpx.MockTransport(handler)
    )
    with pytest.raises(asyncio.CancelledError):
        await client.put(record)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"endpoint": "https://other.invalid"},
        {"endpoint": ENDPOINT + "/"},
        {"key": b"short"},
        {"worker_version": "not-a-version"},
        {"timeout_seconds": True},
        {"timeout_seconds": 20},
        {"timeout_seconds": float("nan")},
    ],
)
def test_config_cannot_redirect_or_disable_bounded_private_transport(changes):
    values = {"key": KEY, "worker_version": VERSION, **changes}
    with pytest.raises(ValueError):
        ArchiveConnection(**values)
    assert repr(KEY) not in repr(ArchiveConnection(KEY, VERSION))
