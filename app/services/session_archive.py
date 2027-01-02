"""Complete private session events with durable admission and signed receipts."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

import httpx
from fastapi import HTTPException

from app.services.archive_transport import (
    ENDPOINT,
    REQUEST_DOMAIN,
    RESPONSE_DOMAIN,
    _mac,
    _unique_object,
)
from app.services.chat_archive import redact_text

logger = logging.getLogger("iBola.archive")
MAX_EVENT_BYTES = 1_000_000
_SCOPE = "ibola.complete_session_archive"
_SECRET_KEY = re.compile(
    r"(?:authorization|cookie|password|secret|api.?key|access.?token|auth.?token|bearer.?token|refresh.?token|auth.?key|identity.?key|owner.?key|admin.?key|private.?key|credential)|^token$",
    re.I,
)
_URL_SECRET = re.compile(
    r"([?&](?:token|key|secret|password|signature|credential|access_token|api_key)=)[^&\s]+",
    re.I,
)
_ARCHIVE_SECRET_TEXT = re.compile(
    r"(?<!\w)[\"']?(?:[A-Z0-9_]*(?:owner.?key|admin.?key|auth.?key|identity.?key|private.?key|auth.?token|refresh.?token|api.?key|access.?token|password|secret|credential)[A-Z0-9_]*|token)[\"']?\s*[:=]\s*[\"']?[^\s\"';,}]{8,}",
    re.I,
)
_TASKS: set[asyncio.Task] = set()


class ArchiveUnavailable(RuntimeError):
    """No user answer may be delivered without a durable archive receipt."""


def cache_has_complete_snapshot(result):
    snapshot = result.get("_archive_snapshot")
    if type(snapshot) is not list:
        return False
    try:
        return all(
            type(item) is dict
            and item.get("kind") in {"search", "node"}
            and type(item.get("payload")) is dict
            and "_cache" not in item["payload"]
            and len(
                json.dumps(
                    sanitize(
                        _cache_payload(
                            item, result.get("provenance"), index, len(snapshot)
                        )
                    ),
                    ensure_ascii=False,
                ).encode()
            )
            < 950_000
            for index, item in enumerate(snapshot)
        )
    except (TypeError, ValueError, ArchiveUnavailable):
        return False


def _cache_payload(item, origin, index, count):
    # Keep original metadata depth: wrapping payloads would reject a valid
    # deepest-level source snapshot when replayed from cache.
    return {
        **item["payload"],
        "_cache": {
            "origin": origin,
            "original_kind": item["kind"],
            "snapshot_index": index,
            "snapshot_count": count,
        },
    }


def _utc():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sanitize(value, *, session_id="", path="", redactions=None, depth=0):
    """Keep nested safe metadata and full chunks, redact secrets recursively."""
    if redactions is None:
        redactions = []
    if depth > 24:
        raise ArchiveUnavailable("archive_nesting_limit")
    if hasattr(value, "page_content") and hasattr(value, "metadata"):
        value = {"page_content": value.page_content, "metadata": value.metadata}
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    elif isinstance(value, Enum):
        value = value.value
    if value is None or type(value) in {bool, int}:
        return value
    if type(value) is float:
        return value if math.isfinite(value) else None
    if type(value) is str:
        # redact_text has a text-field bound; process long KB chunks in full.
        text, archive_hits = _ARCHIVE_SECRET_TEXT.subn("[redacted]", value)
        text, text_hits = redact_text(text, max_length=MAX_EVENT_BYTES)
        text, url_hits = _URL_SECRET.subn(r"\1[redacted]", text)
        text, user_hits = re.subn(
            r"(https?://)[^/@\s]+:[^/@\s]+@", r"\1[redacted]@", text
        )
        hits = archive_hits + text_hits + url_hits + user_hits
        if len(session_id) >= 8:
            hits += text.count(session_id)
            text = text.replace(session_id, "[redacted]")
        if hits:
            redactions.append(
                {"path": path, "count": hits, "reason": "credential_or_contact"}
            )
        return text
    if type(value) in {tuple, list}:
        return [
            sanitize(
                item,
                session_id=session_id,
                path=f"{path}/{i}",
                redactions=redactions,
                depth=depth + 1,
            )
            for i, item in enumerate(value)
        ]
    if type(value) is dict:
        result = {}
        for key, item in value.items():
            if type(key) is not str or key in {"__proto__", "constructor", "prototype"}:
                raise ArchiveUnavailable("unsupported_metadata_key")
            name = sanitize(
                key,
                session_id=session_id,
                path=path,
                redactions=redactions,
                depth=depth + 1,
            )
            if _SECRET_KEY.search(key):
                result[name] = "[redacted]"
                redactions.append(
                    {"path": f"{path}/{name}", "count": 1, "reason": "sensitive_key"}
                )
            else:
                result[name] = sanitize(
                    item,
                    session_id=session_id,
                    path=f"{path}/{name}",
                    redactions=redactions,
                    depth=depth + 1,
                )
        return result
    # Explicitly record unavailable non-JSON metadata instead of arbitrary repr,
    # which can contain credentials or implementation-specific object state.
    return {"unavailable_type": type(value).__name__}


def _key(secret):
    encoded = secret.get_secret_value() if secret else ""
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) != 32 or base64.b64encode(raw).decode() != encoded:
        raise ArchiveUnavailable("invalid_archive_configuration")
    return raw


class SessionTransport:
    def __init__(self, key, version, *, transport=None):
        if len(key) != 32 or not re.fullmatch(
            r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", version
        ):
            raise ArchiveUnavailable("invalid_archive_configuration")
        self.key, self.version, self.transport = key, version, transport

    async def request(self, method, path, body=b"", *, maximum=4096):
        nonce, now = secrets.token_hex(32), int(time.time() * 1000)
        content_hash = hashlib.sha256(body).hexdigest()
        signature = _mac(
            self.key,
            [
                REQUEST_DOMAIN,
                self.version,
                method,
                path,
                str(now),
                str(now + 4000),
                nonce,
                content_hash,
            ],
        )
        headers = {
            "X-Archive-Version": self.version,
            "X-Archive-Timestamp": str(now),
            "X-Archive-Deadline": str(now + 4000),
            "X-Archive-Nonce": nonce,
            "X-Archive-Content-Sha256": content_hash,
            "X-Archive-Signature": signature,
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
        }
        try:
            async with asyncio.timeout(5):
                async with httpx.AsyncClient(
                    transport=self.transport,
                    timeout=5,
                    follow_redirects=False,
                    trust_env=False,
                ) as client:
                    async with client.stream(
                        method, ENDPOINT + path, content=body, headers=headers
                    ) as response:
                        if (
                            response.status_code not in {200, 503}
                            or response.headers.get("Content-Encoding", "identity")
                            != "identity"
                        ):
                            raise ArchiveUnavailable("archive_receipt_unavailable")
                        raw = bytearray()
                        async for chunk in response.aiter_bytes():
                            raw.extend(chunk)
                            if len(raw) > maximum:
                                raise ArchiveUnavailable("archive_receipt_size")
                        expected = _mac(
                            self.key,
                            [
                                RESPONSE_DOMAIN,
                                self.version,
                                signature,
                                nonce,
                                str(response.status_code),
                                hashlib.sha256(raw).hexdigest(),
                            ],
                        )
                        if (
                            response.headers.get("X-Archive-Version") != self.version
                            or response.headers.get("X-Archive-Nonce") != nonce
                            or not hmac.compare_digest(
                                expected,
                                response.headers.get("X-Archive-Signature", ""),
                            )
                        ):
                            raise ArchiveUnavailable("archive_receipt_invalid")
                        result = json.loads(raw, object_pairs_hook=_unique_object)
                        if (
                            type(result) is not dict
                            or type(result.get("outcome")) is not str
                        ):
                            raise ArchiveUnavailable("archive_receipt_invalid")
                        return result
        except ArchiveUnavailable:
            raise
        except Exception:
            raise ArchiveUnavailable("archive_connection_unavailable") from None

    async def event(self, record):
        body = json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        if len(body) > MAX_EVENT_BYTES:
            raise ArchiveUnavailable("archive_event_size_limit")
        path = f"/v2/archive/events/{record['conversation_id']}/{record['turn_id']}/{record['event_id']}"
        wanted = hashlib.sha256(body).hexdigest()
        transient = {"invalid_deadline", "deadline_expired"}
        try:
            async with asyncio.timeout(14):
                for attempt in range(3):
                    try:
                        result = await self.request("PUT", path, body)
                    except ArchiveUnavailable:
                        result = {"outcome": "uncertain"}
                    if result.get("outcome") == "accepted":
                        if result.get("digest") != wanted:
                            raise ArchiveUnavailable("archive_event_digest_mismatch")
                        return result
                    if result.get("outcome") != "uncertain" and not (
                        result.get("outcome") == "held"
                        and result.get("reason") in transient
                    ):
                        raise ArchiveUnavailable("archive_event_not_accepted")
                    # Reconcile before an identical replay. A missing status
                    # receipt never establishes absence or permits a new write.
                    result = await self.request("GET", path + "/status")
                    if result.get("outcome") == "accepted":
                        if result.get("digest") != wanted:
                            raise ArchiveUnavailable("archive_event_digest_mismatch")
                        return result
                    if result.get("outcome") != "absent" or attempt == 2:
                        raise ArchiveUnavailable("archive_event_status_unavailable")
        except TimeoutError:
            raise ArchiveUnavailable("archive_event_deadline") from None
        raise ArchiveUnavailable("archive_event_not_accepted")

    async def download_file(self, conversation, destination):
        """Verify and atomically save a signed R2 stream of any admitted size."""
        if not re.fullmatch(r"[a-f0-9]{64}", conversation):
            raise ArchiveUnavailable("invalid_conversation_identifier")
        path = f"/v2/archive/sessions/{conversation}/download"
        nonce, now = secrets.token_hex(32), int(time.time() * 1000)
        signature = _mac(
            self.key,
            [
                REQUEST_DOMAIN,
                self.version,
                "GET",
                path,
                str(now),
                str(now + 4000),
                nonce,
                hashlib.sha256(b"").hexdigest(),
            ],
        )
        headers = {
            "X-Archive-Version": self.version,
            "X-Archive-Timestamp": str(now),
            "X-Archive-Deadline": str(now + 4000),
            "X-Archive-Nonce": nonce,
            "X-Archive-Content-Sha256": hashlib.sha256(b"").hexdigest(),
            "X-Archive-Signature": signature,
            "Accept-Encoding": "identity",
        }
        temporary = None
        try:
            async with httpx.AsyncClient(
                transport=self.transport,
                timeout=120,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                async with client.stream(
                    "GET", ENDPOINT + path, headers=headers
                ) as response:
                    if (
                        response.headers.get("Content-Encoding", "identity")
                        != "identity"
                        or response.headers.get("X-Archive-Version") != self.version
                        or response.headers.get("X-Archive-Nonce") != nonce
                    ):
                        raise ArchiveUnavailable("archive_download_receipt_invalid")
                    if response.status_code == 503:
                        raw = bytearray()
                        async for part in response.aiter_bytes():
                            raw.extend(part)
                            if len(raw) > 4096:
                                raise ArchiveUnavailable(
                                    "archive_download_receipt_size"
                                )
                        expected = _mac(
                            self.key,
                            [
                                RESPONSE_DOMAIN,
                                self.version,
                                signature,
                                nonce,
                                "503",
                                hashlib.sha256(raw).hexdigest(),
                            ],
                        )
                        if not hmac.compare_digest(
                            expected, response.headers.get("X-Archive-Signature", "")
                        ):
                            raise ArchiveUnavailable("archive_download_receipt_invalid")
                        return False
                    hash_value = response.headers.get("X-Archive-Content-Sha256", "")
                    if response.status_code != 200 or not re.fullmatch(
                        r"[a-f0-9]{64}", hash_value
                    ):
                        raise ArchiveUnavailable("archive_download_unavailable")
                    expected = _mac(
                        self.key,
                        [
                            RESPONSE_DOMAIN,
                            self.version,
                            signature,
                            nonce,
                            "200",
                            hash_value,
                        ],
                    )
                    if not hmac.compare_digest(
                        expected, response.headers.get("X-Archive-Signature", "")
                    ):
                        raise ArchiveUnavailable("archive_download_receipt_invalid")
                    length = int(response.headers.get("Content-Length", "-1"))
                    if not 0 < length <= 5_000_000_000:
                        raise ArchiveUnavailable("archive_download_size")
                    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    with tempfile.NamedTemporaryFile(
                        dir=destination.parent, prefix=".session-", delete=False
                    ) as stream:
                        temporary = stream.name
                        hash_object = hashlib.sha256()
                        received = 0
                        async for part in response.aiter_bytes():
                            received += len(part)
                            if received > length:
                                raise ArchiveUnavailable("archive_download_size")
                            hash_object.update(part)
                            stream.write(part)
                    if received != length or hash_object.hexdigest() != hash_value:
                        raise ArchiveUnavailable("archive_download_digest_mismatch")
                    os.replace(temporary, destination)
                    temporary = None
                    return True
        finally:
            if temporary is not None:
                os.unlink(temporary)


class SessionCapture:
    """One durable turn, owned by the outermost HTTP endpoint."""

    def __init__(self, session_id, question, endpoint, settings):
        self.session_id, self.question, self.endpoint = session_id, question, endpoint
        identity_key = _key(settings.identity_key)
        self.conversation = hmac.new(
            identity_key, b"ibola/session/v2\x00" + session_id.encode(), hashlib.sha256
        ).hexdigest()
        self.turn = uuid4().hex
        if getattr(settings, "storage_backend", "worker") == "gcs":
            from app.services.gcs_session_archive import GcsSessionTransport

            self.transport = GcsSessionTransport(settings, self.conversation)
        else:
            self.transport = SessionTransport(
                _key(settings.auth_key), settings.worker_version
            )
        self.loop = asyncio.get_running_loop()
        self.index, self.detached, self.closed = 0, False, False
        self.final_result = None
        self.started = time.monotonic()
        self.events = []
        self.lock = threading.Lock()
        self.requires_snapshot = True
        self.emit_lock = asyncio.Lock()
        self.result_stored = self.delivery_done = False
        self.terminal_lock = asyncio.Lock()
        self.finish_task = None
        self.checkpoint_failed = False
        self.execution_metadata = {}

    async def emit(self, kind, payload):
        async with self.emit_lock:
            return await self._emit(kind, payload)

    async def _emit(self, kind, payload):
        if self.closed and kind in {"node", "search"}:
            return None
        redactions = []
        safe = sanitize(payload, session_id=self.session_id, redactions=redactions)
        if redactions:
            safe["redactions"] = redactions
        event = {
            "schema_version": 2,
            "conversation_id": self.conversation,
            "turn_id": self.turn,
            "event_id": uuid4().hex,
            "index": self.index,
            "kind": kind,
            "timestamp": _utc(),
            "payload": safe,
        }
        reply = await self.transport.event(event)
        self.index += 1
        if kind in {"search", "node"}:
            self.events.append({"kind": kind, "payload": safe})
        return reply

    def checkpoint(self, kind, payload):
        with self.lock:
            if self.closed:
                if kind == "node" and payload.get("node") == "model_call":
                    kind, payload = "usage", {**payload, "late": True}
                else:
                    return
            if kind != "usage":
                self.assert_healthy()
            try:
                future = asyncio.run_coroutine_threadsafe(
                    self.emit(kind, payload), self.loop
                )
                future.result(timeout=16)
            except Exception:
                if "future" in locals():
                    future.cancel()
                self.checkpoint_failed = True
                raise ArchiveUnavailable("archive_checkpoint_unavailable") from None

    def assert_healthy(self):
        if self.checkpoint_failed:
            raise ArchiveUnavailable("archive_checkpoint_unavailable")
        if self.closed:
            raise ArchiveUnavailable("archive_turn_finalized")

    def snapshot(self):
        return list(self.events)

    def observe(self, result):
        if isinstance(result, dict):
            self.final_result = result
            self.execution_metadata.setdefault(
                "initial_agent_type", result.get("agent_type")
            )
            for key in [
                "workflow_errors",
                "workflow_warnings",
                "_retryable",
                "verification_method",
                "delivery_safety",
            ]:
                if key in result and key not in self.execution_metadata:
                    self.execution_metadata[key] = result[key]

    async def persist_result(self, result):
        async with self.terminal_lock:
            await self._persist_result(result)

    async def _persist_result(self, result):
        if self.result_stored:
            return
        self.assert_healthy()
        self.closed = True
        snapshot = result.get("_archive_snapshot")
        if result.get("cached") is True:
            if snapshot is None:
                raise ArchiveUnavailable("cache_missing_archive_snapshot")
            for index, item in enumerate(snapshot):
                await self.emit(
                    "cache",
                    _cache_payload(
                        item, result.get("provenance"), index, len(snapshot)
                    ),
                )
        response = {
            key: value
            for key, value in result.items()
            if key not in {"session_id", "_archive_snapshot"}
        }
        response["total_duration_ms"] = (time.monotonic() - self.started) * 1000
        response["execution_metadata"] = dict(self.execution_metadata)
        calls = [
            item["payload"].get("usage_metadata")
            for item in self.events
            if item["kind"] == "node" and item["payload"].get("node") == "model_call"
        ]
        response["model_usage"] = {
            "observed_calls": len(calls),
            "missing_usage_calls": sum(item is None for item in calls),
            "calls": calls,
        }
        await self.emit("result", response)
        self.result_stored = True

    async def complete(self, result, delivery="response_prepared"):
        async with self.terminal_lock:
            await self._complete(result, delivery)

    async def _complete(self, result, delivery):
        if self.delivery_done:
            return
        await self._persist_result(result)
        await self.emit(
            "delivery",
            {
                "observation": delivery,
                "server_observed_elapsed_ms": (time.monotonic() - self.started) * 1000,
            },
        )
        self.delivery_done = True

    async def finish_stream(self, completed):
        if self.delivery_done:
            return

        async def finish():
            if self.final_result is not None:
                await self.complete(
                    self.final_result,
                    "stream_completed" if completed else "stream_interrupted",
                )
            else:
                self.closed = True
                await self.emit(
                    "failure", {"reason": "generation_interrupted", "answer": None}
                )
                await self.emit("delivery", {"observation": "stream_interrupted"})
                self.delivery_done = True

        if self.finish_task is None:
            self.finish_task = asyncio.create_task(finish())
            _TASKS.add(self.finish_task)
            self.finish_task.add_done_callback(_TASKS.discard)
        await asyncio.shield(self.finish_task)


class SessionScope:
    requires_snapshot = True

    def __init__(self, capture, owner):
        self.capture, self.owner = capture, owner

    def observe(self, result):
        self.capture.observe(result)

    async def complete(self, result):
        self.observe(result)
        if self.owner:
            await self.capture.complete(result)

    def detach(self):
        if self.owner:
            self.capture.detached = True
            return self.capture
        return None


@asynccontextmanager
async def capture_session(request, session_id, question, endpoint, settings):
    capture = request.scope.get(_SCOPE)
    if capture is not None:
        yield SessionScope(capture, False)
        return
    try:
        capture = SessionCapture(session_id, question, endpoint, settings)
        from app.services.provenance import runtime_provenance

        await capture.emit(
            "request",
            {
                "question": question,
                "endpoint": endpoint,
                "started_at": _utc(),
                "provenance": runtime_provenance(),
            },
        )
    except Exception:
        logger.error("archive_admission_unavailable")
        raise HTTPException(
            503, "Chat storage is temporarily unavailable. Please try again shortly."
        ) from None
    request.scope[_SCOPE] = capture
    try:
        yield SessionScope(capture, True)
    except BaseException:
        if not capture.closed:
            capture.closed = True
            try:
                await capture.emit(
                    "failure", {"reason": "request_failed_or_cancelled", "answer": None}
                )
            except Exception:
                logger.error("archive_terminal_checkpoint_pending")
        raise
    finally:
        if not capture.detached:
            request.scope.pop(_SCOPE, None)
