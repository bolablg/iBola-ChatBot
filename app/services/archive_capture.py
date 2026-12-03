"""Fail-open request capture for private owner analysis, not serving history."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.services.archive_transport import ArchiveConnection, ArchiveTransport
from app.services.chat_archive import build_archive_turn
from app.settings import get_archive_settings

logger = logging.getLogger("iBola.archive")
_SCOPE_KEY = "ibola.private_archive_capture"
_FINALIZERS: set[asyncio.Task] = set()


class Capture:
    """Only an acknowledged final record is called stored.

    Raw request text exists only in request memory before deterministic
    minimization. Neither it nor rejected values are included in diagnostics.
    """

    def __init__(self, session_id, question, endpoint, key, transport, sources):
        self.session_id, self.question, self.endpoint = session_id, question, endpoint
        self.key, self.transport, self.sources = key, transport, sources
        self.turn = uuid4()
        self.conversation = hmac.new(
            key,
            b"ibola/conversation-archive/v1\x00" + session_id.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        self.started_at = datetime.now(timezone.utc)
        self.started_clock = time.monotonic()
        self.registered = self.closed = self.detached = self.put_started = False
        self.final_result = None
        self.diagnostics = {}

    def event(self, outcome):
        emit = logger.info if outcome in {"stored", "abort_aborted"} else logger.warning
        emit(
            "archive_%s conversation=%s turn=%s",
            outcome,
            self.conversation,
            self.turn.hex,
        )

    def observe(self, result):
        if type(result) is not dict:
            return
        if "_retryable" in result:
            self.diagnostics["_retryable"] = result.get("_retryable") is True
        if "workflow_errors" in result:
            errors = result.get("workflow_errors")
            self.diagnostics["workflow_errors"] = (
                [None] * len(errors) if type(errors) in {list, tuple} else []
            )

    async def start(self):
        reply = await self.transport.begin(self.conversation, self.turn.hex)
        self.registered = reply.outcome == "begun"
        if not self.registered:
            self.closed = True
            self.event("begin_" + reply.outcome)

    async def abort_without_write(self):
        if self.registered and not self.put_started:
            try:
                reply = await self.transport.abort(self.conversation, self.turn.hex)
                self.event("abort_" + reply.outcome)
            except Exception:
                self.event("abort_uncertain")

    async def abort(self):
        if self.closed:
            return
        self.closed = True
        await self.abort_without_write()

    async def complete(self, result, delivery="response_prepared"):
        if self.closed or not self.registered:
            return
        self.closed = True
        try:
            final = {
                **result,
                **self.diagnostics,
                "response_time": time.monotonic() - self.started_clock,
            }
            record = build_archive_turn(
                self.session_id,
                self.question,
                final,
                key=self.key,
                known_sources=self.sources,
                started_at=self.started_at,
                completed_at=datetime.now(timezone.utc),
                endpoint=self.endpoint,
                delivery_observation=delivery,
                turn_id=self.turn,
            )
        except Exception:
            self.event("invalid_record")
            await self.abort_without_write()
            return
        self.put_started = True
        try:
            reply = await self.transport.put(record)
            self.event(reply.outcome)
            if reply.outcome == "held":
                # A verified hold is emitted before this operation reserves or
                # submits its PUT. It can safely close its open registration.
                self.put_started = False
                await self.abort_without_write()
        except Exception:
            self.event("uncertain")
        except asyncio.CancelledError:
            self.event("uncertain")
            raise

    async def finish_stream(self, completed):
        if self.closed:
            return

        async def finish():
            if self.final_result is None:
                await self.abort()
            else:
                await self.complete(
                    self.final_result,
                    "stream_completed" if completed else "stream_interrupted",
                )

        # Client cancellation must not cancel an already bounded publication.
        # Strong references retain only these short tasks, not a retry queue or
        # an in-memory authority. Crashes remain protected by durable begins.
        task = asyncio.create_task(finish())
        _FINALIZERS.add(task)
        task.add_done_callback(_FINALIZERS.discard)
        await asyncio.shield(task)


class CaptureCleanupMiddleware:
    """Own cleanup even if a returned stream is never first advanced."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        try:
            await self.app(scope, receive, send)
        finally:
            if scope.get("type") == "http":
                session_capture = scope.pop("ibola.complete_session_archive", None)
                if session_capture is not None:
                    from app.services.session_archive import ArchiveUnavailable

                    try:
                        await session_capture.finish_stream(completed=False)
                    except ArchiveUnavailable:
                        logger.error("archive_stream_terminal_receipt_unavailable")
                capture = scope.pop(_SCOPE_KEY, None)
                if capture is not None:
                    await capture.finish_stream(completed=False)


class CaptureScope:
    def __init__(self, capture=None, owner=False):
        self.capture, self.owner = capture, owner

    def observe(self, result):
        if self.capture is not None:
            self.capture.observe(result)

    async def complete(self, result):
        self.observe(result)
        if self.owner and self.capture is not None:
            await self.capture.complete(result)

    def detach(self):
        if self.owner and self.capture is not None:
            self.capture.detached = True
            return self.capture
        return None


def _sources():
    import config

    root = Path(config.DATA_PATH)
    return frozenset(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf", ".html"}
    )


@asynccontextmanager
async def capture_request(request, session_id, question, endpoint):
    # The explicit v2 activation switch precedes legacy opt-outs. Public tracing
    # and notification headers cannot disable complete production archiving.
    if os.environ.get("ARCHIVE_SESSION_ENABLED", "").casefold() in {"true", "1"}:
        from app.services.session_archive import capture_session

        async with capture_session(
            request, session_id, question, endpoint, get_archive_settings()
        ) as scope:
            yield scope
        return
    headers = request.headers
    if any(
        headers.get(name, "").strip() == "1"
        for name in (
            "x-ibola-no-archive",
            "x-ibola-no-trace",
            "x-ibola-no-notifications",
        )
    ):
        yield CaptureScope()
        return
    capture = None
    owner = False
    try:
        settings = get_archive_settings()
        if settings.enabled:
            capture = request.scope.get(_SCOPE_KEY)
            if capture is None:
                if type(session_id) is not str or not 8 <= len(session_id) <= 100:
                    raise ValueError("unsupported_archive_reference")
                encoded = (
                    settings.auth_key.get_secret_value() if settings.auth_key else ""
                )
                key = base64.b64decode(encoded, validate=True)
                if base64.b64encode(key).decode() != encoded:
                    raise ValueError("invalid_archive_key")
                connection = ArchiveConnection(
                    key,
                    settings.worker_version,
                    timeout_seconds=settings.timeout_seconds,
                )
                capture = Capture(
                    session_id,
                    question,
                    endpoint,
                    key,
                    ArchiveTransport(connection),
                    _sources(),
                )
                owner = True
                await capture.start()
                request.scope[_SCOPE_KEY] = capture
    except Exception:
        logger.warning("archive_unavailable reason=configuration_or_begin")
        capture = None
    if capture is None or not owner:
        # Yield outside the setup exception handler: application exceptions
        # must propagate once, never be caught and turned into a second yield.
        yield CaptureScope(capture, owner=False)
        return
    try:
        yield CaptureScope(capture, owner=True)
    finally:
        if not capture.detached:
            await capture.abort()
            request.scope.pop(_SCOPE_KEY, None)
