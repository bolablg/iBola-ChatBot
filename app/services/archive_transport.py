"""Authenticated, bounded transport for private anonymous R2 archives."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import math
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.services.chat_archive import ArchiveTurn

ENDPOINT = "https://ibola-state.bolaji-balogoun.workers.dev"
REQUEST_DOMAIN = "ibola-private-archive-request-v1"
RESPONSE_DOMAIN = "ibola-private-archive-response-v1"
MAX_RESPONSE_BYTES = 4096
_HEX = re.compile(r"^[a-f0-9]{64}$")
_TURN = re.compile(r"^[a-f0-9]{32}$")
_VERSION = re.compile(r"^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$")
_OUTCOMES = frozenset(
    {
        "begun",
        "stored",
        "aborted",
        "deleted",
        "absent",
        "held",
        "uncertain",
        "ready",
        "bootstrapping",
    }
)
_COUNTERS = frozenset(
    {"protected_bytes", "occupied_bytes", "reserved_bytes", "capacity_bytes"}
)


@dataclass(frozen=True)
class ArchiveConnection:
    key: bytes = field(repr=False)
    worker_version: str
    endpoint: str = ENDPOINT
    timeout_seconds: float = 1.8

    def __post_init__(self):
        if type(self.key) is not bytes or len(self.key) != 32:
            raise ValueError("invalid_archive_key")
        if type(self.worker_version) is not str or not _VERSION.fullmatch(
            self.worker_version
        ):
            raise ValueError("invalid_worker_version")
        if self.endpoint != ENDPOINT:
            raise ValueError("unexpected_archive_endpoint")
        if (
            type(self.timeout_seconds) not in {int, float}
            or not math.isfinite(self.timeout_seconds)
            or not 0.1 <= self.timeout_seconds <= 2
        ):
            raise ValueError("invalid_archive_timeout")


@dataclass(frozen=True)
class ArchiveReply:
    outcome: str
    digest: str | None = None


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate_response_field")
        result[name] = value
    return result


def _mac(key: bytes, fields: list[str]) -> str:
    return hmac.new(key, "\n".join(fields).encode("utf-8"), hashlib.sha256).hexdigest()


def _path(conversation: str, turn: str) -> str:
    if (
        type(conversation) is not str
        or not _HEX.fullmatch(conversation)
        or type(turn) is not str
        or not _TURN.fullmatch(turn)
    ):
        raise ValueError("invalid_archive_identity")
    return f"/v1/archives/{conversation}/{turn}"


class ArchiveTransport:
    """One attempt per operation. Unknown outcomes are never resubmitted here.

    An injected transport is an in-process test seam, not a deployment option.
    No caller-supplied URL, proxy environment, redirect or provider fallback is
    accepted. This client never prints rejected response content or exceptions.
    """

    def __init__(
        self,
        connection: ArchiveConnection,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.connection = connection
        self._transport = transport

    async def _request(
        self,
        method: str,
        path: str,
        body: bytes = b"",
        *,
        expected_digest: str | None = None,
    ) -> ArchiveReply:
        cfg = self.connection
        nonce = secrets.token_hex(32)
        now = int(time.time() * 1000)
        signature = _mac(
            cfg.key,
            [
                REQUEST_DOMAIN,
                cfg.worker_version,
                method,
                path,
                str(now),
                str(now + int(cfg.timeout_seconds * 1000)),
                nonce,
                hashlib.sha256(body).hexdigest(),
            ],
        )
        headers = {
            "X-Archive-Version": cfg.worker_version,
            "X-Archive-Timestamp": str(now),
            "X-Archive-Deadline": str(now + int(cfg.timeout_seconds * 1000)),
            "X-Archive-Nonce": nonce,
            "X-Archive-Content-Sha256": hashlib.sha256(body).hexdigest(),
            "X-Archive-Signature": signature,
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
        }
        try:
            # httpx's separate read/connect timeouts alone do not bound a slow
            # response which keeps delivering small chunks. Bound the whole call.
            async with asyncio.timeout(cfg.timeout_seconds):
                async with httpx.AsyncClient(
                    transport=self._transport,
                    timeout=cfg.timeout_seconds,
                    follow_redirects=False,
                    trust_env=False,
                ) as client:
                    async with client.stream(
                        method, cfg.endpoint + path, headers=headers, content=body
                    ) as response:
                        if response.status_code not in {200, 503}:
                            return ArchiveReply("uncertain")
                        if (
                            response.headers.get("Content-Encoding", "identity")
                            != "identity"
                        ):
                            return ArchiveReply("uncertain")
                        if (
                            response.headers.get("X-Archive-Version")
                            != cfg.worker_version
                            or response.headers.get("X-Archive-Nonce") != nonce
                        ):
                            return ArchiveReply("uncertain")
                        received = response.headers.get("X-Archive-Signature", "")
                        if not _HEX.fullmatch(received):
                            return ArchiveReply("uncertain")
                        raw = bytearray()
                        async for chunk in response.aiter_raw():
                            raw.extend(chunk)
                            if len(raw) > MAX_RESPONSE_BYTES:
                                return ArchiveReply("uncertain")
                        wanted = _mac(
                            cfg.key,
                            [
                                RESPONSE_DOMAIN,
                                cfg.worker_version,
                                signature,
                                nonce,
                                str(response.status_code),
                                hashlib.sha256(raw).hexdigest(),
                            ],
                        )
                        if not hmac.compare_digest(wanted, received):
                            return ArchiveReply("uncertain")
                        data: Any = json.loads(raw, object_pairs_hook=_unique_object)
                        if type(data) is not dict or not set(data) <= {
                            "outcome",
                            "digest",
                            *_COUNTERS,
                        }:
                            return ArchiveReply("uncertain")
                        outcome = data.get("outcome")
                        if type(outcome) is not str or outcome not in _OUTCOMES:
                            return ArchiveReply("uncertain")
                        if (response.status_code == 503) != (
                            outcome in {"held", "uncertain"}
                        ):
                            return ArchiveReply("uncertain")
                        if any(
                            type(data[n]) is not int
                            or not 0 <= data[n] <= 5_000_000_000
                            for n in _COUNTERS & data.keys()
                        ):
                            return ArchiveReply("uncertain")
                        digest_value = data.get("digest")
                        if digest_value is not None and (
                            type(digest_value) is not str
                            or not _HEX.fullmatch(digest_value)
                        ):
                            return ArchiveReply("uncertain")
                        if outcome == "stored" and (
                            expected_digest is None or digest_value != expected_digest
                        ):
                            return ArchiveReply("uncertain")
                        return ArchiveReply(outcome, digest_value)
        except Exception:
            # Includes connection/read errors, overall timeout and invalid JSON.
            # Cancellation remains cancellation and must not be called failure.
            return ArchiveReply("uncertain")

    async def begin(self, conversation: str, turn: str) -> ArchiveReply:
        return await self._request("POST", _path(conversation, turn) + "/begin")

    async def abort(self, conversation: str, turn: str) -> ArchiveReply:
        return await self._request("DELETE", _path(conversation, turn) + "/begin")

    async def put(self, record: ArchiveTurn) -> ArchiveReply:
        body = record.to_bytes()
        return await self._request(
            "PUT",
            _path(record.conversation_id, record.turn_id),
            body,
            expected_digest=hashlib.sha256(body).hexdigest(),
        )

    async def status(self, record: ArchiveTurn) -> ArchiveReply:
        body = record.to_bytes()
        return await self._request(
            "GET",
            _path(record.conversation_id, record.turn_id) + "/status",
            expected_digest=hashlib.sha256(body).hexdigest(),
        )
