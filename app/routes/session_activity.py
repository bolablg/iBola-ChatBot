"""Bounded UI activity relay to the durable session archive."""

import hashlib
import hmac
import json
import os
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from app.services.session_archive import SessionTransport, _key
from app.settings import get_archive_settings

router = APIRouter()


class SessionActivity(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    session_id: str = Field(min_length=1, max_length=100, pattern=r"^[\w.-]+$")
    remaining_ms: int = Field(gt=0, le=300_000)


@router.post("/session/activity", status_code=204, tags=["Session"])
async def session_activity(request: Request):
    try:
        origin = urlsplit(request.headers.get("origin", ""))
        host = origin.hostname or ""
    except ValueError:
        raise HTTPException(403, "Unsupported origin") from None
    allowed = origin.scheme == "https" and (
        host == "bolablg.com"
        or host.endswith(".bolablg.com")
        or host == request.url.hostname
    )
    allowed = allowed or (
        origin.scheme == "http" and host in {"localhost", "127.0.0.1"}
    )
    if not allowed or origin.username or origin.password:
        raise HTTPException(403, "Unsupported origin")
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        raise HTTPException(415, "JSON required")
    raw = bytearray()
    async for part in request.stream():
        raw.extend(part)
        if len(raw) > 512:
            raise HTTPException(413, "Activity body too large")
    try:
        value = SessionActivity.model_validate_json(raw)
    except ValueError:
        raise HTTPException(422, "Invalid activity") from None
    if os.environ.get("ARCHIVE_SESSION_ENABLED", "").casefold() not in {"true", "1"}:
        return Response(status_code=204)
    settings = get_archive_settings()
    conversation = hmac.new(
        _key(settings.identity_key),
        b"ibola/session/v2\x00" + value.session_id.encode(),
        hashlib.sha256,
    ).hexdigest()
    if getattr(settings, "storage_backend", "worker") == "gcs":
        from app.services.gcs_session_archive import GcsSessionTransport

        reply = await GcsSessionTransport(settings, conversation).touch(
            value.remaining_ms
        )
    else:
        transport = SessionTransport(_key(settings.auth_key), settings.worker_version)
        reply = await transport.request(
            "POST",
            f"/v2/archive/sessions/{conversation}/activity",
            json.dumps({"remaining_ms": value.remaining_ms}).encode(),
        )
    if reply.get("outcome") not in {"accepted", "absent", "expired"}:
        raise HTTPException(503, "Chat activity storage unavailable")
    # Do not expose whether a session exists to a public caller.
    return Response(status_code=204)
