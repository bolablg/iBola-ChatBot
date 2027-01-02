"""Generation-safe Google Cloud Storage session archive writer.

The archive is one JSON object per conversation.  Cloud Run instances keep
their normal in-memory capture, while this writer checkpoints the durable
conversation object directly to GCS.  A generation precondition turns the
read/modify/write operation into a compare-and-swap, so concurrent instances
retry instead of losing events.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import time
from datetime import datetime, timezone

from app.services.session_archive import ArchiveUnavailable

MAX_SESSION_BYTES = 25_000_000
MAX_WRITE_ATTEMPTS = 5


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _build_client(settings):
    """Build a Storage client from the mounted service identity or ADC."""
    try:
        from google.cloud import storage
    except ImportError:
        raise ArchiveUnavailable("gcs_dependency_unavailable") from None

    project = getattr(settings, "project_id", "") or None
    credentials_path = getattr(settings, "credentials_path", "")
    if credentials_path and os.path.isfile(credentials_path):
        try:
            from google.oauth2 import service_account

            credentials = service_account.Credentials.from_service_account_file(
                credentials_path
            )
        except (OSError, ValueError) as exc:
            raise ArchiveUnavailable("gcs_credentials_unavailable") from exc
        return storage.Client(
            project=project or credentials.project_id, credentials=credentials
        )
    return storage.Client(project=project)


def _is_precondition_failure(exc: Exception) -> bool:
    return getattr(exc, "code", None) == 412 or exc.__class__.__name__ in {
        "PreconditionFailed",
    }


class GcsSessionTransport:
    """Transport-compatible writer for the complete-session capture."""

    def __init__(self, settings, conversation: str, *, client=None):
        if not isinstance(conversation, str) or len(conversation) != 64:
            raise ArchiveUnavailable("invalid_conversation_identifier")
        bucket_name = getattr(settings, "bucket", "").strip()
        if not bucket_name:
            raise ArchiveUnavailable("invalid_archive_configuration")
        prefix = getattr(settings, "prefix", "").strip("/") or "sessions"
        self.bucket_name = bucket_name
        self.object_name = f"{prefix}/{conversation}.json"
        self.client = client or _build_client(settings)
        self.bucket = self.client.bucket(bucket_name)
        # SessionCapture serializes events for one request. Reuse the document
        # and generation for that turn, falling back to a fresh read only after
        # another Cloud Run instance wins the compare-and-swap.
        self._cached_document = None
        self._cached_generation = None

    def _read(self):
        blob = self.bucket.blob(self.object_name)
        try:
            blob.reload()
        except Exception as exc:
            if (
                getattr(exc, "code", None) not in {404, None}
                and exc.__class__.__name__ != "NotFound"
            ):
                raise
            if (
                getattr(exc, "code", None) is None
                and exc.__class__.__name__ != "NotFound"
            ):
                # Fake clients and older storage clients may surface a plain
                # FileNotFoundError instead of google.api_core.NotFound.
                if not isinstance(exc, FileNotFoundError):
                    raise
            return {
                "schema_version": 3,
                "conversation_id": self.object_name.rsplit("/", 1)[-1][:-5],
                "revision": 0,
                "status": "active",
                "events": [],
            }, 0
        raw = blob.download_as_bytes()
        try:
            document = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise ArchiveUnavailable("gcs_archive_corrupt") from exc
        if type(document) is not dict or type(document.get("events")) is not list:
            raise ArchiveUnavailable("gcs_archive_corrupt")
        generation = int(blob.generation or 0)
        return document, generation

    def _write(self, document, generation):
        body = json.dumps(
            document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
        if len(body) > MAX_SESSION_BYTES:
            raise ArchiveUnavailable("gcs_archive_size_limit")
        blob = self.bucket.blob(self.object_name)
        blob.upload_from_string(
            body,
            content_type="application/json",
            if_generation_match=generation,
        )
        return getattr(blob, "generation", None)

    def _merge(self, records, *, activity=None):
        for _attempt in range(MAX_WRITE_ATTEMPTS):
            if self._cached_document is None:
                document, generation = self._read()
            else:
                document, generation = (
                    copy.deepcopy(self._cached_document),
                    self._cached_generation,
                )
            changed = False
            existing = {
                item.get("event_id")
                for item in document["events"]
                if type(item) is dict and isinstance(item.get("event_id"), str)
            }
            for record in records:
                event_id = record.get("event_id")
                if event_id not in existing:
                    document["events"].append(record)
                    existing.add(event_id)
                    document["last_activity_at"] = record.get("timestamp", _utc())
                    changed = True
            if activity is not None:
                document["last_activity_at"] = _utc()
                document["idle_deadline_at"] = (
                    datetime.fromtimestamp(time.time() + activity / 1000, timezone.utc)
                    .isoformat()
                    .replace("+00:00", "Z")
                )
                changed = True
            if not changed:
                return document
            document["schema_version"] = 3
            document["revision"] = int(document.get("revision", 0)) + 1
            document["status"] = "active"
            try:
                written_generation = self._write(document, generation)
                if written_generation is None:
                    # The official client populates the generation after an
                    # upload. A custom client that does not cannot safely use
                    # the cache, so the next event performs a fresh read.
                    self._cached_document = None
                    self._cached_generation = None
                else:
                    self._cached_document = document
                    self._cached_generation = int(written_generation)
                return document
            except Exception as exc:
                if (
                    not _is_precondition_failure(exc)
                    or _attempt == MAX_WRITE_ATTEMPTS - 1
                ):
                    raise ArchiveUnavailable("gcs_archive_write_unavailable") from exc
                self._cached_document = None
                self._cached_generation = None
        raise ArchiveUnavailable("gcs_archive_write_unavailable")

    async def event(self, record):
        document = await asyncio.to_thread(self._merge, [record])
        return {
            "outcome": "accepted",
            "digest": hashlib.sha256(
                json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "revision": document["revision"],
        }

    async def touch(self, remaining_ms: int):
        document = await asyncio.to_thread(self._merge, [], activity=remaining_ms)
        return {"outcome": "accepted", "revision": document["revision"]}
