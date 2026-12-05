import json
from types import SimpleNamespace

import pytest

from app.services.gcs_session_archive import GcsSessionTransport


class _NotFound(FileNotFoundError):
    code = 404


class _PreconditionFailed(RuntimeError):
    code = 412


class FakeBlob:
    def __init__(self, bucket, name):
        self.bucket, self.name, self.generation = bucket, name, None

    def reload(self):
        self.bucket.reloads += 1
        if self.name not in self.bucket.objects:
            raise _NotFound()
        self.generation = self.bucket.objects[self.name][0]

    def download_as_bytes(self):
        return self.bucket.objects[self.name][1]

    def upload_from_string(self, body, *, content_type, if_generation_match):
        current = self.bucket.objects.get(self.name)
        current_generation = current[0] if current else 0
        if current_generation != if_generation_match:
            raise _PreconditionFailed()
        self.bucket.next_generation += 1
        self.bucket.objects[self.name] = (self.bucket.next_generation, body)
        self.generation = self.bucket.next_generation


class FakeBucket:
    def __init__(self):
        self.objects = {}
        self.next_generation = 0
        self.reloads = 0

    def blob(self, name):
        return FakeBlob(self, name)


class FakeClient:
    def __init__(self, bucket):
        self._bucket = bucket

    def bucket(self, name):
        assert name == "ibola-state"
        return self._bucket


def _settings():
    return SimpleNamespace(
        bucket="ibola-state",
        prefix="ibola/archives/v3/sessions",
        project_id="test-project",
        credentials_path="",
    )


@pytest.mark.asyncio
async def test_gcs_transport_keeps_one_generation_checked_session_object():
    bucket = FakeBucket()
    transport = GcsSessionTransport(_settings(), "a" * 64, client=FakeClient(bucket))
    first = {
        "event_id": "1",
        "conversation_id": "a" * 64,
        "timestamp": "2026-12-05T17:00:00Z",
        "kind": "request",
        "payload": {"question": "hello"},
    }
    second = {**first, "event_id": "2", "kind": "result", "payload": {"answer": "hi"}}
    await transport.event(first)
    await transport.event(second)
    assert len(bucket.objects) == 1
    assert bucket.reloads == 1
    document = json.loads(next(iter(bucket.objects.values()))[1])
    assert document["schema_version"] == 3
    assert document["revision"] == 2
    assert [event["event_id"] for event in document["events"]] == ["1", "2"]


@pytest.mark.asyncio
async def test_gcs_transport_deduplicates_replayed_event_and_records_activity():
    bucket = FakeBucket()
    transport = GcsSessionTransport(_settings(), "b" * 64, client=FakeClient(bucket))
    event = {
        "event_id": "same",
        "conversation_id": "b" * 64,
        "timestamp": "2026-12-05T17:00:00Z",
        "kind": "request",
        "payload": {},
    }
    await transport.event(event)
    await transport.event(event)
    await transport.touch(300_000)
    document = json.loads(next(iter(bucket.objects.values()))[1])
    assert len(document["events"]) == 1
    assert document["revision"] == 2
    assert document["idle_deadline_at"].endswith("Z")
