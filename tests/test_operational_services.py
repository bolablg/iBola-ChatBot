"""Operational boundaries with fake time, storage clients, and HTTP transport."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests


@pytest.fixture
def limiter(monkeypatch):
    from app.services import rate_limiting

    monkeypatch.setenv("DISABLE_RATE_LIMITING", "false")
    clock = SimpleNamespace(now=10000.0)
    monkeypatch.setattr(rate_limiting.time, "time", lambda: clock.now)
    return rate_limiting.RateLimiter(), clock


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind,elapsed",
    [
        ("endpoint_minute", 60),
        ("endpoint_hour", 3600),
        ("global_minute", 60),
        ("global_hour", 3600),
        ("burst", 10),
    ],
)
async def test_rate_windows_enforce_then_expire(limiter, kind, elapsed):
    service, clock = limiter
    # Keep the other limits high so each case exercises exactly one policy.
    service.endpoint_limits["/chat"] = {"per_minute": 100, "per_hour": 100}
    service.global_limits = {
        "requests_per_minute": 100,
        "requests_per_hour": 100,
        "burst_limit": 100,
    }
    if kind.startswith("endpoint"):
        service.endpoint_limits["/chat"][
            "per_hour" if kind.endswith("hour") else "per_minute"
        ] = 2
    else:
        key = {
            "global_minute": "requests_per_minute",
            "global_hour": "requests_per_hour",
            "burst": "burst_limit",
        }[kind]
        service.global_limits[key] = 2
    assert (await service.check_rate_limit("visitor", "/chat"))[0]
    assert (await service.check_rate_limit("visitor", "/chat"))[0]
    counts = {key: len(window) for key, window in service.request_windows.items()}
    allowed, info = await service.check_rate_limit("visitor", "/chat")
    assert counts == {
        key: len(window) for key, window in service.request_windows.items()
    }
    assert not allowed
    assert info["limit"] == 2
    assert info["reason"] == (
        "endpoint_limit_exceeded"
        if kind.startswith("endpoint")
        else "global_limit_exceeded"
    )
    assert info["retry_after"] > 0
    # A different client gets its own limits, even when one visitor is capped.
    assert (await service.check_rate_limit("other", "/chat"))[0]
    if kind.endswith("hour"):
        clock.now += 61
        assert not (await service.check_rate_limit("visitor", "/chat"))[0]
        clock.now += elapsed - 61
    else:
        clock.now += elapsed
    assert (await service.check_rate_limit("visitor", "/chat"))[0]


@pytest.mark.asyncio
async def test_global_rate_limit_combines_endpoints(limiter):
    service, _ = limiter
    service.global_limits["requests_per_minute"] = 2
    assert (await service.check_rate_limit("visitor", "/chat"))[0]
    assert (await service.check_rate_limit("visitor", "/welcome"))[0]
    allowed, info = await service.check_rate_limit("visitor", "/session")
    assert not allowed and info["reason"] == "global_limit_exceeded"


@pytest.mark.asyncio
async def test_block_expiry_and_explicit_reset(limiter):
    service, clock = limiter
    service._block_client("visitor", duration_seconds=30)
    allowed, info = await service.check_rate_limit("visitor", "/chat")
    assert not allowed and info["blocked"]
    clock.now += 29.5
    allowed, info = await service.check_rate_limit("visitor", "/chat")
    assert not allowed and info["retry_after"] == 1
    clock.now += 0.5
    assert (await service.check_rate_limit("visitor", "/chat"))[0]
    assert "visitor" not in service.blocked_clients
    service.reset_client("visitor")
    assert (
        service.get_client_stats("visitor")["endpoints"]["/chat"]["current_requests"]
        == 0
    )


@pytest.fixture
def history(monkeypatch):
    from app import history_store

    monkeypatch.setattr(history_store, "_redis_client", None)
    monkeypatch.setattr(history_store, "_firestore_client", None)
    monkeypatch.setattr(history_store, "_chat_histories", {})
    return history_store


def test_redis_history_serialization_and_backend_priority(history, monkeypatch):
    redis, firestore = Mock(), Mock()
    redis.lrange.return_value = [json.dumps(["question", "answer"])]
    monkeypatch.setattr(history, "_redis_client", redis)
    monkeypatch.setattr(history, "_firestore_client", firestore)
    history.append_history("session", ("question", "answer"))
    assert history.get_history("session") == [["question", "answer"]]
    redis.rpush.assert_called_once_with(
        "history:session", json.dumps(["question", "answer"])
    )
    redis.lrange.assert_called_once_with("history:session", 0, -1)
    firestore.collection.assert_not_called()


@pytest.mark.parametrize("exists", [True, False])
def test_firestore_history_reads_and_writes(history, monkeypatch, exists):
    firestore = Mock()
    doc = firestore.collection.return_value.document.return_value
    doc.get.return_value = Mock(exists=exists)
    doc.get.return_value.to_dict.return_value = {
        "pairs": [{"user": "question", "bot": "answer"}]
    }
    monkeypatch.setattr(history, "_firestore_client", firestore)
    assert history.get_history("session") == (
        [("question", "answer")] if exists else []
    )
    history.append_history("session", ("next", "reply"))
    payload = doc.set.call_args.args[0]
    assert payload["pairs"].values == [{"user": "next", "bot": "reply"}]
    assert doc.set.call_args.kwargs == {"merge": True}
    assert history._chat_histories == {}


def test_firestore_failure_falls_back_to_memory_and_preserves_retryable_turns(
    history, monkeypatch
):
    firestore = Mock()
    doc = firestore.collection.return_value.document.return_value
    doc.set.side_effect = RuntimeError("offline write failure")
    doc.get.side_effect = RuntimeError("offline read failure")
    monkeypatch.setattr(history, "_firestore_client", firestore)
    history.record_chat_turn("session", "question", {"answer": "answer"})
    history.record_chat_turn(
        "session", "retry", {"answer": "unavailable", "_retryable": True}
    )
    assert history.get_history("session") == [("question", "answer")]
    assert history.get_history("other") == []


@pytest.mark.parametrize(
    "browser,message,expected",
    [
        ("en-US", None, "en"),
        ("fr-FR", None, "fr"),
        ("xx", None, "en"),
        (None, "Je cherche ses compétences.", "fr"),
        (None, "Hello, what is his experience?", "en"),
        (None, "", "en"),
    ],
)
def test_language_selection_handles_locales_and_empty_inputs(
    browser, message, expected
):
    from app.services.language_detection import LanguageDetection

    assert LanguageDetection().detect_language(browser, message) == expected


@pytest.mark.parametrize("outcome", [200, 403, "timeout"])
def test_contact_alert_delivery_reports_transport_outcome(monkeypatch, outcome):
    from app.services.google_chat_alert import GoogleChatAlert

    alert = GoogleChatAlert()
    alert.webhook_url = "https://webhook.invalid"
    post = Mock(return_value=Mock(status_code=outcome))
    if outcome == "timeout":
        post.side_effect = requests.Timeout("offline timeout")
    monkeypatch.setattr("app.services.google_chat_alert.requests.post", post)
    history = [(f"question-{i}", f"answer-{i}") for i in range(6)]
    assert alert.send_contact_alert("email", "session", history) is (outcome == 200)
    payload = json.dumps(post.call_args.kwargs["json"])
    assert "question-0" not in payload
    assert "question-5" in payload
    assert post.call_args.kwargs["timeout"] == 10
    post.assert_called_once()


def test_contact_alert_without_configuration_never_sends(monkeypatch):
    from app.services.google_chat_alert import GoogleChatAlert

    alert = GoogleChatAlert()
    alert.webhook_url = None
    post = Mock()
    monkeypatch.setattr("app.services.google_chat_alert.requests.post", post)
    assert alert.send_contact_alert("email", "session", []) is False
    post.assert_not_called()


def test_unscripted_embedding_cannot_reach_provider():
    from utils.embedder import SyncGeminiEmbeddings

    with pytest.raises(pytest.fail.Exception, match="Unscripted external call"):
        SyncGeminiEmbeddings(api_key="offline-test").embed_query("test")


def test_network_guard_rejects_unmocked_transport_before_dns():
    import socket

    with pytest.raises(pytest.fail.Exception, match="Unscripted external call"):
        socket.create_connection(("example.invalid", 443))


def test_empty_initialized_cache_reports_active():
    from app.services.cache_service import CacheService

    service = CacheService()
    assert service.get_cache_stats()["status"] == "active"
    assert service.response_cache is not None
    assert len(service.response_cache) == 0


@pytest.mark.asyncio
async def test_configured_limits_above_old_storage_cap_remain_enforceable(limiter):
    service, _ = limiter
    service.endpoint_limits["/chat"] = {"per_minute": 2000, "per_hour": 1001}
    service.global_limits = {
        "requests_per_minute": 2000,
        "requests_per_hour": 2000,
        "burst_limit": 2000,
    }
    for _ in range(1001):
        assert (await service.check_rate_limit("visitor", "/chat"))[0]
    allowed, info = await service.check_rate_limit("visitor", "/chat")
    assert not allowed
    assert info["limit"] == 1001


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint_hour", [True, False])
async def test_retry_delay_covers_fractional_and_overlapping_windows(
    limiter, endpoint_hour
):
    service, clock = limiter
    service.endpoint_limits["/chat"] = {
        "per_minute": 20,
        "per_hour": 2 if endpoint_hour else 20,
    }
    service.global_limits = {
        "requests_per_minute": 2,
        "requests_per_hour": 20,
        "burst_limit": 2,
    }
    assert (await service.check_rate_limit("visitor", "/chat"))[0]
    assert (await service.check_rate_limit("visitor", "/chat"))[0]
    clock.now += 0.1
    allowed, info = await service.check_rate_limit("visitor", "/chat")
    assert not allowed
    assert info["retry_after"] == (3600 if endpoint_hour else 60)
    clock.now += info["retry_after"]
    assert (await service.check_rate_limit("visitor", "/chat"))[0]
