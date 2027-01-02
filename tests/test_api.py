"""HTTP contracts with a real graph, scripted provider, and isolated state."""

from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.integration


def test_health_reports_deterministic_metrics(test_client, monkeypatch):
    import psutil

    cpu = Mock(return_value=12.5)
    monkeypatch.setattr(psutil, "cpu_percent", cpu)
    response = test_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["system"]["cpu_usage"] == "12.5%"
    cpu.assert_called_once_with(interval=1)


def test_welcome_returns_localized_messages(test_client):
    response = test_client.post(
        "/welcome", json={"session_id": "welcome-test", "browser_language": "en-US"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["welcome_messages"]
    assert data["detected_language"] == "en"
    assert data["session_id"] == "welcome-test"


@pytest.mark.parametrize("path", ["/chat", "/ask-agentic", "/ask"])
def test_knowledge_routes_deliver_verified_graph_result(
    test_client, grounded_workflow, path
):
    from app.history_store import get_history

    record, script = grounded_workflow
    response = test_client.post(
        path,
        json={
            "user_input": record.question,
            "session_id": "api-graph",
            "stream": False,
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["answer"] == record.answer
    assert data["agent_type"] == ("simple_rag" if path == "/ask" else "professional")
    assert data["confidence"] == 0.9
    assert data["grounding_checked"] is True
    assert data["evidence"][0]["source"] == record.document.metadata["source"]
    assert data["evidence"][0]["retrieval_score"] == 0.9
    assert len(script.calls) == 4
    assert get_history("api-graph") == [(record.question, record.answer)]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"user_input": " ", "session_id": "valid"},
        {"user_input": "Hello", "session_id": "bad/id"},
        {"user_input": "x" * 1001, "session_id": "valid"},
    ],
)
def test_invalid_chat_is_rejected_before_graph_execution(test_client, payload):
    response = test_client.post("/chat", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"]


@pytest.mark.parametrize(
    "origin,allowed",
    [("https://www.bolablg.com", True), ("https://example.invalid", False)],
)
def test_cors_preflight_obeys_origin_boundary(test_client, origin, allowed):
    response = test_client.options(
        "/chat", headers={"Origin": origin, "Access-Control-Request-Method": "POST"}
    )
    assert response.status_code == (200 if allowed else 400)
    assert response.headers.get("access-control-allow-origin") == (
        origin if allowed else None
    )


@pytest.mark.parametrize(
    "path,key",
    [("/cache/stats", "cache_stats"), ("/rate-limit/stats", "rate_limit_stats")],
)
def test_monitoring_stats_contract(test_client, path, key):
    response = test_client.get(path)
    assert response.status_code == 200
    assert isinstance(response.json()[key], dict)
    assert response.json()["timestamp"]


def test_rate_limit_returns_429_and_retry_header(test_client, monkeypatch):
    from app import main
    from app.services.rate_limiting import RateLimiter

    monkeypatch.setenv("DISABLE_RATE_LIMITING", "false")
    limiter = RateLimiter()
    limiter.endpoint_limits["/chat"]["per_minute"] = 1
    monkeypatch.setattr(main, "rate_limiter", limiter)
    # Validation still consumes the first admitted request, without invoking a graph.
    assert test_client.post("/chat", json={}).status_code == 422
    response = test_client.post("/chat", json={})
    assert response.status_code == 429
    assert 1 <= int(response.headers["retry-after"]) <= 60
    assert response.json()["error"] == "Rate limit exceeded"
