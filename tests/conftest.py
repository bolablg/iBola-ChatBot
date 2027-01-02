"""Offline test dependencies, installed before application test collection."""

import json
import logging
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


def _unexpected_external_call(*args, **kwargs):
    # pytest.fail is not caught by the graph's broad Exception fallbacks.
    pytest.fail("Unscripted external call: supply an offline fake or MockTransport")


def pytest_configure(config):
    """Keep developer credentials and log files out of collection and tests."""
    for name in list(os.environ):
        if name.startswith(("LLM_", "SEARCH_", "LANGFUSE_", "CACHE_", "ARCHIVE_")):
            os.environ.pop(name)
    os.environ.update(
        GEMINI_API_KEY="offline-test-key",
        GCHAT_WEBHOOK_URL="https://webhook.invalid",
        GCP_PROJECT_ID="test-project",
        GCP_SA_CREDENTIALS_PATH=str(ROOT / "tests/fixtures/no-credentials.json"),
        GOOGLE_APPLICATION_CREDENTIALS=str(ROOT / "tests/fixtures/no-credentials.json"),
        REDIRECT_LOG_SHEET_ID="",
        REDIS_URL="",
        FIRESTORE_HISTORY_ENABLED="false",
        LOG_LEVEL="DEBUG",
        DISABLE_RATE_LIMITING="true",
        LANGFUSE_ENABLED="false",
        ARCHIVE_ENABLED="false",
        ANONYMIZED_TELEMETRY="false",
        ENABLE_CROSS_ENCODER_RERANKER="false",
    )
    stack = ExitStack()
    config.add_cleanup(stack.close)
    stack.enter_context(patch("dotenv.load_dotenv", return_value=False))
    stack.enter_context(
        patch(
            "logging.handlers.RotatingFileHandler", return_value=logging.NullHandler()
        )
    )
    stack.enter_context(patch("socket.socket.connect", _unexpected_external_call))
    stack.enter_context(patch("socket.socket.connect_ex", _unexpected_external_call))
    stack.enter_context(patch("socket.getaddrinfo", _unexpected_external_call))

    test_index = stack.enter_context(
        TemporaryDirectory(prefix="ibola-test-index-", ignore_cleanup_errors=True)
    )
    stack.enter_context(patch("config.DB_PATH", test_index))
    stack.enter_context(patch.dict(os.environ, DB_PATH=test_index))

    from app.settings import AppSettings, get_settings

    stack.enter_context(patch.dict(AppSettings.model_config, env_file=None))
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def offline_dependencies(monkeypatch):
    """Default SDK calls fail loudly; individual tests script their dependencies."""
    import httpx
    from google import genai

    from app.graph import nodes
    from app.settings import get_settings

    real_client = genai.Client

    def offline_client(*args, **kwargs):
        options = kwargs.get("http_options")
        client_args = getattr(options, "client_args", None) or {}
        if isinstance(client_args.get("transport"), httpx.MockTransport):
            # Preserve the real SDK serialization check on its in-memory transport.
            return real_client(*args, **kwargs)
        models = Mock()
        models.generate_content.side_effect = _unexpected_external_call
        models.embed_content.side_effect = _unexpected_external_call
        return SimpleNamespace(models=models)

    monkeypatch.setattr(genai, "Client", offline_client)
    monkeypatch.setattr(nodes, "_llms", {})
    monkeypatch.setattr(nodes, "_hybrid_search", Mock(search=Mock(return_value=[])))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def isolated_routes(monkeypatch):
    """Fresh history and cache boundaries shared by HTTP delivery tests."""
    from app import history_store
    from app.routes import streaming

    monkeypatch.setattr(streaming, "_agentic_service", None)
    monkeypatch.setattr(history_store, "_redis_client", None)
    monkeypatch.setattr(history_store, "_firestore_client", None)
    monkeypatch.setattr(history_store, "_chat_histories", {})
    monkeypatch.setattr(
        streaming.cache_service, "get_cached_response", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(streaming.cache_service, "set_cached_response", AsyncMock())
    monkeypatch.setattr(
        streaming.cache_service, "get_localized_content", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(streaming.cache_service, "set_localized_content", AsyncMock())


@pytest.fixture
def test_client(isolated_routes, monkeypatch):
    monkeypatch.chdir(ROOT)
    from app.main import app

    with TestClient(app) as client:
        yield client


@pytest.fixture
def scripted_sdk(monkeypatch):
    """Install ordered, schema-aware SDK responses and require full consumption."""
    from collections import deque

    from jsonschema import validate

    from app.graph import nodes
    from app.graph.state import CriticReport
    from tests.review_fixtures import (
        in_requested_critic_format,
        scripted_review,
        structured_sdk_response,
    )

    scripts = []

    def install(responses):
        pending = deque(responses)
        calls = []

        def generate_content(**kwargs):
            if not pending:
                pytest.fail("Unexpected extra Gemini call")
            expected, payload = pending[0]
            config = kwargs["config"]
            if isinstance(config, dict):
                actual = str
            elif config.response_json_schema:
                properties = config.response_json_schema.get("properties", {})
                if (
                    not {"is_grounded", "claims", "question_coverage"}
                    <= properties.keys()
                ):
                    pytest.fail("Scripted critic schema mismatch")
                actual = CriticReport
            else:
                actual = config.response_schema
            if actual is not expected:
                pytest.fail(f"Scripted schema mismatch: {actual}, expected {expected}")
            if not isinstance(payload, (Exception, expected)):
                pytest.fail(f"Scripted payload does not match {expected}")
            pending.popleft()
            calls.append(kwargs)
            if isinstance(payload, Exception):
                raise payload
            if expected is str:
                return SimpleNamespace(text=payload)
            if expected is CriticReport:
                # Preserve the explicit test verdict while binding this request's
                # requirement identities and registered limits to the new protocol.
                body = "\n".join(
                    part.text for turn in kwargs["contents"] for part in turn.parts
                )
                payload = scripted_review(
                    is_grounded=payload.is_grounded,
                    addresses_question=payload.addresses_question,
                    is_complete=payload.is_complete,
                    preserves_supported_content=payload.preserves_supported_content,
                    unsupported_claims=payload.issues,
                )([SimpleNamespace(content=body)])
                response = in_requested_critic_format(
                    structured_sdk_response(payload), kwargs
                )
                validate(json.loads(response.text), config.response_json_schema)
                return response
            return structured_sdk_response(payload)

        client = SimpleNamespace(
            models=SimpleNamespace(generate_content=generate_content)
        )
        monkeypatch.setattr("google.genai.Client", lambda **kwargs: client)
        monkeypatch.setattr(nodes, "_llms", {})
        script = SimpleNamespace(calls=calls, pending=pending)
        scripts.append(script)
        return script

    yield install
    for script in scripts:
        assert not script.pending, "Scripted SDK responses were not consumed"


@pytest.fixture
def workflow_record(monkeypatch):
    """A fictional KB record for graph transport tests, not a profile assertion."""
    from langchain_core.documents import Document

    from app.graph import nodes

    question = "What does the test record say?"
    answer = (
        "The test record states that Bolaji built a demonstration tool named Lumen."
    )
    doc = Document(
        page_content=answer,
        metadata={
            "source": "test_record.txt",
            "retrieval_rank": 1,
            "retrieval_score": 0.9,
        },
    )
    search = Mock(search=Mock(return_value=[doc]))
    monkeypatch.setattr(nodes, "_hybrid_search", search)
    return SimpleNamespace(
        question=question, answer=answer, document=doc, search=search
    )


@pytest.fixture
def grounded_workflow(scripted_sdk, workflow_record):
    from app.graph.state import (
        BatchGradeResult,
        CriticReport,
        GeneratedAnswer,
        GuardrailScoring,
    )
    from tests.review_fixtures import critic_report

    script = scripted_sdk(
        [
            (
                GuardrailScoring,
                GuardrailScoring(
                    score=90, category="professional", reasoning="Scripted routing"
                ),
            ),
            (BatchGradeResult, BatchGradeResult(relevant_indices=[0])),
            (
                GeneratedAnswer,
                GeneratedAnswer(answer=workflow_record.answer, confidence=0.9),
            ),
            (CriticReport, critic_report()),
        ]
    )
    return workflow_record, script
