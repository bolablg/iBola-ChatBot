"""Security exceptions must expire and stay within their reviewed package scope."""

import hashlib
import json
import os
import subprocess
from datetime import date
from pathlib import Path

import pytest

from scripts.check_security_exceptions import MARKER, validate_exceptions


@pytest.fixture
def exception_project(tmp_path):
    entry = {
        "id": "CVE-2026-81726",
        "package": "nltk",
        "version": "3.10.3",
        "reviewed_on": "2026-10-18",
        "expires_on": "2026-11-17",
        "affected_api": "Model file APIs",
        "app_usage": "Development dependency only",
        "reason": "No production model-file API calls",
        "advisory": "https://github.com/advisories/GHSA-8mgp-746c-j5xp",
    }
    (tmp_path / ".security-allowlist").write_text(f"{MARKER}\n{entry['id']}\n")
    (tmp_path / "requirements-dev.lock").write_text("nltk==3.10.3\n")
    (tmp_path / "requirements.lock").write_text("")

    def write_entry(**changes):
        updated = dict(entry, **changes)
        (tmp_path / ".security-exceptions.json").write_text(json.dumps([updated]))

    write_entry()
    return tmp_path, write_entry


def test_exception_is_valid_before_expiry(exception_project):
    root, _ = exception_project
    assert validate_exceptions(root, date(2026, 11, 16)) == 1


@pytest.mark.parametrize("today", [date(2026, 11, 17), date(2026, 11, 18)])
def test_exception_fails_on_and_after_expiry(exception_project, today):
    root, _ = exception_project
    with pytest.raises(ValueError, match="expired"):
        validate_exceptions(root, today)


@pytest.mark.parametrize(
    "changes",
    [
        {"reason": ""},
        {"expires_on": "not-a-date"},
        {"expires_on": "2026-11-18"},
        {"reviewed_on": "2026-10-19"},
    ],
)
def test_incomplete_or_invalid_review_is_rejected(exception_project, changes):
    root, write_entry = exception_project
    write_entry(**changes)
    with pytest.raises(ValueError):
        validate_exceptions(root, date(2026, 10, 18))


def test_allowlist_entry_without_metadata_is_rejected(exception_project):
    root, _ = exception_project
    with (root / ".security-allowlist").open("a") as stream:
        stream.write("CVE-2026-45830\n")
    with pytest.raises(ValueError, match="match exactly"):
        validate_exceptions(root, date(2026, 10, 18))


def test_upgraded_dependency_requires_scope_review(exception_project):
    root, _ = exception_project
    (root / "requirements-dev.lock").write_text("nltk==3.10.4\n")
    with pytest.raises(ValueError, match="version changed"):
        validate_exceptions(root, date(2026, 10, 18))


def test_nltk_cannot_silently_enter_runtime(exception_project):
    root, _ = exception_project
    (root / "requirements.lock").write_text("nltk==3.10.3\n")
    with pytest.raises(ValueError, match="runtime scope changed"):
        validate_exceptions(root, date(2026, 10, 18))


def test_chroma_runtime_pin_must_match_reviewed_version(exception_project):
    root, write_entry = exception_project
    write_entry(package="chromadb", version="1.5.9")
    (root / "requirements-dev.lock").write_text("chromadb==1.5.9\n")
    (root / "requirements.lock").write_text("chromadb==1.5.9\n")
    assert validate_exceptions(root, date(2026, 10, 18)) == 1

    (root / "requirements.lock").write_text("chromadb==1.5.10\n")
    with pytest.raises(ValueError, match="Chroma runtime version changed"):
        validate_exceptions(root, date(2026, 10, 18))


@pytest.fixture
def blocked_native_orjson(monkeypatch):
    import orjson
    from langsmith._internal import _orjson

    def unexpected(*args, **kwargs):
        pytest.fail("Native orjson operation outside the reviewed application scope")

    for module in (orjson, _orjson):
        monkeypatch.setattr(module, "loads", unexpected)
        monkeypatch.setattr(module, "dumps", unexpected)


def test_application_chroma_connection_stays_embedded(
    tmp_path, monkeypatch, blocked_native_orjson
):
    from unittest.mock import Mock

    from langchain_chroma import Chroma

    from app.services import advanced_rag

    embeddings = Mock()
    monkeypatch.setattr(advanced_rag, "Chroma", Chroma)
    monkeypatch.setattr(advanced_rag, "validate_embedding_contract", lambda _: None)
    monkeypatch.setattr(advanced_rag, "get_embeddings", lambda: embeddings)
    service = advanced_rag.HybridSearchService.__new__(advanced_rag.HybridSearchService)
    service.vectorstore_path = str(tmp_path / "chroma")

    assert service._connect_vectorstore()
    settings = service.vectorstore._client.get_settings()
    assert settings.is_persistent
    assert settings.chroma_server_host is None
    assert settings.chroma_api_impl in {
        "chromadb.api.rust.RustBindingsAPI",
        "chromadb.api.segment.SegmentAPI",
    }
    assert service.vectorstore.embeddings is embeddings
    embeddings.embed_documents.assert_not_called()
    embeddings.embed_query.assert_not_called()


@pytest.mark.parametrize("knowledge", [False, True])
def test_local_graph_invocation_avoids_native_orjson(
    monkeypatch, blocked_native_orjson, knowledge
):
    from langgraph.graph.state import CompiledStateGraph

    from app.graph import workflow
    from app.graph.state import RoutingDestination
    from app.services.serialization_policy import validate_serialization_policy

    validate_serialization_policy()
    destination = (
        RoutingDestination.RETRIEVE if knowledge else RoutingDestination.OUT_OF_SCOPE
    )
    monkeypatch.setattr(
        workflow, "guardrail_node", lambda _: {"routing_destination": destination}
    )
    monkeypatch.setattr(workflow, "condense_query_node", lambda _: {})
    monkeypatch.setattr(workflow, "retrieve_node", lambda _: {})
    monkeypatch.setattr(
        workflow, "grade_documents_node", lambda _: {"graded_documents": ["synthetic"]}
    )
    monkeypatch.setattr(workflow, "generate_node", lambda _: {"answer": "synthetic"})
    monkeypatch.setattr(
        workflow, "verify_grounding_node", lambda _: {"grounding_checked": True}
    )
    monkeypatch.setattr(
        workflow, "out_of_scope_node", lambda _: {"answer": "synthetic"}
    )
    graph = workflow.create_rag_workflow()
    assert isinstance(graph, CompiledStateGraph)
    result = graph.invoke({"user_input": "synthetic", "user_language": "en"})
    assert result["answer"] == "synthetic"
    if knowledge:
        assert result["grounding_checked"] is True


@pytest.mark.parametrize(
    "variable",
    [
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
    ],
)
def test_application_settings_reject_unreviewed_tracing(variable, monkeypatch):
    from app.settings import get_settings

    monkeypatch.setenv(variable, "true")
    get_settings.cache_clear()
    with pytest.raises(ValueError, match="serialization security review"):
        get_settings()


@pytest.mark.parametrize(
    "variable",
    [
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
    ],
)
def test_dotenv_cannot_activate_unreviewed_tracing(variable, tmp_path, monkeypatch):
    from app.settings import AppSettings

    for name in (
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text(f"{variable}=true\n")
    with pytest.raises(ValueError, match="serialization security review"):
        AppSettings(_env_file=dotenv)


@pytest.mark.parametrize("path", ["/chat", "/ask-agentic", "/ask"])
def test_real_knowledge_routes_avoid_native_orjson(
    test_client, grounded_workflow, blocked_native_orjson, path
):
    record, script = grounded_workflow
    response = test_client.post(
        path,
        json={
            "user_input": record.question,
            "session_id": "json-policy",
            "stream": False,
        },
    )
    assert response.status_code == 200
    result = response.json()
    assert result["answer"] == record.answer
    assert result["grounding_checked"] is True
    assert result["evidence"]
    assert len(script.calls) == 4


def test_serialization_policy_allows_explicit_disable_and_langfuse():
    from app.services.serialization_policy import validate_serialization_policy

    validate_serialization_policy(
        {
            "LANGSMITH_TRACING": "false",
            "LANGCHAIN_TRACING": "0",
            "LANGCHAIN_TRACING_V2": "off",
            "LANGFUSE_ENABLED": "true",
        }
    )


def test_orjson_scope_tracks_dependency_and_runtime_pins(exception_project):
    root, write_entry = exception_project
    scope = {
        "chromadb": "1.5.9",
        "langgraph": "1.2.11",
        "langgraph-sdk": "0.4.8",
        "langsmith": "0.11.1",
    }
    pins = "orjson==3.12.0\n" + "".join(f"{p}=={v}\n" for p, v in scope.items())
    write_entry(
        package="orjson",
        version="3.12.0",
        scope_versions=scope,
        runtime_lock_sha256=hashlib.sha256(pins.encode()).hexdigest(),
    )
    (root / "requirements-dev.lock").write_text(pins)
    (root / "requirements.lock").write_text(pins)
    assert validate_exceptions(root, date(2026, 10, 18)) == 1

    (root / "requirements.lock").write_text(pins.replace("0.11.1", "0.12.0"))
    with pytest.raises(ValueError, match="reachability scope changed"):
        validate_exceptions(root, date(2026, 10, 18))

    (root / "requirements.lock").write_text(pins.replace("3.12.0", "3.13.0"))
    with pytest.raises(ValueError, match="orjson runtime version changed"):
        validate_exceptions(root, date(2026, 10, 18))

    (root / "requirements.lock").write_text(pins + "httpx==0.28.1\n")
    with pytest.raises(ValueError, match="reviewed runtime lock changed"):
        validate_exceptions(root, date(2026, 10, 18))

    (root / "requirements.lock").write_text(pins)
    write_entry(package="orjson", version="3.12.0")
    with pytest.raises(ValueError, match="incomplete dependency reachability scope"):
        validate_exceptions(root, date(2026, 10, 18))


def test_installed_version_must_match_reviewed_version(exception_project, monkeypatch):
    root, _ = exception_project
    monkeypatch.setattr("scripts.check_security_exceptions.version", lambda _: "3.10.4")
    with pytest.raises(ValueError, match="installed package version changed"):
        validate_exceptions(root, date(2026, 10, 18), verify_installed=True)


@pytest.mark.parametrize("failed_tool", ["pip-audit", "bandit"])
def test_security_scan_failure_stops_local_ci(tmp_path, failed_tool):
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ["python", "pip-audit", "bandit"]:
        stub = tools / name
        # Scope validation is covered above; isolate scanner exit propagation.
        stub.write_text(f"#!/bin/sh\nexit {42 if name == failed_tool else 0}\n")
        stub.chmod(0o755)
    script = Path(__file__).resolve().parents[1] / "scripts" / "security.sh"
    result = subprocess.run(
        ["bash", str(script)],
        cwd=tmp_path,
        env={**os.environ, "PATH": str(tools) + os.pathsep + os.defpath},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 42
    assert "Security scan complete." not in result.stdout
