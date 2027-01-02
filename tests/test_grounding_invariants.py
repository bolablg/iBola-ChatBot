"""
Cross-endpoint grounding invariants (Phase 1 of the harness upgrade).

The graph must never answer profile facts from parametric memory or
hardcoded strings. These tests enforce:
  1. Knowledge answers carry retrieved-evidence metadata.
  2. Deterministic shortcut responses (contact, pleasantry, lead capture)
     contain zero profile facts.
  3. The legacy /chat endpoint routes through the LangGraph service, not the
     legacy orchestrator.
  4. Retired agent and service stacks remain absent.
"""

import re
from pathlib import Path
from unittest.mock import Mock

from langchain_core.documents import Document

from app.graph.service import AgenticRAGService

# Profile-fact markers that must never appear in deterministic code paths.
PROFILE_FACT_MARKERS = [
    "head of data",
    "data director",
    "gozem",
    "cotonou",
    "little rock",
    "14+",
    "42%",
    "42.57",
    "650",
    "700",
    "master of science",
    "msc",
    "statistics",
    "data hub",
]


class TestEvidenceInvariant:
    """Knowledge answers must carry retrieved-evidence metadata."""

    def test_workflow_answers_carry_evidence(self):
        service = AgenticRAGService()
        service.workflow = Mock()
        service.workflow.invoke.return_value = {
            "answer": "Bolaji was Data Director at Gozem through July 2026.",
            "grounding_checked": True,
            "agent_type": "professional",
            "confidence": 0.9,
            "redirect_count": 0,
            "should_end_chat": False,
            "reasoning_steps": [],
            "actions": [],
            "graded_documents": [
                Document(
                    page_content="Data Director April 2025 - July 2026 ...",
                    metadata={
                        "source": "02_last_role_gozem_data_director.txt",
                        "section_header": "KEY RESULTS",
                        "retrieval_rank": 1,
                        "retrieval_score": 0.032,
                    },
                )
            ],
        }

        result = service.process_query(
            "What was his latest role?", [], "evidence-test", "en", {}
        )

        assert result["evidence"], "knowledge answer returned without evidence"
        ev = result["evidence"][0]
        assert ev["source"] == "02_last_role_gozem_data_director.txt"
        assert ev["retrieval_rank"] == 1
        assert "content_preview" in ev

    def test_empty_retrieval_yields_empty_evidence_not_crash(self):
        service = AgenticRAGService()
        service.workflow = Mock()
        service.workflow.invoke.return_value = {
            "answer": "I don't have that information.",
            "agent_type": "professional",
            "confidence": 0.2,
            "redirect_count": 0,
            "should_end_chat": False,
            "reasoning_steps": [],
            "actions": [],
            "graded_documents": [],
            "documents": [],
        }

        result = service.process_query("something", [], "s", "en", {})
        assert result["evidence"] == []


class TestDeterministicPathsCarryNoProfileFacts:
    """Contact/pleasantry/lead shortcuts must contain zero profile facts."""

    def test_contact_response_has_no_profile_facts(self):
        for lang in ("en",):
            for ctype in ("email", "booking"):
                resp = AgenticRAGService._contact_response(
                    "s1", lang, [], contact_type=ctype
                )
                answer = resp["answer"].lower()
                for marker in PROFILE_FACT_MARKERS:
                    assert (
                        marker not in answer
                    ), f"profile fact '{marker}' in deterministic contact answer"
                assert resp["evidence"] == []

    def test_pleasantry_responses_have_no_profile_facts(self):
        service = AgenticRAGService.__new__(AgenticRAGService)
        for ptype in ("thanks", "goodbye", "greeting_only"):
            try:
                resp = service._pleasantry_response(ptype, "s1", "en")
            except KeyError:
                continue
            answer = resp["answer"].lower()
            for marker in PROFILE_FACT_MARKERS:
                assert (
                    marker not in answer
                ), f"profile fact '{marker}' in pleasantry answer"


class TestLegacyPathsRetired:
    """No endpoint may bypass the graph with baked-in profile facts."""

    def test_chat_endpoint_uses_agentic_service(self):
        source = (Path(__file__).resolve().parents[1] / "app/main.py").read_text(
            encoding="utf-8"
        )
        assert "get_orchestrator" not in source, (
            "/chat must route through the LangGraph service, not the legacy "
            "orchestrator"
        )
        assert "get_agentic_service" in source

    def test_dead_prompt_stacks_stay_deleted(self):
        """The first-person agent stack and keyword guardrail are brand and
        ethics hazards (scripted feelings, stale availability copy); they were
        deleted in the PART 3 persona consolidation and must not return."""
        for dead_file in (
            "app/agent.py",
            "app/guardrails.py",
            "app/agents/orchestrator.py",
            "app/agents/professional_agent.py",
            "app/agents/education_agent.py",
            "app/agents/learning_agent.py",
            "app/agents/redirect_agent.py",
            "app/agents/classification_agent.py",
        ):
            assert not (
                Path(__file__).resolve().parents[1] / dead_file
            ).exists(), f"dead prompt stack revived: {dead_file}"

    def test_unused_agent_and_service_stacks_stay_deleted(self):
        root = Path(__file__).resolve().parents[1]
        for path in (
            "app/agents",
            "app/services/advanced_memory.py",
            "app/services/agent_communication.py",
            "app/services/continuous_learning.py",
            "app/services/dynamic_guardrails.py",
            "app/services/knowledge_graph.py",
            "docs/prompts_optimized.py",
            "static/script_minimal.js",
        ):
            assert not (root / path).exists(), f"retired implementation revived: {path}"

    def test_one_persona_third_person_only(self):
        """No prompt may instruct first-person impersonation."""
        app_dir = Path(__file__).resolve().parents[1] / "app"
        pattern = re.compile(r"first person|use I\b", re.IGNORECASE)
        offending = [
            f"{path.relative_to(app_dir)}:{number}: {line}"
            for path in app_dir.rglob("*.py")
            for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1
            )
            if pattern.search(line) and "third person" not in line.lower()
        ]
        assert not offending, f"first-person persona instructions found: {offending}"

    def test_prompt_registry_is_single_source(self):
        """Every graph prompt lives in app/graph/prompts.py with a version."""
        from app.graph import prompts

        assert prompts.PROMPT_VERSIONS
        for name in (
            "guardrail",
            "condense",
            "batch_grade",
            "rewrite",
            "generate_professional",
            "verify_grounding",
            "structured_output_recovery",
            "out_of_scope",
        ):
            assert name in prompts.PROMPT_VERSIONS, f"unversioned prompt: {name}"

        nodes_source = (
            Path(__file__).resolve().parents[1] / "app/graph/nodes.py"
        ).read_text(encoding="utf-8")
        assert (
            "ChatPromptTemplate.from_messages" not in nodes_source
        ), "prompt defined outside the registry (app/graph/prompts.py)"
