"""Repeated rendering must not add a second copy of server-owned content."""

from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from app.graph.answer_agents import render_unknown_details
from app.graph.nodes import _sanitize_answer, verify_grounding_node
from app.graph.prompts import DOCUMENTATION_LIMIT_TEMPLATES
from app.graph.state import GeneratedAnswer
from tests.review_fixtures import critic_report, reviewed_answer


@pytest.mark.parametrize("language", ["English", "French"])
def test_uncertainty_rendering_is_idempotent(language):
    once, limits = render_unknown_details(
        "A supported answer.", ["authority"], language
    )
    twice, repeated_limits = render_unknown_details(once, ["authority"], language)
    assert twice == once
    assert repeated_limits == limits


@pytest.mark.parametrize("revised", [False, True])
def test_existing_uncertainty_is_rendered_once_before_exact_text_review(revised):
    candidate, _ = render_unknown_details(
        "Bolaji worked with HR.", ["authority"], "English"
    )
    report = critic_report(checked_limits=[("authority", 1)])
    # Current production binds the review claim to the full registered limit.
    report.claims[-1] = report.claims[-1].model_copy(
        update={"claim": DOCUMENTATION_LIMIT_TEMPLATES["en"].format(detail="authority")}
    )
    responses = (
        [
            report.model_copy(update={"is_grounded": False}),
            GeneratedAnswer(answer=candidate, unknown_requirement_refs=[2]),
            report,
        ]
        if revised
        else [report]
    )
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = responses
    state = {
        "answer": candidate,
        "unknown_details": ("authority",),
        "query": "What authority did Bolaji hold?",
        "context_documents": [Document(page_content="Bolaji worked with HR.")],
        "agent_type": "professional",
    }
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(state)
    assert result["grounding_checked"] is True
    assert result.get("answer", candidate) == candidate
    assert reviewed_answer(invoke.call_args.args[0][-1].content) == candidate


def test_answer_cleanup_preserves_paragraphs_and_list_boundaries():
    answer = "Bolaji builds pipelines.\n\n- Batch workloads\n- Streaming workloads"
    assert _sanitize_answer(answer) == answer
