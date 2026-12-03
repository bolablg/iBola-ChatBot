"""The current request and earlier reference context have separate model inputs."""

import copy
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from app.graph.nodes import generate_node, verify_grounding_node
from app.graph.prompts import (
    GENERATE_PROMPT,
    REPAIR_GROUNDING_PROMPT,
    VERIFY_GROUNDING_PROMPT,
)
from app.graph.state import GeneratedAnswer
from app.services.evidence_policy import (
    constraint_failures,
    prepare_evidence,
    preserve_requested_evidence,
)
from tests.prompt_fields import prompt_field
from tests.review_fixtures import review_sequence, scripted_review

CAPTURE = json.loads(
    (Path(__file__).parent / "fixtures/local_1_2_11_current_question.json").read_text()
)
LIMITS = {
    "self_service_measurement_period_unknown",
    "self_service_comparison_method_unknown",
}


def evidence(row):
    return prepare_evidence(
        [
            Document(
                page_content=e["content_preview"],
                metadata={**e, "section_header": e["section"]},
            )
            for e in row["evidence"]
        ],
        row.get("question", ""),
    )


def test_actual_powerbi_question_is_not_combined_with_old_efficiency_question():
    row = CAPTURE["powerbi"]
    state = {
        "original_query": row["question"],
        "query": "Synthetic search rewrite",
        "chat_history": CAPTURE["history"],
        "graded_documents": evidence(row),
        "agent_type": "professional",
        "user_language": "en",
    }
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = GeneratedAnswer(
        answer="Power BI and DAX production use is not documented."
    )
    prompt = Mock(wraps=GENERATE_PROMPT)
    with (
        patch("app.graph.nodes._get_hybrid_search", return_value=Mock(documents=[])),
        patch("app.graph.nodes._get_llm", return_value=llm),
        patch("app.graph.nodes.GENERATE_PROMPT", prompt),
    ):
        generate_node(state)
    args = prompt.format_messages.call_args.kwargs
    assert prompt.format_messages.call_count == 1
    data = json.loads(args["query"])
    assert data["latest_request"] == row["question"]
    assert data["conversation_coverage"] == []
    assert CAPTURE["history"][-1][0] not in args["query"]
    assert CAPTURE["history"][-1][0] not in args["chat_history"]


@pytest.mark.parametrize("path", ["correction", "repair", "second_correction"])
def test_other_services_reference_context_reaches_every_verifier_and_repair_path(path):
    question = "What other languages?"
    history = [
        ("Excluded old turn", "Excluded coverage"),
        ("Earlier languages", "Older covered Go."),
        ("Another turn", "Another response"),
        ("Another turn2", "Another response2"),
        ("Another turn3", "Another response3"),
        ("Which languages does he use?", "x" * 450 + " Already covered SQL."),
    ]
    corrected = (
        "Bolaji has Python experience."
        if path == "second_correction"
        else "Bolaji uses Python."
    )
    llm = Mock()
    llm.with_structured_output.return_value.invoke.side_effect = review_sequence(
        [
            scripted_review(is_grounded=False),
            GeneratedAnswer(answer=corrected),
            scripted_review(is_grounded=True),
        ]
    )
    verify_prompt, repair_prompt = Mock(wraps=VERIFY_GROUNDING_PROMPT), Mock(
        wraps=REPAIR_GROUNDING_PROMPT
    )
    verify_prompt.partial_variables = VERIFY_GROUNDING_PROMPT.partial_variables
    repair_prompt.partial_variables = REPAIR_GROUNDING_PROMPT.partial_variables
    state = {
        "original_query": question,
        "query": "Untrusted rewrite",
        "chat_history": history,
        "answer": "Bolaji uses SQL.",
        "context_documents": [
            Document(
                page_content="Bolaji uses SQL. Bolaji uses Python.",
                metadata={"source": "synthetic.txt"},
            )
        ],
        "agent_type": "professional",
        "user_language": "en",
    }
    with (
        patch("app.graph.nodes._get_llm", return_value=llm),
        patch("app.graph.answer_agents.CRITIC_PROMPT", verify_prompt),
        patch("app.graph.answer_agents.REVISER_PROMPT", repair_prompt),
    ):
        result = verify_grounding_node(state)
    assert result["grounding_checked"] and "SQL" not in result["answer"]
    assert verify_prompt.format_messages.call_count == 2
    assert repair_prompt.format_messages.call_count == 1
    calls = (
        verify_prompt.format_messages.call_args_list
        + repair_prompt.format_messages.call_args_list
    )
    for call in calls:
        data = json.loads(call.kwargs["question"])
        assert data["latest_request"] == question
        assert data["resolved_query"] == ""
        coverage = json.dumps(data["conversation_coverage"])
        assert "Already covered SQL." in coverage and "Older covered Go." in coverage
        assert "Excluded coverage" not in coverage
        assert (
            "SQL" not in call.kwargs["context"]
            or "Bolaji uses SQL." in call.kwargs["context"]
        )


def test_prior_assistant_authority_never_becomes_retrieved_proof():
    llm = Mock()
    llm.with_structured_output.return_value.invoke.side_effect = scripted_review(
        is_grounded=True
    )
    state = {
        "original_query": "What about that authority?",
        "chat_history": [
            (
                "What authority did he hold?",
                "Bolaji held formal performance-management authority.",
            )
        ],
        "answer": "Bolaji held formal performance-management authority.",
        "context_documents": [
            Document(page_content="Bolaji partnered with HR on performance management.")
        ],
        "agent_type": "professional",
        "user_language": "en",
    }
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(state)
    assert not result["grounding_checked"]


SELF_SERVICE_QUESTION = (
    "For the reduction in routine queries and 12 active managers, what was the measurement period "
    "and comparison method?"
)
KNOWN = "Metabase adoption reached 12+ active manager users and halved routine query volume."


def self_service_docs():
    source = "13_gozem_internal_projects.txt"
    section = next(
        part
        for part in (Path("data") / source).read_text().split("---")
        if "adoption reached 12+ active manager users" in part
    )
    return prepare_evidence(
        [
            Document(
                page_content=section,
                metadata={
                    "source": source,
                    "section_header": section.strip().splitlines()[0],
                },
            )
        ],
        SELF_SERVICE_QUESTION,
    )


def test_exact_self_service_source_restores_both_requested_limits_within_existing_cap():
    question = SELF_SERVICE_QUESTION
    docs = self_service_docs()
    assert LIMITS <= set(constraint_failures(KNOWN, docs, question))
    final, added = preserve_requested_evidence(KNOWN, docs, question, "en")
    assert LIMITS <= set(added) and len(added) <= 3
    assert final.startswith(KNOWN) and "Metabase" in final and "12" in final
    assert not LIMITS.intersection(constraint_failures(final, docs, question))
    assert preserve_requested_evidence(final, docs, question, "en") == (final, [])


@pytest.mark.parametrize(
    "kind",
    ["wrong_source", "wrong_section", "missing_scope", "missing_text", "unrequested"],
)
def test_limit_completion_requires_current_request_and_actual_scoped_source_proof(kind):
    docs = copy.deepcopy(self_service_docs())
    question = SELF_SERVICE_QUESTION
    if kind == "wrong_source":
        docs[0].metadata["source"] = "unrelated.txt"
    elif kind == "wrong_section":
        docs[0].metadata["section_header"] = "Other project"
    elif kind == "missing_scope":
        docs[0].metadata.pop("metric_scope", None)
    elif kind == "missing_text":
        docs[0].page_content = "Metabase reached 12+ active users."
    else:
        question = "Which tools did he use?"
    final, added = preserve_requested_evidence(KNOWN, docs, question, "en")
    assert not LIMITS.intersection(added)


@pytest.mark.parametrize("accept", [False, True])
def test_completed_self_service_answer_is_independently_verified_exactly(accept):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.side_effect = scripted_review(
        is_grounded=accept
    )
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(
            {
                "original_query": SELF_SERVICE_QUESTION,
                "query": SELF_SERVICE_QUESTION,
                "answer": KNOWN,
                "context_documents": self_service_docs(),
                "agent_type": "professional",
                "user_language": "en",
            }
        )
    assert bool(result["grounding_checked"]) == accept
    if accept:
        assert result["answer"].startswith(KNOWN)
        assert (
            prompt_field(
                llm.with_structured_output.return_value.invoke.call_args.args[0][
                    -1
                ].content,
                "draft_answer",
            )
            == result["answer"]
        )
