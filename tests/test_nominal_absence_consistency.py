"""All absence guards interpret the same captured complete nominal statement."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from app.graph.answer_context import question_context
from app.graph.nodes import verify_grounding_node
from app.services.evidence_policy import (
    _normalize_non_use_reference,
    confirmed_use_conflicts,
    constraint_failures,
    experience_resolution_failures,
    prepare_evidence,
    preserve_requested_evidence,
)
from tests.prompt_fields import prompt_field
from tests.review_fixtures import scripted_review

CAPTURE = json.loads(
    (Path(__file__).parent / "fixtures/local_1_2_11_nominal_absence.json").read_text()
)
RECORD = CAPTURE["record"]
REPAIR = CAPTURE["captured_candidates"][-1]["result"]["answer"]


def docs():
    return [
        Document(
            page_content=e["content_preview"],
            metadata={**e, "section_header": e["section"]},
        )
        for e in RECORD["response"]["evidence"]
    ]


def test_actual_repair_is_consistent_across_all_hard_guards():
    assert not confirmed_use_conflicts(REPAIR, docs())
    assert not experience_resolution_failures(REPAIR, docs(), ["Kafka"])
    completed, changes = preserve_requested_evidence(
        REPAIR, prepare_evidence(docs(), RECORD["question"]), RECORD["question"], "en"
    )
    assert changes == ["requested_ec2_project_binding_missing"]
    assert completed.startswith(REPAIR)
    assert not constraint_failures(completed, docs(), RECORD["question"])


@pytest.mark.parametrize("accepted", [True, False])
def test_completed_repair_preserves_absence_wording_and_is_independently_verified(
    accepted,
):
    expected, _ = preserve_requested_evidence(
        REPAIR, prepare_evidence(docs(), RECORD["question"]), RECORD["question"], "en"
    )
    llm = Mock()
    llm.with_structured_output.return_value.invoke.side_effect = scripted_review(
        is_grounded=accepted
    )
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(
            {
                "answer": REPAIR,
                "original_query": RECORD["question"],
                "query": RECORD["question"],
                "agent_type": "professional",
                "user_language": "en",
                "context_documents": docs(),
            }
        )
    assert result["grounding_checked"] is accepted
    if accepted:
        assert result["answer"] == expected
        assert REPAIR in result["answer"]
    assert any(
        prompt_field(message.content, "draft_answer") == expected
        for call in llm.with_structured_output.return_value.invoke.call_args_list
        for message in call.args[0]
        if message.type == "human"
    )


@pytest.mark.parametrize(
    "nominal",
    [
        "explicit owner-confirmed absence of Kafka experience",
        "an absence of Kafka experience",
        "an absence of experience with Kafka",
        "confirmed absence of experience in Kafka",
    ],
)
def test_named_absence_resolves_only_its_own_local_redundant_pronoun(nominal):
    text = "Bolaji has " + nominal + " and has never used it."
    assert not experience_resolution_failures(text, docs(), ["Kafka"])
    assert not confirmed_use_conflicts(text, docs())
    assert _normalize_non_use_reference(text, docs()) == text.replace(
        "used it", "used Kafka"
    )
    assert "confirmed_non_use_requires_answer:Kafka" not in constraint_failures(
        text, docs(), RECORD["question"]
    )


@pytest.mark.parametrize(
    "answer",
    [
        "Bolaji has no absence of Kafka experience.",
        "Bolaji has no absence of experience with Kafka.",
        "If Bolaji has an absence of experience with Kafka, ask him.",
        "Whether Bolaji has an absence of experience with Kafka is unknown.",
        "Bolaji has an absence of experience with Spark.",
        "Bolaji has an absence of evidence about Kafka experience.",
        "The records do not confirm an absence of Kafka experience.",
        "The records confirm an absence of Kafka experience for another engineer.",
        "The records confirm an absence of evidence about Kafka experience.",
        "Bolaji has an absence of Spark experience.",
        "If Bolaji has an absence of Kafka experience, ask him.",
        "Whether Bolaji has an absence of Kafka experience is unknown.",
        "The record does not establish whether Bolaji has an absence of Kafka experience.",
        "Bolaji has explicit absence of Kafka experience that he could discuss.",
    ],
)
def test_negated_uncertain_other_tool_or_non_nominal_wording_is_not_absence_proof(
    answer,
):
    assert experience_resolution_failures(answer, docs(), ["Kafka"]) == ["Kafka"]


def test_missing_documentation_does_not_become_owner_confirmed_non_use():
    answer = "Bolaji has an absence of Kafka experience."
    missing = [
        Document(page_content="Inventory: AWS EC2.", metadata={"source": "other.txt"})
    ]
    assert experience_resolution_failures(answer, missing, ["Kafka"]) == ["Kafka"]
    affirmative = answer + " He operated Kafka in production."
    assert "Kafka" in confirmed_use_conflicts(affirmative, docs())
    assert constraint_failures(affirmative, docs(), RECORD["question"])


@pytest.mark.parametrize(
    ("subject", "absence"),
    [
        ("Kafka", "an explicit, owner-confirmed absence of any Kafka experience"),
        ("Example Bus", "a confirmed lack of any experience with Example Bus"),
    ],
)
def test_source_confirmed_absence_in_service_comparison(subject, absence):
    source = Document(
        page_content=f"Bolaji has no {subject} experience at all.",
        metadata={"source": "20_owner_confirmed_production_scope.txt"},
    )
    prefix = f"He operated a separate service. {subject} architecture delivery is not documented, as "
    answer = f"{prefix}he has {absence}."
    assert experience_resolution_failures(answer, [source], [subject]) == []
    assert not confirmed_use_conflicts(answer, [source])
    assert confirmed_use_conflicts(
        answer + f" He also operated {subject}.", [source]
    ) == {subject}
    assert experience_resolution_failures(f"He has {absence}.", [], [subject]) == [
        subject
    ]
    assert not confirmed_use_conflicts(answer, [])


@pytest.mark.parametrize("subject", ["Kafka", "Example Bus"])
@pytest.mark.parametrize("attribution", ["The records confirm", "The KB confirms"])
def test_retrieved_record_can_confirm_absence_and_a_separate_delivery_limit(
    subject, attribution
):
    source = Document(
        page_content=f"Bolaji has no {subject} experience at all.",
        metadata={"source": "20_owner_confirmed_production_scope.txt"},
    )
    answer = (
        f"{attribution} an explicit absence of {subject} experience "
        f"with no {subject} architecture delivery documented."
    )
    assert experience_resolution_failures(answer, [source], [subject]) == []
    assert not confirmed_use_conflicts(answer, [source])
    assert experience_resolution_failures(answer, [], [subject]) == [subject]


@pytest.mark.parametrize("subject", ["Kafka", "Example Bus"])
def test_emphasis_does_not_change_the_subject_of_a_source_supported_denial(subject):
    doc = Document(page_content=f"Bolaji has never used {subject}.")
    rule = "non_use_requires_explicit_negative_evidence"
    assert rule not in constraint_failures(
        f"He has never used {subject} at all.", [doc]
    )
    assert rule in constraint_failures(
        "He has never used a different tool at all.", [doc]
    )
    assert rule in constraint_failures(f"He has never used {subject} at all.", [])

    narrower_source = Document(
        page_content=f"Bolaji has never used {subject} in production."
    )
    assert rule in constraint_failures(
        f"He has never used {subject} at all.", [narrower_source]
    )


def test_writer_and_reviewer_receive_only_complete_requested_owner_statements():
    def source(text, filename="20_owner_confirmed_production_scope.txt"):
        return Document(page_content=text, metadata={"source": filename})

    confirmation = "Bolaji has no Example Bus experience at all"
    docs = [
        source(f"If {confirmation}, ask him."),
        source(f"{confirmation} in one project."),
        source(f"{confirmation}?"),
        source(f'"{confirmation}."'),
        source(f"{confirmation}.", "unverified.txt"),
        source(f"{confirmation}. Another sentence."),
        source(f"{confirmation}."),
        source("Bolaji has no Different Tool experience at all."),
    ]
    query = {"original_query": "Has he used Example Bus?"}
    context = json.loads(question_context(query, docs))
    [row] = context["coverage_rules"]
    assert row["subject"] == "Example Bus"
    assert row["supporting_text"] == [
        {"evidence_ref": 6, "text": confirmation, "matched_text": confirmation}
    ]
    assert not json.loads(
        question_context({"original_query": "Has he used Example Busway?"}, docs)
    )["coverage_rules"]


def test_unsupported_production_nonuse_requires_exact_requested_tools_and_source_scope():
    from langchain_core.documents import Document

    from app.services.evidence_policy import _qualify_comparison_nonuse

    proof = "Cedar and Birch share modeling concepts. This comparison does not establish Cedar, Fir, or Elm production use or proficiency."
    doc = Document(
        page_content="- " + proof + " His documented tools are Birch and Ash.",
        metadata={
            "source": "05_skills_and_tools.txt",
            "section_header": "TOOL CATEGORY COMPARISONS (transferable concepts):",
        },
    )
    bad = "Bolaji has not used Cedar or Fir in production."
    other = " His documented tools are Birch and Ash."
    question = "Did he use Cedar or Fir in production?"
    assert _qualify_comparison_nonuse(bad + other, [doc], question) == proof + other
    for answer, records, ask in [
        (bad, [doc], "Cedar?"),
        (bad, [doc, Document(page_content="He used Fir in production.")], question),
        (bad.replace("Fir", "Pine"), [doc], question + " Pine?"),
        ("If " + bad, [doc], question),
        (
            bad,
            [
                doc.model_copy(
                    update={"metadata": {**doc.metadata, "source": "other.txt"}}
                )
            ],
            question,
        ),
        (proof + other, [doc], question),
    ]:
        assert _qualify_comparison_nonuse(answer, records, ask) == answer
