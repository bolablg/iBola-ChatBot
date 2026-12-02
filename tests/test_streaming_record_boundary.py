"""Keep missing exact-technology evidence separate from confirmed absence."""

import hashlib
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from app.graph.nodes import verify_grounding_node
from app.graph.prompts import INSUFFICIENT_EVIDENCE_ANSWERS
from app.graph.state import GeneratedAnswer
from app.services.evidence_policy import (
    _record_limit_subject,
    constraint_failures,
    documentation_limits,
    preserve_requested_evidence,
)
from tests.review_fixtures import critic_report, reviewed_answer

RULE = "exact_streaming_production_record_limit"
QUERY = (
    "I am asking only about experience: has Bolaji personally deployed Kafka or "
    "Spark Structured Streaming, and which named project proves it?"
)
BOUNDARY = (
    "These clarifications do not add personal Spark Structured Streaming, "
    "Apache NiFi or Lakeflow production experience."
)
CAPTURED = (
    "Bolaji has no Kafka experience at all, which is an explicit owner-confirmed "
    "absence, and his background does not add personal Spark Structured Streaming "
    "production experience. Consequently, no named project proves the deployment "
    "of either technology."
)


def document(
    text=BOUNDARY,
    source="20_owner_confirmed_production_scope.txt",
    kind="candidate_confirmed",
):
    return Document(
        page_content=text, metadata={"source": source, "evidence_type": kind}
    )


@pytest.mark.parametrize(
    "query,language",
    [
        (QUERY, "English"),
        (
            "Bolaji a-t-il personnellement déployé Spark Structured Streaming ? "
            "Quel projet le prouve ?",
            "French",
        ),
    ],
)
def test_captured_record_exclusion_requires_an_independent_documentation_boundary(
    query, language
):
    docs = [document()]
    assert RULE in constraint_failures(CAPTURED, docs, query)
    limits = []
    restored, changes = preserve_requested_evidence(
        CAPTURED, docs, query, language, limit_sentences=limits
    )
    assert changes == [RULE]
    assert len(limits) == 1 and limits[0] in restored
    assert "Spark Structured Streaming" in limits[0]
    assert RULE not in constraint_failures(restored, docs, query)


@pytest.mark.parametrize(
    "docs",
    [
        [],
        [document(source="unrelated.txt")],
        [document(text="Bolaji has experience with other technologies.")],
        [document(kind="summary")],
        [document(kind="interpretation")],
        [document(kind="pending_confirmation")],
    ],
)
def test_record_boundary_requires_the_actual_factual_source_and_matching_text(docs):
    assert RULE not in constraint_failures(CAPTURED, docs, QUERY)


@pytest.mark.parametrize(
    "proof,proven",
    [
        ("Bolaji personally operated Spark Structured Streaming in production.", True),
        ("Bolaji deployed a production Spark Structured Streaming pipeline.", True),
        (
            "Bolaji has personally designed and operated Spark Structured Streaming pipelines in production for Project Cedar.",
            True,
        ),
        ("Bolaji personally operated Spark in production.", False),
        (
            "Bolaji personally operated Spark Structured Streaming in a training lab.",
            False,
        ),
        (
            "If Bolaji operated Spark Structured Streaming in production, he could use it.",
            False,
        ),
        (
            "Bolaji used Spark Structured Streaming while another team operated Pub/Sub in production.",
            False,
        ),
        (
            "Bolaji supervised engineers who operated Spark Structured Streaming in production.",
            False,
        ),
        (
            "There is no evidence that Bolaji operated Spark Structured Streaming in production.",
            False,
        ),
        (
            "It is unverified whether Bolaji operated Spark Structured Streaming in production.",
            False,
        ),
        (
            "It is not true that Bolaji deployed Spark Structured Streaming in production.",
            False,
        ),
        ("Bolaji has not operated Spark Structured Streaming in production.", False),
    ],
)
def test_only_direct_same_technology_production_proof_removes_the_record_limit(
    proof, proven
):
    docs = [document(), document(proof, source="direct_confirmation.txt")]
    failures = constraint_failures(CAPTURED, docs, QUERY)
    assert (RULE not in failures) is proven


@pytest.mark.parametrize(
    "query",
    [
        "What is Spark Structured Streaming?",
        "Has Bolaji used Spark in production?",
        "Has Bolaji used Spark Structured Streaming in a training lab?",
    ],
)
def test_record_limit_does_not_spread_to_concepts_plain_spark_or_training(query):
    assert RULE not in constraint_failures(CAPTURED, [document()], query)


@pytest.mark.parametrize(
    "query",
    [
        "Beyond his training, has Bolaji personally deployed Spark Structured Streaming, and which named project proves it?",
        "Not in a lab, has Bolaji personally deployed Spark Structured Streaming?",
        "Has Bolaji personally deployed Spark Structured Streaming rather than in a training lab?",
        "Au-delà de sa formation, Bolaji a-t-il personnellement déployé Spark Structured Streaming ?",
    ],
)
def test_training_context_cannot_erase_a_personal_deployment_request(query):
    assert RULE in constraint_failures(CAPTURED, [document()], query)


def test_documented_project_proof_limit_is_preserved_without_duplicate_boundary():
    answer = (
        "The retrieved evidence does not establish a named project for "
        "Spark Structured Streaming."
    )
    assert RULE not in constraint_failures(answer, [document()], QUERY)
    restored, changes = preserve_requested_evidence(
        answer, [document()], QUERY, "English"
    )
    assert restored == answer and not changes


@pytest.mark.parametrize("kind", ["summary", "interpretation", "pending_confirmation"])
def test_nonfactual_positive_evidence_cannot_clear_the_boundary(kind):
    docs = [
        document(),
        document(
            "Bolaji personally operated Spark Structured Streaming in production.",
            source="unverified_positive.txt",
            kind=kind,
        ),
    ]
    assert RULE in constraint_failures(CAPTURED, docs, QUERY)


@pytest.mark.parametrize(
    "target",
    [
        "Spark Structured Streaming",
        r"(?i)\bSpark Structured Streaming\b",
        r"(?:Spark Structured Streaming|Tool Alder)",
        r"\bSpark \S+ Streaming\b",
    ],
)
def test_regex_targets_preserve_complete_nominal_carriers_and_reject_finite_suffixes(
    target,
):
    prefix = "There is no documented project proving personal deployment of "
    assert not documentation_limits(prefix + "Spark Structured Streaming", [target])
    assert (
        _record_limit_subject(
            prefix + "Spark Structured Streaming and he operated Tool Cedar",
            [target],
            subject_pattern=target,
        )
        is None
    )
    assert documentation_limits(prefix + "Tool Cedar", [target]) == [target]


def test_alternative_targets_cannot_borrow_another_subjects_documentation_limit():
    answer = (
        "There is no documented project proving deployment of Tool Alder. "
        "Bolaji operated Spark Structured Streaming in production."
    )
    assert documentation_limits(
        answer, ["Spark Structured Streaming", r"(?:Tool Alder|Tool Cedar)"]
    ) == ["Spark Structured Streaming"]


@pytest.mark.parametrize("approved", [True, False])
def test_restored_record_boundary_requires_fresh_independent_approval(approved):
    docs = [document("Bolaji has no Kafka experience at all. " + BOUNDARY)]
    limits = []
    preserve_requested_evidence(
        CAPTURED, docs, QUERY, "English", limit_sentences=limits
    )
    sentence = limits[0]
    label = (
        "documentation boundary " + hashlib.sha256(sentence.encode()).hexdigest()[:12]
    )
    final = critic_report(checked_limits=((label, 1),) if approved else ())
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [
        critic_report(),
        GeneratedAnswer(answer="Bolaji has no Kafka experience at all."),
        final,
    ]
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(
            {
                "query": QUERY,
                "original_query": QUERY,
                "answer": CAPTURED,
                "context_documents": docs,
                "agent_type": "professional",
                "user_language": "en",
                "reasoning_steps": [],
                "confidence": 0.9,
            }
        )
    assert invoke.call_count == 3
    submitted = invoke.call_args.args[0][-1].content
    assert sentence in reviewed_answer(submitted)
    assert label in submitted
    assert result["grounding_checked"] is approved
    if approved:
        assert sentence in result["answer"]
        assert "no Kafka experience" in result["answer"]
    else:
        assert result["answer"] == INSUFFICIENT_EVIDENCE_ANSWERS["en"]
