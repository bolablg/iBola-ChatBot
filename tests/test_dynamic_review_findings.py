"""Review diagnostics follow policy subjects, never a specific eval case."""

import json
import re
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from app.graph.answer_context import (
    question_context,
    review_claim_findings,
    violation_context,
)
from app.graph.nodes import verify_grounding_node
from app.graph.prompts import INSUFFICIENT_EVIDENCE_ANSWERS
from app.graph.state import ClaimAssessment, GeneratedAnswer
from app.services.evidence_policy import (
    confirmed_use_conflicts,
    constraint_failures,
    user_answer_scope,
)
from tests.review_fixtures import critic_report


@pytest.mark.parametrize(
    "unsupported,supported",
    [("Tool Cedar", "Tool Birch"), ("budget authority", "hiring authority")],
)
def test_rejected_clauses_cannot_borrow_same_line_proof_for_another_subject(
    unsupported, supported
):
    subjects = "(?:" + "|".join(map(re.escape, (unsupported, supported))) + ")"
    rule = {
        "id": "synthetic_same_subject",
        "description": "Require evidence for the same subject.",
        "answer_pattern": "(?i)no " + subjects + " experience",
        "support_pattern": "(?i)no (?P<subject>" + subjects + ") experience",
        "support_subject_groups": ["subject"],
        "subject_pattern": "(?i)" + subjects,
        "match_subject": True,
        "clause_support": True,
    }
    policy = {"assertion_rules": [rule]}
    good = f"The subject has no {supported} experience."
    bad = f"The subject has no {unsupported} experience."
    source = good + f" This record does not establish {unsupported} experience."
    docs = [Document(page_content=source, metadata={"evidence_type": "published"})]
    with (
        patch("app.graph.answer_context.policy_data", return_value=policy),
        patch("app.services.evidence_policy.policy_data", return_value=policy),
    ):
        failures = constraint_failures(good + " " + bad, docs)
        findings = json.loads(
            violation_context(failures, docs, answer=good + " " + bad)
        )
        assert failures == [rule["id"]]
        assert findings[0]["supporting_text"] == []
        assert findings[0]["rejected_candidate_clauses"] == [
            {"claim": bad.rstrip("."), "subjects": [unsupported], "supporting_text": []}
        ]
        # The same subject can carry proof when the source actually states it.
        actual = [Document(page_content=bad)]
        replay = json.loads(violation_context(failures, actual, answer=bad))
        assert "rejected_candidate_clauses" not in replay[0]
        assert replay[0]["supporting_text"] == [{"evidence_ref": 1, "text": bad}]


def test_unidentified_or_omitted_claims_do_not_gain_a_synthetic_rejected_span():
    policy = {
        "required_details": [{"id": "missing_topic", "description": "Cover topic"}],
        "assertion_rules": [
            {
                "id": "ambiguous",
                "subject_pattern": "Tool Cedar",
                "answer_pattern": "no experience",
            }
        ],
    }
    with patch("app.graph.answer_context.policy_data", return_value=policy):
        for identifier in ("missing_topic", "ambiguous", "unknown_identifier"):
            finding = json.loads(
                violation_context([identifier], [], answer="He has no experience.")
            )[0]
            assert "rejected_candidate_clauses" not in finding
            assert finding["supporting_text"] == []


def test_historical_diagnostics_are_an_immutable_snapshot_not_current_findings():
    original = [{"id": "example", "rejected_candidate_clauses": [{"claim": "Bad"}]}]
    context = question_context(
        {"query": "Current request"}, [], original_findings=original
    )
    original[0]["rejected_candidate_clauses"][0]["claim"] = "Changed"
    assert json.loads(context)["original_draft_findings"][0][
        "rejected_candidate_clauses"
    ] == [{"claim": "Bad"}]
    assert "original_draft_findings" not in json.loads(question_context({}, []))


@pytest.fixture
def arbitrary_policy():
    rule = {
        "id": "synthetic_subject_check",
        "description": "Bind evidence to its subject",
        "answer_pattern": r"(?i)no Tool (?:Cedar|Birch) experience",
        "support_pattern": r"(?i)no (?P<subject>Tool (?:Cedar|Birch)) experience",
        "subject_pattern": r"(?i)Tool (?:Cedar|Birch)",
        "support_subject_groups": ["subject"],
        "match_subject": True,
        "clause_support": True,
    }
    policy = {"assertion_rules": [rule]}
    with (
        patch("app.graph.answer_context.policy_data", return_value=policy),
        patch("app.services.evidence_policy.policy_data", return_value=policy),
    ):
        yield policy


@pytest.mark.parametrize(
    "kind,status,expected",
    [
        ("profile_fact", "accurate", True),
        ("profile_fact", "unsupported", False),
        ("evidence_limit", "accurate", False),
        ("nonfactual", "not_applicable", False),
    ],
)
def test_review_consistency_checks_only_approved_profile_assertions(
    arbitrary_policy, kind, status, expected
):
    claim = SimpleNamespace(
        claim="No Tool Cedar experience", explanation="", kind=kind, status=status
    )
    report = SimpleNamespace(claims=[claim])
    docs = [Document(page_content="No Tool Birch experience.")]
    findings = review_claim_findings(report, docs, "Tool Cedar and Tool Birch")
    assert bool(findings) is expected
    if expected:
        assert findings[0]["origin"] == "critic_claim_assessment"
        assert findings[0]["rejected_review_claims"] == [
            {"claim": claim.claim, "subjects": ["Tool Cedar"], "supporting_text": []}
        ]
    proven = [Document(page_content="No Tool Cedar experience.")]
    assert review_claim_findings(report, proven, "Tool Cedar") == []


def test_final_contradictory_assessment_cannot_approve_revised_text(arbitrary_policy):
    final = critic_report().model_copy(
        update={
            "claims": [
                ClaimAssessment(
                    claim="No Tool Cedar experience",
                    kind="profile_fact",
                    status="accurate",
                    evidence_refs=[1],
                    explanation="A contradictory paraphrase",
                )
            ]
        }
    )
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [
        critic_report(is_grounded=False),
        GeneratedAnswer(answer="The record documents no Tool Birch experience."),
        final,
    ]
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(
            {
                "query": "Tool Cedar",
                "answer": "An initial draft",
                "agent_type": "professional",
                "user_language": "en",
                "context_documents": [
                    Document(page_content="No Tool Birch experience.")
                ],
            }
        )
    assert invoke.call_count == 3
    assert result["grounding_checked"] is False
    assert result["answer"] == INSUFFICIENT_EVIDENCE_ANSWERS["en"]
    assert "critic_claim:synthetic_subject_check" in result["unsupported_claims"]


def test_factual_review_reasoning_cannot_borrow_another_subjects_proof(
    arbitrary_policy,
):
    claim = SimpleNamespace(
        claim="The profile describes an experience boundary",
        kind="profile_fact",
        status="accurate",
        explanation="There is no Tool Cedar experience.",
    )
    report = SimpleNamespace(claims=[claim])
    docs = [Document(page_content="No Tool Birch experience.")]
    findings = review_claim_findings(report, docs, "Tool Cedar")
    assert findings[0]["rejected_review_claims"][0][
        "claim"
    ] == claim.explanation.rstrip(".")


def test_contradictory_initial_approval_requires_edit_and_fresh_approval(
    arbitrary_policy,
):
    first = critic_report().model_copy(
        update={
            "claims": [
                ClaimAssessment(
                    claim="No Tool Cedar experience",
                    kind="profile_fact",
                    status="accurate",
                    evidence_refs=[1],
                    explanation="An erroneous stronger paraphrase",
                )
            ]
        }
    )
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [
        first,
        GeneratedAnswer(answer="No Tool Birch experience."),
        critic_report(),
    ]
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(
            {
                "query": "Tool Cedar",
                "answer": "An ambiguous initial draft",
                "agent_type": "professional",
                "user_language": "en",
                "context_documents": [
                    Document(page_content="No Tool Birch experience.")
                ],
            }
        )
    assert invoke.call_count == 3
    assert result["grounding_checked"] is True
    editor_input = invoke.call_args_list[1].args[0][-1].content
    final_input = invoke.call_args_list[2].args[0][-1].content
    assert "rejected_review_claims" in editor_input
    assert "original_draft_findings" in final_input


def test_alias_binding_compares_subjects_and_rejects_other_subjects():
    rule = {
        "id": "example_scope",
        "subject_pattern": r"(?i)Cedar|Birch",
        "subject_aliases": {"cedar": "vendor cedar"},
        "personal_support_pattern": r"(?i)used (?P<tool>Cedar|Birch) in production",
        "support_subject_groups": ["tool"],
    }
    docs = [Document(page_content="The owner used Cedar in production.")]
    with patch(
        "app.graph.answer_context.policy_data", return_value={"request_scopes": [rule]}
    ):
        supported = json.loads(violation_context(["example_scope:cedar"], docs))[0]
        assert supported["supporting_text"] == [
            {"evidence_ref": 1, "text": docs[0].page_content}
        ]
        unrelated = json.loads(violation_context(["example_scope:birch"], docs))[0]
        assert unrelated["supporting_text"] == []


def test_comparison_subject_cannot_hide_the_rejected_assertions_scoped_support():
    rule = {
        "id": "scoped_absence",
        "description": "Preserve the absence scope",
        "answer_pattern": r"(?i)no (?P<tool>Tool Cedar|Tool Birch) experience",
        "support_pattern": r"(?i)no (?P<tool>Tool Cedar|Tool Birch) (?:production )?experience",
        "subject_pattern": r"(?i)Tool Cedar|Tool Birch",
        "answer_subject_groups": ["tool"],
        "support_subject_groups": ["tool"],
        "qualifier_pattern": "production",
        "clause_support": True,
    }
    policy = {"assertion_rules": [rule]}
    docs = [Document(page_content="The owner has no Tool Cedar production experience.")]
    answer = "Compared with Tool Birch he has no Tool Cedar experience."
    with (
        patch("app.graph.answer_context.policy_data", return_value=policy),
        patch("app.services.evidence_policy.policy_data", return_value=policy),
    ):
        findings = json.loads(violation_context([rule["id"]], docs, answer=answer))
    claim = findings[0]["rejected_candidate_clauses"][0]
    assert claim["subjects"] == ["Tool Cedar"]
    assert claim["supporting_text"] == [
        {"evidence_ref": 1, "text": docs[0].page_content}
    ]


@pytest.mark.parametrize("subject", ["Tool Cedar", "Service Birch"])
def test_nominal_non_use_is_not_an_affirmative_use_predicate(subject):
    escaped = re.escape(subject)
    policy = {
        "experience_confirmations": [
            {
                "source": "example.txt",
                "negative_pattern": "(?i)no (?P<subject>"
                + escaped
                + ") experience at all",
                "positive_pattern": r"(?i)\bBolaji\b[^.;\n]{0,70}\b(?P<operation_before>use|used|operated)\b[^.;\n]{0,30}{subject}\b",
                "positive_predicate_groups": ["operation_before"],
            }
        ]
    }
    docs = [
        Document(
            page_content=f"Bolaji has no {subject} experience at all.",
            metadata={"source": "example.txt"},
        )
    ]
    with patch("app.services.evidence_policy.policy_data", return_value=policy):
        negative = f"Bolaji has explicit confirmed non-use of {subject}."
        assert confirmed_use_conflicts(negative, docs) == set()
        assert confirmed_use_conflicts(
            negative + f" Bolaji operated {subject} in production.", docs
        ) == {subject}


def test_locally_named_references_do_not_erase_genuine_long_followups(arbitrary_policy):
    policy = arbitrary_policy
    policy["assertion_rules"][0]["subjects_from_query"] = True
    history = [("Describe an earlier system", "An earlier answer")]
    long = "Could that be considered personal production experience for a senior data engineering position?"
    assert (
        user_answer_scope({"original_query": long, "chat_history": history})
        == long + "\n" + history[0][0]
    )
    latest = "The vacancy requires Tool Cedar and Tool Birch with no ramp up. Has he used those, or would that be an experience gap?"
    assert (
        user_answer_scope({"original_query": latest, "chat_history": history}) == latest
    )
    prior = "Those systems involve Tool Cedar and Tool Birch, so what did he personally operate?"
    assert (
        user_answer_scope({"original_query": prior, "chat_history": history})
        == prior + "\n" + history[0][0]
    )
    for referred in (
        "Did he use Tool Cedar and Tool Birch in that pipeline?",
        "Has he used Tool Cedar and Tool Birch for it?",
        "The vacancy requires Tool Cedar and Tool Birch. Has he used those pipelines?",
    ):
        assert (
            user_answer_scope({"original_query": referred, "chat_history": history})
            == referred + "\n" + history[0][0]
        )
