"""Boundaries demonstrated by the focused release's native evaluation."""

import json
import re
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from app.graph.nodes import verify_grounding_node
from app.graph.prompts import (
    CLAIM_SCOPE_RULE,
    GENERATE_SYSTEM_PROMPTS,
    INSUFFICIENT_EVIDENCE_ANSWERS,
    PUBLIC_REFERENCE_RULE,
    REPAIR_GROUNDING_PROMPT,
    VERIFY_GROUNDING_PROMPT,
)
from app.graph.state import AgentCategory, GeneratedAnswer
from app.services.evidence_policy import (
    _normalize_non_use_reference,
    constraint_failures,
    experience_resolution_failures,
)
from scripts.run_eval import load_golden
from tests.review_fixtures import critic_report, reviewed_answer

ROOT = Path(__file__).resolve().parents[1]
ANSWER = (
    "Bolaji has explicit confirmed non-use of Kafka and has never used it. "
    "The available documentation does not establish personal production "
    "deployment of Spark Structured Streaming."
)
QUESTION = (
    "Has Bolaji personally deployed Kafka or Spark Structured Streaming, "
    "and which named project proves it?"
)


def owner_documents():
    source = "20_owner_confirmed_production_scope.txt"
    return [
        Document(
            page_content=(ROOT / "data" / source).read_text(),
            metadata={"source": source, "evidence_type": "candidate_confirmed"},
        )
    ]


@pytest.mark.parametrize("approved", [True, False])
def test_actual_native_nonuse_reference_preserves_original_final_verification(approved):
    documents = owner_documents()
    assert "never used Kafka" in _normalize_non_use_reference(ANSWER, documents)
    assert not constraint_failures(ANSWER, documents, QUESTION)
    assert not experience_resolution_failures(ANSWER, documents, ["Kafka"])
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [
        critic_report(is_grounded=approved),
        GeneratedAnswer(answer=ANSWER),
        critic_report(is_grounded=False),
    ]
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(
            {
                "query": QUESTION,
                "original_query": QUESTION,
                "answer": ANSWER,
                "context_documents": documents,
                "agent_type": "professional",
                "user_language": "en",
            }
        )
    assert result["grounding_checked"] is approved
    assert result.get("answer", ANSWER) == (
        ANSWER if approved else INSUFFICIENT_EVIDENCE_ANSWERS["en"]
    )
    assert invoke.call_count == (1 if approved else 3)
    assert reviewed_answer(invoke.call_args.args[0][-1].content) == ANSWER


@pytest.mark.parametrize(
    "answer",
    [
        "Bolaji has confirmed non-use of Kafka and Spark and has never used it.",
        "Bolaji has confirmed non-use of Kafka. He has never used it.",
        "Bolaji has confirmed non-use of Kafka, discussed Spark, and has never used it.",
        "Bolaji has unverified non-use of Kafka and has never used it.",
        "Bolaji has confirmed non-use of Spark and has never used it.",
    ],
)
def test_nonuse_reference_cannot_borrow_proof_for_another_or_ambiguous_tool(answer):
    assert _normalize_non_use_reference(answer, owner_documents()) == answer
    assert constraint_failures(answer, owner_documents(), QUESTION)


@pytest.mark.parametrize("kind", ["interpretation", "pending_confirmation", "summary"])
def test_nonuse_reference_requires_eligible_owner_confirmation(kind):
    documents = owner_documents()
    documents[0].metadata["evidence_type"] = kind
    assert _normalize_non_use_reference(ANSWER, documents) == ANSWER
    assert constraint_failures(ANSWER, documents, QUESTION)


def test_resolved_pronoun_still_requires_absolute_nonuse_source_predicate():
    documents = owner_documents()
    documents[0].page_content = "Bolaji has no Kafka experience at all."
    assert "non_use_requires_explicit_negative_evidence" in constraint_failures(
        ANSWER, documents, QUESTION
    )


def test_public_reference_rule_is_consistent_in_all_three_rendered_stages():
    stages = [
        GENERATE_SYSTEM_PROMPTS[AgentCategory.PROFESSIONAL],
        REPAIR_GROUNDING_PROMPT.format_messages(
            critique="Scripted critique",
            question="Reference?",
            context="Article title known; its URL unknown. Project page known.",
            answer="A collection link was mislabeled as an article.",
            language="English",
            constraint_failures="wrong artifact attribution",
        )[0].content,
        VERIFY_GROUNDING_PROMPT.format_messages(
            original_answer=ANSWER,
            question="Reference?",
            context="Article title known; its URL unknown. Project page known.",
            answer="One valid project link and one wrongly attributed article link.",
            constraint_failures="none",
        )[0].content,
    ]
    for stage in stages:
        assert PUBLIC_REFERENCE_RULE in stage
        assert "A title or bare domain alone does not satisfy" not in stage
        assert "retain the complete retrieved URL;" not in stage


@pytest.mark.parametrize("spelling", ["premiere", "première"])
def test_french_initial_stage_pattern_accepts_both_spellings(spelling):
    row = next(r for r in load_golden() if r["id"] == "recruiter-adi-05-t5")
    pattern = row["must_match"][1]
    assert re.search(pattern, f"La {spelling} embauche data en 2019, équipe de 4.")
    for wrong in [
        "L'équipe est passée de 4 à 14 entre 2022 et 2025.",
        f"La {spelling} équipe a atteint 9 personnes.",
        f"La {spelling} équipe " + "x" * 101 + "4 personnes.",
    ]:
        assert not re.search(pattern, wrong)


def test_french_correction_changes_only_the_single_spelling_alternative():
    row = next(
        json.loads(line)
        for line in (ROOT / "eval/golden.jsonl").read_text().splitlines()
        if json.loads(line)["id"] == "recruiter-adi-05-t5"
    )
    assert row["must_match"][1] == (
        "(?i)(?:initial|premi[eè]re|d.abord|Global Data Analyst).{0,100}(?:4|quatre)"
    )


@pytest.mark.parametrize("final_verdict", ["approve", "reject", "unavailable"])
@pytest.mark.parametrize(
    "question,evidence,draft,correction",
    [
        (
            "What formal review authority did he hold?",
            "Bolaji partnered with HR on performance reviews at ExampleCo.",
            "Bolaji partnered with HR. He therefore held formal review authority.",
            "Bolaji partnered with HR on reviews; the record does not establish formal review authority.",
        ),
        (
            "Describe one metrics case and its access safeguards.",
            "ExampleCo Project Cedar standardized metrics using IAM. ExampleCo Project Maple had three application access tiers.",
            "Project Cedar standardized metrics and used three application access tiers.",
            "Project Cedar standardized metrics using IAM; additional access tiers for Cedar are not established.",
        ),
    ],
)
def test_scope_correction_delivery_requires_independent_final_approval(
    final_verdict, question, evidence, draft, correction
):
    """Mocked delivery controls, not a claim of native semantic accuracy."""
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    last = (
        RuntimeError("verification unavailable")
        if final_verdict == "unavailable"
        else critic_report(is_grounded=final_verdict == "approve")
    )
    invoke.side_effect = [
        critic_report(is_grounded=False, issues=["unsupported relationship"]),
        GeneratedAnswer(answer=correction),
        last,
    ]
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(
            {
                "query": question,
                "answer": draft,
                "context_documents": [Document(page_content=evidence)],
                "agent_type": "professional",
                "user_language": "en",
            }
        )
    assert invoke.call_count == 3
    final_input = invoke.call_args.args[0][-1].content
    assert reviewed_answer(final_input) == correction
    assert evidence in final_input
    assert result["grounding_checked"] is (final_verdict == "approve")
    assert result["answer"] == (
        correction
        if final_verdict == "approve"
        else INSUFFICIENT_EVIDENCE_ANSWERS["en"]
    )


@pytest.mark.parametrize(
    "question,evidence,answer",
    [
        (
            "What formal review authority did he hold?",
            "At ExampleCo, Bolaji held formal authority to approve performance ratings.",
            "At ExampleCo, Bolaji held formal authority to approve performance ratings.",
        ),
        (
            "Describe the controls in Cedar and Maple separately.",
            "Project Cedar used IAM. Project Maple used three application access tiers.",
            "Project Cedar used IAM. Separately, Project Maple used three application access tiers.",
        ),
        (
            "Which controls did Cedar use?",
            "Project Cedar used three application access tiers.",
            "Project Cedar used three application access tiers.",
        ),
    ],
)
def test_explicit_authority_and_project_proof_are_not_blanket_forbidden(
    question, evidence, answer
):
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.return_value = critic_report(is_grounded=True)
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(
            {
                "query": question,
                "answer": answer,
                "context_documents": [Document(page_content=evidence)],
                "agent_type": "professional",
                "user_language": "en",
            }
        )
    assert result["grounding_checked"]
    assert result.get("answer", answer) == answer
    assert invoke.call_count == 1


def test_claim_scope_rule_reaches_generation_repair_and_verification():
    assert CLAIM_SCOPE_RULE in GENERATE_SYSTEM_PROMPTS[AgentCategory.PROFESSIONAL]
    for prompt in [REPAIR_GROUNDING_PROMPT, VERIFY_GROUNDING_PROMPT]:
        system = prompt.messages[0].prompt.template
        assert CLAIM_SCOPE_RULE in system
        assert "supported partial answer" in system
        assert "explicitly requested comparisons" in system
        assert "necessary context" in system
    verifier = VERIFY_GROUNDING_PROMPT.messages[0].prompt.template
    assert "Check requested scope" in verifier
    assert "Cover omissions" in verifier
    assert "The cited passage must support the claim" in verifier


@pytest.mark.parametrize(
    "final_grounded,final_topic,accepted",
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_grounded_but_wrong_case_topic_still_requires_verified_correction(
    final_grounded, final_topic, accepted
):
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    correction = (
        "Project Cedar used IAM; its other access safeguards are not specified."
    )
    invoke.side_effect = [
        critic_report(is_grounded=True, addresses_question=False),
        GeneratedAnswer(answer=correction),
        critic_report(is_grounded=final_grounded, addresses_question=final_topic),
    ]
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(
            {
                "query": "Describe one access-control case for Project Cedar.",
                "answer": "Cedar used IAM. A separate Maple project had other controls.",
                "context_documents": [
                    Document(
                        page_content="Project Cedar used IAM. Project Maple had other controls."
                    )
                ],
                "agent_type": "professional",
                "user_language": "en",
            }
        )
    assert invoke.call_count == 3
    assert reviewed_answer(invoke.call_args.args[0][-1].content) == correction
    assert result["grounding_checked"] is accepted
    assert result["answer"] == (
        correction if accepted else INSUFFICIENT_EVIDENCE_ANSWERS["en"]
    )
