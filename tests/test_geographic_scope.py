"""A geographic scope record must retain the operating-market/HQ distinction."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from app.graph.nodes import verify_grounding_node
from app.graph.state import CriticReport
from app.services.evidence_policy import (
    constraint_failures,
    prepare_evidence,
    preserve_requested_evidence,
)
from tests.review_fixtures import critic_report, reviewed_answer

RULE = "operating_markets_and_headquarters"
SOURCE = "19_owner_confirmed_scope.txt"
QUERY = "Clarify team growth and countries without adding undocumented facts."


def geography_doc(**metadata):
    section = "GEOGRAPHIC SCOPE"
    text = (
        Path("data/19_owner_confirmed_scope.txt")
        .read_text()
        .split(section + "\n\n")[1]
        .split("\n\n")[0]
    )
    return Document(
        page_content=text,
        metadata={"source": SOURCE, "section_header": section, **metadata},
    )


@pytest.mark.parametrize("language", ["en"])
def test_locale_specific_exact_quote_is_required_and_idempotent(language):
    doc = geography_doc()
    answer, rules = preserve_requested_evidence(
        "The team worked in five markets.", [doc], QUERY, language
    )
    assert rules == [RULE]
    assert "Singapore was company headquarters only" in answer
    assert preserve_requested_evidence(answer, [doc], QUERY, language) == (answer, [])


@pytest.mark.parametrize("kind", ["interpretation", "summary", "pending_confirmation"])
def test_excluded_evidence_cannot_activate_or_restore_required_fact(kind):
    doc = geography_doc(evidence_type=kind)
    assert RULE not in constraint_failures(
        "The team worked in five markets.", [doc], QUERY
    )
    answer, rules = preserve_requested_evidence(
        "The team worked in five markets.", [doc], QUERY, "en"
    )
    assert RULE not in rules and "Singapore" not in answer


@pytest.mark.parametrize(
    "failure",
    [
        "wrong_source",
        "wrong_section",
        "missing_quote",
        "duplicate_quote",
    ],
)
def test_absent_or_ambiguous_scoped_quote_never_gets_manufactured(failure):
    doc = geography_doc()
    if failure == "wrong_source":
        doc.metadata["source"] = "05_skills_and_tools.txt"
    elif failure == "wrong_section":
        doc.metadata["section_header"] = "A DIFFERENT PROJECT"
    elif failure == "missing_quote":
        doc.page_content = "Singapore was mentioned in the source."
    elif failure == "duplicate_quote":
        doc.page_content += "\n" + doc.page_content
    answer, rules = preserve_requested_evidence("Five markets.", [doc], QUERY, "en")
    assert RULE not in rules and answer == "Five markets."


@pytest.mark.parametrize("language", ["en"])
def test_exact_locale_quote_restoration_is_idempotent(language):
    docs = [geography_doc()]
    final, restored = preserve_requested_evidence(
        "Five markets.", docs, QUERY, language
    )
    assert restored == [RULE]
    assert RULE not in constraint_failures(final, docs, QUERY)
    repeated, added = preserve_requested_evidence(final, docs, QUERY, language)
    assert repeated == final and added == []


def test_actual_omission_stays_within_existing_restoration_bound():
    final, restored = preserve_requested_evidence(
        "The team worked in five markets.", [geography_doc()], QUERY, "en"
    )
    assert RULE in restored and len(restored) <= 3
    assert "Singapore" in final and "headquarters" in final


@pytest.mark.parametrize("accepted", [True, False])
def test_actual_final_restored_text_requires_independent_verification(accepted):
    verifier = Mock()
    verifier.invoke.return_value = critic_report(is_grounded=accepted)
    repair = Mock()
    repair.invoke.side_effect = ValueError("Synthetic repair failure")
    llm = Mock()
    llm.with_structured_output.side_effect = lambda schema: (
        verifier if issubclass(schema, CriticReport) else repair
    )
    state = {
        "query": QUERY,
        "original_query": QUERY,
        "answer": "The team worked in five markets.",
        "context_documents": [geography_doc()],
        "agent_type": "professional",
        "user_language": "en",
    }
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(state)
    if accepted:
        assert result["grounding_checked"]
        final = result["answer"]
        actual = reviewed_answer(verifier.invoke.call_args.args[0][-1].content)
        assert actual == final and "Singapore" in final
        assert verifier.invoke.call_count == 1
    else:
        assert not result["grounding_checked"]
        assert "Singapore" not in result["answer"]
