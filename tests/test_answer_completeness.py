"""Requested language details retain proof without altering capability answers."""

from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from app.graph.answer_completeness import (
    preserve_primary_language,
    preserve_requested_degrees,
)
from tests.review_fixtures import critic_report, reviewed_answer


@pytest.fixture
def primary_language_doc():
    return Document(
        page_content="CORE SKILLS\nPrimary programming language: Rust\nAdvanced SQL.",
        metadata={"source": "skills.txt"},
    )


@pytest.mark.parametrize(
    "query,language,expected",
    [
        (
            "What programming language does he use?",
            "en",
            "primary programming language is Rust",
        ),
        ("Quel langage de programmation utilise-t-il ?", "fr", "principal est Rust"),
        (
            "What are the candidate's programming languages?",
            "English",
            "primary programming language is Rust",
        ),
        (
            "What is the primary programming language?",
            "en",
            "primary programming language is Rust",
        ),
        (
            "What are his programming languages?",
            "en",
            "primary programming language is Rust",
        ),
        (
            "What is his main programming language?",
            "en",
            "primary programming language is Rust",
        ),
        (
            "Quel est son langage de programmation principal ?",
            "fr",
            "programmation principal est Rust",
        ),
        (
            "Quel est son principal langage de programmation ?",
            "French",
            "programmation principal est Rust",
        ),
        (
            "Quels langages de programmation utilise-t-il ?",
            "fr",
            "programmation principal est Rust",
        ),
    ],
)
def test_restores_explicit_primary_language_and_is_idempotent(
    primary_language_doc, query, language, expected
):
    result, changed = preserve_primary_language(
        "Advanced SQL.", [primary_language_doc], query, language
    )
    assert changed and expected in result
    repeated, changed = preserve_primary_language(
        result, [primary_language_doc], query, language
    )
    assert repeated == result and not changed


@pytest.mark.parametrize(
    "query",
    [
        "Does he use SQL?",
        "What languages does he speak?",
        "Describe his leadership skills.",
        "What are the candidate's key skills?",
        "Summarize the core competencies.",
        "What are his top skills?",
        "What are his main skills?",
        "What are his skills?",
        "What skills does he have?",
        "Quelles sont ses compétences ?",
        "Quelles sont ses compétences clés ?",
        "Which technologies support the leadership skills just listed?",
    ],
)
def test_narrow_or_spoken_language_queries_are_unchanged(primary_language_doc, query):
    assert preserve_primary_language(
        "Advanced SQL.", [primary_language_doc], query, "en"
    ) == ("Advanced SQL.", False)


def test_does_not_infer_primary_from_unordered_tool_list():
    doc = Document(page_content="Tools: Rust, SQL, R.")
    assert preserve_primary_language(
        "Advanced SQL.", [doc], "What are his programming languages?", "en"
    ) == ("Advanced SQL.", False)


def test_conflicting_primary_fields_cause_abstention(primary_language_doc):
    other = Document(page_content="Primary programming language: Julia")
    assert preserve_primary_language(
        "Advanced SQL.",
        [primary_language_doc, other],
        "What are his programming languages?",
        "en",
    ) == ("Advanced SQL.", False)


def test_already_mentioned_language_is_not_duplicated(primary_language_doc):
    answer = "Rust and advanced SQL."
    assert preserve_primary_language(
        answer, [primary_language_doc], "What are his programming languages?", "en"
    ) == (answer, False)


@pytest.mark.parametrize("verifier_drops_language", [False, True])
def test_final_verifier_correction_remains_final(
    primary_language_doc, verifier_drops_language
):
    from app.graph.nodes import verify_grounding_node

    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = critic_report(
        is_grounded=not verifier_drops_language,
        issues=["another claim"] if verifier_drops_language else [],
    )
    state = {
        "query": "What are his programming languages?",
        "answer": "Advanced SQL.",
        "context_documents": [primary_language_doc],
        "agent_type": "professional",
        "user_language": "en",
        "reasoning_steps": [],
        "confidence": 0.9,
    }
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(state)
    messages = llm.with_structured_output.return_value.invoke.call_args_list[0].args[0]
    answer_to_verify = reviewed_answer(messages[-1].content)
    assert "Rust" in answer_to_verify
    if verifier_drops_language:
        assert "Rust" not in result["answer"]
        assert all(
            step.action != "primary_language_preserved"
            for step in result["reasoning_steps"]
        )
    else:
        assert "Rust" in result["answer"]
        assert result["reasoning_steps"][-1].action == "primary_language_preserved"


def test_restores_requested_retrieved_degree_and_removes_false_refusal():
    document = Document(
        page_content=(
            "MASTER OF SCIENCE IN STATISTICS - ICMPA UNESCO Chair "
            "(2015 - 2018)\nCredential status: completed.\nGrade: Distinction.\n"
            "BACHELOR IN STATISTICS & ECONOMETRICS - University (2010 - 2013)"
            "\nCredential status: completed.\nGrade: Good."
        ),
        metadata={"source": "06_education.txt"},
    )
    answer = (
        "Bolaji's last role was Data Director. I don't have details on the "
        "specific degree he holds, but I can tell you about his projects."
    )
    result, changed = preserve_requested_degrees(
        answer,
        [document],
        "What was his last role and what degree does he hold?",
        "en",
    )
    assert changed
    assert "Master Of Science In Statistics" in result
    assert "I don't have details" not in result
    repeated, changed = preserve_requested_degrees(
        result, [document], "What degree does he hold?", "en"
    )
    assert repeated == result and not changed


@pytest.mark.parametrize(
    "answer",
    [
        "Bolaji holds an MSc in Statistics.",
        "Bolaji holds an M.Sc. in Statistics.",
        "Bolaji holds a Master of Science (MSc) in Statistics.",
        "Bolaji holds an MSc (Statistics).",
        "Bolaji holds a master's degree in statistics.",
        "Bolaji est titulaire d’un master en statistique.",
        "Bolaji holds a **Master of Science in Statistics**.",
    ],
)
def test_equivalent_degree_names_are_not_appended_again(answer):
    document = Document(
        page_content="MASTER OF SCIENCE IN STATISTICS - University\nCredential status: completed."
    )
    result, changed = preserve_requested_degrees(
        answer, [document], "What master's degree does he hold?", "en"
    )
    assert (result, changed) == (answer, False)


@pytest.mark.parametrize(
    "answer",
    [
        "He holds an MSc in mathematics.",
        "He studied statistics.",
        "He holds a bachelor's degree in statistics.",
    ],
)
def test_degree_alias_matching_requires_the_same_level_and_subject(answer):
    document = Document(
        page_content="MASTER OF SCIENCE IN STATISTICS - University\nCredential status: completed."
    )
    result, changed = preserve_requested_degrees(
        answer, [document], "What master's degree does he hold?", "en"
    )
    assert changed
    assert "Master Of Science In Statistics" in result


def test_degree_level_and_plural_requests_select_retrieved_degrees():
    document = Document(
        page_content=(
            "MASTER OF SCIENCE IN STATISTICS - University\nCredential status: completed.\n"
            "---\nBACHELOR IN STATISTICS & ECONOMETRICS - University\nCredential status: completed."
        ),
        metadata={"source": "06_education.txt"},
    )
    bachelor, changed = preserve_requested_degrees(
        "He studied at the university.",
        [document],
        "What bachelor's degree did he earn?",
        "en",
    )
    assert changed and "Bachelor In Statistics & Econometrics" in bachelor
    qualifications, changed = preserve_requested_degrees(
        "He studied at the university.",
        [document],
        "What qualifications does he hold?",
        "en",
    )
    assert changed and "Master Of Science In Statistics" in qualifications
    assert "Bachelor In Statistics & Econometrics" in qualifications

    bachelor_degrees, changed = preserve_requested_degrees(
        "He studied at the university.",
        [document],
        "What bachelor's degrees did he earn?",
        "en",
    )
    assert changed and "Bachelor In Statistics & Econometrics" in bachelor_degrees
    assert "Master Of Science In Statistics" not in bachelor_degrees


def test_degree_without_completion_evidence_is_not_asserted():
    document = Document(
        page_content=(
            "MASTER OF SCIENCE IN STATISTICS - University\n"
            "Credential status: in progress.\nGPA: 3.5."
        ),
        metadata={"source": "education.txt"},
    )
    answer = "The degree is not listed."
    assert preserve_requested_degrees(
        answer, [document], "What degree does he hold?", "en"
    ) == (answer, False)


def test_completion_status_cannot_leak_from_adjacent_degree_heading():
    document = Document(
        page_content=(
            "MASTER OF SCIENCE IN STATISTICS - University\n"
            "Credential status: in progress.\n"
            "BACHELOR IN STATISTICS & ECONOMETRICS - University\n"
            "Credential status: completed."
        ),
        metadata={"source": "education.txt"},
    )
    answer, changed = preserve_requested_degrees(
        "He studied at the university.",
        [document],
        "What master's degree did he earn?",
        "en",
    )
    assert not changed and answer == "He studied at the university."


@pytest.mark.parametrize(
    "adjacent_heading",
    [
        "BACHELOR OF SCIENCE IN BIOLOGY",
        "BSc IN BIOLOGY",
        "DOCTORAL DEGREE IN BIOLOGY",
    ],
)
def test_completion_status_cannot_leak_from_unrecognized_credential_heading(
    adjacent_heading,
):
    document = Document(
        page_content=(
            "MASTER OF SCIENCE IN STATISTICS - University\n"
            "Credential status: in progress.\n"
            f"{adjacent_heading} - Another University\n"
            "Credential status: completed."
        ),
        metadata={"source": "education.txt"},
    )
    answer, changed = preserve_requested_degrees(
        "He studied at the university.",
        [document],
        "What master's degree did he earn?",
        "en",
    )
    assert not changed and answer == "He studied at the university."


def test_degree_completion_does_not_override_verifier_correction():
    from app.graph.nodes import verify_grounding_node
    from app.graph.state import CriticReport, GeneratedAnswer

    document = Document(
        page_content=(
            "MASTER OF SCIENCE IN STATISTICS - University\n"
            "Credential status: completed.\nGrade: Distinction."
        ),
        metadata={"source": "06_education.txt"},
    )
    revision = "He holds a Master of Science in Statistics from University."
    critic = Mock()
    critic.invoke.side_effect = [
        critic_report(is_grounded=False, issues=["Unsupported doctoral degree"]),
        critic_report(is_grounded=True),
    ]
    reviser = Mock()
    reviser.invoke.return_value = GeneratedAnswer(answer=revision)
    llm = Mock()
    llm.with_structured_output.side_effect = {
        CriticReport: critic,
        GeneratedAnswer: reviser,
    }.__getitem__
    state = {
        "query": "What degree does he hold?",
        "answer": "He holds a doctoral degree in Statistics.",
        "context_documents": [document],
        "agent_type": "professional",
        "user_language": "en",
        "reasoning_steps": [],
        "confidence": 0.9,
    }
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(state)
    assert result["grounding_checked"] is True
    assert result["answer"] == revision
    assert "doctoral" not in result["answer"]
    assert critic.invoke.call_count == 2
    reviser.invoke.assert_called_once()
    assert reviewed_answer(critic.invoke.call_args.args[0][-1].content) == revision
    assert [
        step.action
        for step in result["reasoning_steps"]
        if step.node in {"critic", "reviser"}
    ] == ["rejected", "revised", "revision_approved"]


def test_does_not_add_degrees_when_not_requested_or_not_retrieved():
    document = Document(
        page_content="MASTER OF SCIENCE IN STATISTICS - University",
        metadata={"source": "06_education.txt"},
    )
    assert preserve_requested_degrees(
        "He led the analytics team.", [document], "What was his last role?", "en"
    ) == ("He led the analytics team.", False)
    assert preserve_requested_degrees(
        "I don't know his degree.", [], "What degree does he hold?", "en"
    ) == ("I don't know his degree.", False)


def test_degree_abbreviations_both_levels_and_unsupported_level():
    document = Document(
        page_content=(
            "MASTER OF SCIENCE IN STATISTICS - University\n"
            "Credential status: completed.\n"
            "BACHELOR IN STATISTICS & ECONOMETRICS - University\n"
            "Credential status: completed."
        ),
        metadata={"source": "education.txt"},
    )
    bachelor, changed = preserve_requested_degrees(
        "The credentials are available.", [document], "What BSc does he hold?", "en"
    )
    assert changed and "Bachelor In Statistics & Econometrics" in bachelor
    assert "Master Of Science In Statistics" not in bachelor

    both, changed = preserve_requested_degrees(
        "The credentials are available.",
        [document],
        "What are his bachelor's and master's degrees?",
        "en",
    )
    assert changed and "Bachelor In Statistics & Econometrics" in both
    assert "Master Of Science In Statistics" in both

    both_universities, changed = preserve_requested_degrees(
        "The credentials are available.",
        [document],
        "What MSc degrees did he earn at both universities?",
        "en",
    )
    assert changed and "Master Of Science In Statistics" in both_universities
    assert "Bachelor In Statistics & Econometrics" not in both_universities

    bachelor_and_doctorate, changed = preserve_requested_degrees(
        "I don't have evidence of a PhD degree.",
        [document],
        "What BSc and PhD does he hold?",
        "en",
    )
    assert changed and "Bachelor In Statistics & Econometrics" in bachelor_and_doctorate
    assert "Master Of Science In Statistics" not in bachelor_and_doctorate
    assert "I don't have evidence of a PhD degree." in bachelor_and_doctorate

    broad_with_doctorate_disclaimer, changed = preserve_requested_degrees(
        "I don't have evidence of a PhD degree.",
        [document],
        "What degrees does he hold?",
        "en",
    )
    assert (
        changed
        and "Bachelor In Statistics & Econometrics" in broad_with_doctorate_disclaimer
    )
    assert "I don't have evidence of a PhD degree." in broad_with_doctorate_disclaimer

    doctoral, changed = preserve_requested_degrees(
        "The credentials are available.",
        [document],
        "What doctorate does he hold?",
        "en",
    )
    assert not changed and doctoral == "The credentials are available."
