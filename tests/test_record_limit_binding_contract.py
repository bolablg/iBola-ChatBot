"""Registered boundary wording supplies identities, never semantic approvals."""

from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator

from app.graph.answer_agents import KnowledgeBaseCritic, collect_rendered_limits
from app.graph.prompts import EXPERIENCE_RECORD_LIMIT_TEMPLATES
from app.graph.state import CriticReport, RenderedLimit
from tests.review_fixtures import scripted_review


@pytest.mark.parametrize("tool", ["Tool Cedar", "financial forecasting", "Service-v2"])
@pytest.mark.parametrize("language", ["en", "fr"])
def test_any_registered_subject_receives_a_boundary_identity(tool, language):
    sentence = EXPERIENCE_RECORD_LIMIT_TEMPLATES[language].format(tool=tool)
    assert collect_rendered_limits(sentence, language) == (RenderedLimit(sentence),)


def test_existing_structured_topics_keep_their_own_identities():
    sentence = "The retrieved evidence does not establish “scope” and “date”."
    limits = (RenderedLimit(sentence, "scope"), RenderedLimit(sentence, "date"))
    assert collect_rendered_limits(sentence, "en", limits) == limits


def test_unregistered_or_mixed_fact_text_does_not_become_a_boundary():
    assert (
        collect_rendered_limits(
            "His background does not add Tool Cedar experience.", "en"
        )
        == ()
    )
    limits = collect_rendered_limits(
        EXPERIENCE_RECORD_LIMIT_TEMPLATES["en"].format(
            tool="Tool Cedar. He operated Tool Birch"
        ),
        "en",
    )
    assert limits == (
        RenderedLimit(
            "The retrieved evidence does not establish personal production deployment of Tool Cedar."
        ),
    )
    assert all("He operated" not in limit.sentence for limit in limits)
    quoted = "He quoted a sentence: " + EXPERIENCE_RECORD_LIMIT_TEMPLATES["en"].format(
        tool="Tool Cedar"
    )
    assert collect_rendered_limits(quoted, "en") == ()


@pytest.mark.parametrize(
    "resolution,ref,valid",
    [
        ("supported_answer", 0, True),
        ("missing", 0, True),
        ("explicit_unknown", 1, True),
        ("explicit_unknown", 2, True),
        ("supported_answer", 2, False),
        ("missing", 1, False),
        ("explicit_unknown", 0, False),
        ("explicit_unknown", -1, False),
        ("supported_answer", True, False),
        ("explicit_unknown", True, False),
    ],
)
def test_coverage_native_grammar_matches_existing_reference_invariants(
    resolution, ref, valid
):
    schema = CriticReport.provider_json_schema()["$defs"]["QuestionCoverage"]
    validator = Draft202012Validator(schema)
    value = {
        "requirement": "Any requested topic",
        "resolution": resolution,
        "unknown_ref": ref,
    }
    assert validator.is_valid(value) is valid


def test_native_coverage_reference_is_required_in_every_branch():
    schema = CriticReport.provider_json_schema()["$defs"]["QuestionCoverage"]
    validator = Draft202012Validator(schema)
    for branch in schema["anyOf"]:
        assert "unknown_ref" in branch["required"]
        assert "default" not in branch["properties"]["unknown_ref"]
    assert not validator.is_valid({"requirement": "A topic", "resolution": "missing"})


@pytest.mark.parametrize("topic", ["launch budget", ""])
@pytest.mark.parametrize("mutation", [None, "claim", "coverage", "duplicate_mixed"])
def test_approval_is_bound_to_both_claim_and_coverage_identity(topic, mutation):
    sentence = "The retrieved evidence does not establish a launch budget."
    limit = RenderedLimit(sentence, topic)
    original = []
    correct = scripted_review(is_grounded=True)

    def response(messages, **kwargs):
        data = correct(messages).model_dump()
        if mutation == "claim":
            data["claims"][-1]["claim"] = "A different unsupported boundary"
        elif mutation == "coverage":
            data["question_coverage"][-1]["requirement"] = "different boundary"
        elif mutation == "duplicate_mixed":
            extra = dict(data["claims"][-1], claim="A different unsupported boundary")
            data["claims"].append(extra)
        report = CriticReport.model_validate(data)
        original.append(report.model_dump_json())
        return report

    llm = Mock()
    llm.with_structured_output.return_value.invoke.side_effect = response
    critic = KnowledgeBaseCritic(
        llm, "The selected record describes responsibilities.", 1
    )
    report = critic.review(
        question="What budget?",
        answer=sentence,
        original_answer=sentence,
        constraints="none",
        rendered_limits=(limit,),
    )
    assert critic.approves(report) is (mutation is None)
    if mutation:
        assert report.is_complete is False
        assert '"is_complete":true' in original[0]
