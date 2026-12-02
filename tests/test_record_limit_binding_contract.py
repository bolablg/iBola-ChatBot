"""Registered boundary wording supplies identities, never semantic approvals."""

from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator

from app.graph.answer_agents import (
    KnowledgeBaseCritic,
    _assessment_claim,
    _bound_critic_schema,
    _coverage_identity,
    collect_rendered_limits,
)
from app.graph.prompts import EXPERIENCE_RECORD_LIMIT_TEMPLATES
from app.graph.state import CriticReport, RenderedLimit
from tests.review_fixtures import scripted_review


@pytest.mark.parametrize(
    "status", ["accurate", "inaccurate", "disputed", "unsupported"]
)
def test_native_bound_claims_fix_identity_but_leave_verdict_independent(status):
    limits = (
        RenderedLimit("A rendered sentence", "funding period"),
        RenderedLimit("A different rendered sentence", "approval scope"),
    )
    wire = _bound_critic_schema(limits).provider_json_schema()
    claim = Draft202012Validator(wire["$defs"]["ClaimAssessment"])
    coverage = Draft202012Validator(wire["$defs"]["QuestionCoverage"])
    for ref, limit in enumerate(limits, 1):
        value = {
            "claim": _assessment_claim(limit),
            "kind": "evidence_limit",
            "status": status,
            "unknown_ref": ref,
            "evidence_refs": [],
            "explanation": "Independent source assessment",
        }
        assert claim.is_valid(value)
        assert not claim.is_valid({**value, "unknown_ref": 3 - ref})
        assert not claim.is_valid({**value, "claim": limit.sentence})
        row = {
            "requirement": _coverage_identity(limit),
            "resolution": "explicit_unknown",
            "unknown_ref": ref,
        }
        assert coverage.is_valid(row)
        assert not coverage.is_valid({**row, "unknown_ref": 3 - ref})
        assert not coverage.is_valid({**row, "requirement": "Other requirement"})


def test_native_bound_schema_is_request_local_and_empty_limits_cannot_be_referenced():
    from concurrent.futures import ThreadPoolExecutor

    topics = ["Topic " + str(i) for i in range(12)]

    def build(topic):
        return _bound_critic_schema((RenderedLimit("Rendered " + topic, topic),))

    with ThreadPoolExecutor(max_workers=4) as pool:
        schemas = list(pool.map(build, topics))
    for topic, schema in zip(topics, schemas):
        wire = schema.provider_json_schema()
        claims = wire["$defs"]["ClaimAssessment"]["anyOf"]
        values = [
            b["properties"]["claim"]["enum"]
            for b in claims
            if b["properties"]["kind"]["enum"] == ["evidence_limit"]
        ]
        assert values == [
            [_assessment_claim(RenderedLimit("Rendered " + topic, topic))]
        ]
    empty = _bound_critic_schema(()).provider_json_schema()
    assert all(
        b["properties"]["kind"]["enum"] != ["evidence_limit"]
        for b in empty["$defs"]["ClaimAssessment"]["anyOf"]
    )
    assert all(
        b["properties"]["resolution"]["enum"] != ["explicit_unknown"]
        for b in empty["$defs"]["QuestionCoverage"]["anyOf"]
    )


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
