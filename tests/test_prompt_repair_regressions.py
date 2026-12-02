"""Scoped wording, coverage data and local work must preserve the quality gates."""

import json
import re
from html import unescape
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from app.graph.answer_agents import KnowledgeBaseCritic
from app.graph.answer_context import coverage_rules, question_context, violation_context
from app.graph.prompts import CRITIC_COVERAGE_LABEL_DESCRIPTION
from app.graph.state import CriticReport, GeneratedAnswer, RenderedLimit
from app.services import evidence_policy
from app.services.evidence_policy import (
    constraint_failures,
    preserve_requested_evidence,
)
from app.settings import LLMSettings
from pipeline.chunker import IntelligentChunker
from tests.review_fixtures import critic_report


def test_policy_coverage_identity_is_stable_without_synthesizing_approval():
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.return_value = critic_report()
    critic = KnowledgeBaseCritic(llm, "Selected evidence", 1)
    policy = RenderedLimit("The records do not establish reporting authority.")
    topic = RenderedLimit(
        "The records do not establish a launch budget.", "launch budget"
    )
    labels = []
    for limits in ((policy,), (topic, policy)):
        result = critic.review(
            question="What authority?",
            answer="\n\n".join(x.sentence for x in limits),
            original_answer="",
            constraints="none",
            rendered_limits=limits,
        )
        text = invoke.call_args.args[0][-1].content
        data = json.loads(
            unescape(
                re.search(r"<rendered_limits>(.*?)</rendered_limits>", text, re.S)[1]
            )
        )
        labels.append(data[-1]["coverage_requirement"])
        assert result.is_complete is False
        assert not critic.approves(result)
    assert labels[0] == labels[1]
    assert data[0]["coverage_requirement"] == "launch budget"
    for i, item in enumerate(data, 1):
        identity = item["assessment_identity"]
        assert set(identity) == {"claim", "kind", "unknown_ref"}
        assert identity["kind"] == "evidence_limit" and identity["unknown_ref"] == i
        assert re.search(r"do(?:es)? not establish", identity["claim"])


def test_reconciliation_facet_retains_its_own_access_evidence():
    source = "90_website_canon_llms_full.txt"
    corpus = IntelligentChunker().chunk_document(
        (Path(__file__).resolve().parents[1] / "data" / source).read_text(),
        {"source": source},
    )
    query = "Reconcile conflicting metric definitions and explain access safeguards"
    selected = evidence_policy.supplement_facets(
        SimpleNamespace(documents=corpus), query, []
    )
    protected = evidence_policy.retained_facet_indices(selected, query)
    assert any(
        selected[i].metadata.get("required_facet") == "metrics_reconciliation_access"
        and "existing Google Cloud IAM permissions" in selected[i].page_content
        for i in protected
    )
    unrelated = evidence_policy.supplement_facets(
        SimpleNamespace(documents=corpus), "Describe platform access roles", []
    )
    assert not any(
        d.metadata.get("required_facet") == "metrics_reconciliation_access"
        for d in unrelated
    )

    scoped = evidence_policy.supplement_facets(
        SimpleNamespace(documents=corpus),
        "Describe MongoDB CDC metric definition conflicts and access safeguards",
        [],
    )
    assert not any(
        d.metadata.get("required_facet") == "metrics_reconciliation_access"
        for d in scoped
    )


@pytest.fixture
def operating_docs():
    data = json.loads(
        (Path(__file__).parent / "fixtures/management_scope_preflight.json").read_text()
    )
    docs = evidence_policy.prepare_evidence(
        [
            Document(
                page_content=e["content_preview"],
                metadata={**e, "section_header": e["section"]},
            )
            for e in data["evidence"]
        ],
        data["question"],
    )
    source = "90_website_canon_llms_full.txt"
    docs.extend(
        d
        for d in IntelligentChunker().chunk_document(
            (Path(__file__).resolve().parents[1] / "data" / source).read_text(),
            {"source": source},
        )
        if d.metadata.get("section_header")
        == "Scaling the data organization for multi-country growth"
    )
    return docs


@pytest.mark.parametrize(
    "phrase",
    [
        "the data function's operating model",
        "the data function’s operating model",
        "the operating model for the data function",
        "the operating model specifically for the data function",
        "the operating model solely for the data function",
        "the operating model exclusively for the data function",
        "the operating model only for the data function",
        "the operating model, specifically for the data function",
    ],
)
def test_explicit_singular_data_function_scope_accepts_possessive_wording(
    operating_docs, phrase
):
    assert "operating_model_data_function_scope_missing" not in constraint_failures(
        f"Bolaji designed {phrase}.", operating_docs, "What did he establish?"
    )


@pytest.mark.parametrize(
    "phrase",
    [
        "the company-wide data function's operating model",
        "the data function's company-wide operating model",
        "the data function’s enterprise-wide operating model",
        "the data function's operating models",
        "multiple operating models specifically for the data function",
        "the operating model specifically for the data function for the whole company",
        "the data function’s operating model for the whole company",
        "the data function’s operating model across the entire organization",
        "the data function's two operating models",
        "multiple operating models for the data function",
        "operating models. He also designed the data function's operating model",
    ],
)
def test_possessive_scope_does_not_cleanse_broader_or_multiple_claims(
    operating_docs, phrase
):
    assert "operating_model_data_function_scope_missing" in constraint_failures(
        f"Bolaji designed {phrase}.", operating_docs, "What did he establish?"
    )


def test_model_question_keeps_latest_request_and_reference_resolution_distinct():
    state = {
        "original_query": "What measurements are documented for those systems?",
        "query": "Measurements for real-time processing",
        "chat_history": [("Describe batch and streaming systems", "Unsupported claim")],
    }
    raw_scope = evidence_policy.request_scope(state)
    data = json.loads(question_context(state, []))
    assert data["latest_request"] == state["original_query"]
    assert data["resolved_query"] == ""
    assert data["reference_question"] == state["chat_history"][0][0]
    assert data["conversation_coverage"][0]["answer"] == "Unsupported claim"
    assert "Unsupported claim" not in json.dumps(data["coverage_rules"])
    assert evidence_policy.request_scope(state) == raw_scope
    state["original_query"] = state["query"] = "What languages does Bolaji speak?"
    assert json.loads(question_context(state, []))["reference_question"] == ""


def test_coverage_hints_require_exact_source_section_and_support():
    rules = {
        "required_details": [
            {
                "id": "example_facet",
                "description": "Keep the documented population.",
                "query_pattern": "(?i)population",
                "sources": ["example.txt"],
                "section_pattern": "^Measured population$",
                "support_pattern": "participant count",
            }
        ]
    }
    doc = Document(
        page_content="The participant count is recorded with its scope.",
        metadata={"source": "example.txt", "section_header": "Measured population"},
    )
    with patch("app.graph.answer_context.policy_data", return_value=rules):
        hints = coverage_rules([doc], "What population?")
        assert hints[0]["evidence_refs"] == [1]
        assert hints[0]["supporting_text"] == [
            {
                "evidence_ref": 1,
                "text": doc.page_content,
                "matched_text": "participant count",
            }
        ]
        for change in (
            {"source": "unrelated.txt"},
            {"section_header": "Another section"},
            {"evidence_type": "pending_confirmation"},
        ):
            wrong = doc.model_copy(update={"metadata": {**doc.metadata, **change}})
            assert coverage_rules([wrong], "What population?") == []
        assert coverage_rules([doc], "What budget?") == []
        wrong = doc.model_copy(update={"page_content": "No selected supporting text"})
        assert coverage_rules([wrong], "What population?") == []


def test_preservation_rechecks_each_changed_answer_but_caches_identical_text():
    rule = {
        "id": "example_detail",
        "sources": ["example.txt"],
        "restore_quote": {
            "language": "en",
            "pattern": "A supported detail",
            "label": "Detail",
        },
    }
    doc = Document(
        page_content="A supported detail",
        metadata={"source": "example.txt", "section_header": "Example"},
    )
    examined = []

    def check(answer, documents, query):
        examined.append(answer)
        return [] if "A supported detail" in answer else ["example_detail"]

    with (
        patch.object(
            evidence_policy,
            "policy_data",
            return_value={"required_details": [rule] * 4},
        ),
        patch.object(evidence_policy, "constraint_failures", side_effect=check),
    ):
        result, restored = preserve_requested_evidence(
            "Known fact.", [doc], "detail", "English"
        )
    assert restored == ["example_detail"]
    assert "A supported detail" in result
    assert examined == ["Known fact.", result]


def test_wire_label_description_preserves_strict_local_validation():
    wire = CriticReport.provider_json_schema()
    for branch in wire["$defs"]["QuestionCoverage"]["anyOf"]:
        assert (
            branch["properties"]["requirement"]["description"]
            == CRITIC_COVERAGE_LABEL_DESCRIPTION
        )
    with pytest.raises(ValueError):
        GeneratedAnswer(answer="", unknown_details=("Was a launch budget documented?",))
    with pytest.raises(ValueError):
        GeneratedAnswer(answer="", unknown_details=("x" * 181,))


def test_constraint_excerpt_keeps_qualifiers_and_excludes_pending_sources():
    source = (
        "It is not confirmed whether he personally operated Tool Cedar in production."
    )
    doc = Document(page_content=source)
    policy = {
        "assertion_rules": [
            {
                "id": "example_constraint",
                "description": "The operation needs explicit support.",
                "support_pattern": "personally operated Tool Cedar in production",
            }
        ]
    }
    with patch("app.graph.answer_context.policy_data", return_value=policy):
        data = json.loads(violation_context(["example_constraint"], [doc]))
        assert data[0]["supporting_text"] == [{"evidence_ref": 1, "text": source}]
        pending = doc.model_copy(
            update={"metadata": {"evidence_type": "pending_confirmation"}}
        )
        assert (
            json.loads(violation_context(["example_constraint"], [pending]))[0][
                "supporting_text"
            ]
            == []
        )


def test_writer_thinking_override_preserves_other_role_configuration():
    settings = LLMSettings(
        default_thinking_level="low", generation_thinking_level="medium"
    )
    assert settings.thinking_parameters(generation=True) == {"thinking_level": "medium"}
    assert settings.thinking_parameters() == {"thinking_level": "low"}
    assert settings.routing_parameters() == {"thinking_level": "low"}
    assert settings.verifier_parameters()["thinking_level"] == "low"


@pytest.mark.parametrize(
    "record", ["His records", "The sources", "The evidence", "The documentation"]
)
@pytest.mark.parametrize("verb", ["add", "address", "describe"])
def test_record_boundary_verbs_are_epistemic_only(record, verb):
    subject = "Spark Structured Streaming"
    answer = (
        f"{record} also do not {verb} personal production experience for {subject}."
    )
    assert evidence_policy.documentation_limits(answer, [subject]) == []
    assert evidence_policy.documentation_limits(
        f"He does not {verb} personal production experience for {subject}.", [subject]
    ) == [subject]


def test_record_boundary_does_not_clear_a_neighboring_unproved_operation():
    tool = "Spark Structured Streaming"
    answer = f"His records do not add personal production experience for {tool}. He personally operated {tool} in production."
    docs = [Document(page_content=f"Tool inventory: {tool}.")]
    failures = constraint_failures(
        answer,
        docs,
        f"Which tools did he personally operate in production, including {tool}?",
    )
    assert any(
        code.startswith("requested_personal_production_scope:") for code in failures
    )


def test_record_limit_cannot_satisfy_an_explicit_confirmed_absence():
    doc = Document(
        page_content="Bolaji has no Kafka experience at all.",
        metadata={
            "source": "20_owner_confirmed_production_scope.txt",
            "evidence_type": "candidate_confirmed",
        },
    )
    assert evidence_policy.confirmed_non_use([doc])
    assert evidence_policy.experience_resolution_failures(
        "His records do not add personal production experience for Kafka.",
        [doc],
        ["Kafka"],
    ) == ["Kafka"]


@pytest.mark.parametrize(
    "status", ["accurate", "inaccurate", "disputed", "unsupported"]
)
def test_wire_claim_variants_preserve_judgment_but_reject_invalid_bindings(status):
    from jsonschema import Draft202012Validator

    schema = CriticReport.provider_json_schema()["$defs"]["ClaimAssessment"]
    validator = Draft202012Validator(schema)
    base = dict(
        claim="An assessed claim",
        kind="profile_fact",
        status=status,
        evidence_refs=[1],
        explanation="Source assessment",
        unknown_ref=0,
    )
    assert validator.is_valid(base)
    assert not validator.is_valid({**base, "unknown_ref": 1})
    assert not validator.is_valid({**base, "status": "not_applicable"})
    limit = {**base, "kind": "evidence_limit", "unknown_ref": 1}
    assert validator.is_valid(limit)
    assert not validator.is_valid({**limit, "unknown_ref": 0})
    assert not validator.is_valid(
        {k: v for k, v in limit.items() if k != "unknown_ref"}
    )
    assert not validator.is_valid({**limit, "status": "not_applicable"})
    nonfactual = {
        **base,
        "kind": "nonfactual",
        "status": "not_applicable",
        "evidence_refs": [],
    }
    assert validator.is_valid(nonfactual)
    assert not validator.is_valid({**nonfactual, "status": status})


def test_single_case_scope_cannot_remove_requested_or_unverified_context():
    source = "90_website_canon_llms_full.txt"
    corpus = IntelligentChunker().chunk_document(
        (Path(__file__).resolve().parents[1] / "data" / source).read_text(),
        {"source": source},
    )
    hub = Document(
        page_content="Separate platform access tiers.",
        metadata={
            "source": "13_gozem_internal_projects.txt",
            "section_header": "GOZEM DATA HUB - Central Data & AI Workspace",
        },
    )
    other = hub.model_copy(update={"metadata": {**hub.metadata, "source": "other.txt"}})
    question = "Describe one documented case reconciling conflicting metric definitions with access safeguards"
    docs = evidence_policy.supplement_facets(
        SimpleNamespace(documents=corpus), question, [hub, other]
    )
    original = list(docs)
    selected = evidence_policy.focused_case_context(docs, question)
    assert hub not in selected and other in selected
    assert docs == original and hub in docs
    for query in (
        question + " and a Data Hub detail",
        question + " and compare access safeguards",
        question.replace("one documented case", "two examples"),
        question.replace("one documented case", "a case"),
    ):
        assert evidence_policy.focused_case_context(docs, query) == docs
    protected = next(
        d
        for d in docs
        if d.metadata.get("required_facet") == "metrics_reconciliation_access"
    )
    for forged in (
        protected.model_copy(update={"page_content": "Missing actual support"}),
        protected.model_copy(
            update={"metadata": {**protected.metadata, "source": "other.txt"}}
        ),
    ):
        assert evidence_policy.focused_case_context([forged, hub], question) == [
            forged,
            hub,
        ]
    assert evidence_policy.focused_case_context([hub, other], question) == [hub, other]


@pytest.mark.parametrize(
    "query,expected",
    [
        ("What are his skills?", True),
        ("What are his skills?\nWhat are Bolaji's main professional skills?", True),
        ("Quelles sont ses compétences professionnelles ?", True),
        ("What other skills does he have?\nWhat are his skills?", False),
        ("Which tools support those skills?\nWhat are his skills?", False),
        ("What are his SQL skills?", False),
        ("What are his SQL skills?\nWhat are his skills?", False),
    ],
)
def test_broad_skills_facet_retains_only_the_requested_editorial_overview(
    query, expected
):
    source = "05_skills_and_tools.txt"
    corpus = IntelligentChunker().chunk_document(
        (Path(__file__).resolve().parents[1] / "data" / source).read_text(),
        {"source": source},
    )
    selected = evidence_policy.supplement_facets(
        SimpleNamespace(documents=corpus), query, []
    )
    protected = evidence_policy.retained_facet_indices(selected, query)
    assert (
        any(
            selected[i].metadata.get("required_facet")
            == "main_professional_capabilities"
            for i in protected
        )
        is expected
    )
    if expected:
        doc = next(
            selected[i]
            for i in protected
            if selected[i].metadata.get("required_facet")
            == "main_professional_capabilities"
        )
        assert doc.metadata["section_header"] == "CORE SKILLS AND CAPABILITIES:"
        wrong = doc.model_copy(
            update={
                "metadata": {
                    **doc.metadata,
                    "section_header": "LEADERSHIP & SOFT SKILLS:",
                }
            }
        )
        assert not evidence_policy.retained_facet_indices([wrong], query)


@pytest.mark.parametrize("language", ["English", "French"])
def test_requested_on_call_limit_is_registered_before_independent_review(language):
    doc = Document(
        page_content="Remote work is documented.",
        metadata={"source": "00_identity.txt"},
    )
    limits = []
    query = (
        "Quelles sont ses disponibilités pour les astreintes ?"
        if language == "French"
        else "What is confirmed about on-call willingness?"
    )
    answer, restored = preserve_requested_evidence(
        "Remote work is documented.", [doc], query, language, limit_sentences=limits
    )
    assert "on_call_willingness_unknown" in restored
    assert len(limits) == 1 and limits[0] in answer
    assert "on_call_willingness_unknown" not in constraint_failures(
        answer, [doc], query
    )


@pytest.mark.parametrize(
    "variant,accepted",
    [
        ("qualified", True),
        ("named_project", False),
        ("leading_location", False),
        ("inventory_only", False),
    ],
)
def test_independent_service_predicates_keep_affiliation_and_operation_proofs(
    variant, accepted
):
    source = "At Gozem, Bolaji personally designed and operated Pub/Sub and Dataflow in production for the MongoDB CDC pipeline. For the Gozem Data Hub, Bolaji personally designed and operated AWS EC2 in production. Bolaji personally set up an AWS S3 bucket in production. Bolaji personally operates an AWS S3 bucket in production."
    answer = "He also personally designed and operated AWS EC2 for the Gozem Data Hub, personally set up, read, wrote to, and operated an AWS S3 bucket in production on an ongoing basis (without a documented employer or project), chartered the Gozem Data Hub serving over 700 people, and cut Google Cloud costs by 42.57% in a single quarter."
    if variant == "named_project":
        answer = answer.replace(
            "without a documented employer or project", "for the Gozem Data Hub"
        )
    elif variant == "leading_location":
        answer = "At Gozem, " + answer
    elif variant == "inventory_only":
        source = "For the Gozem Data Hub, Bolaji personally designed and operated AWS EC2 in production. Tool inventory: AWS S3."
    failures = evidence_policy._request_scope_failures(
        answer,
        [Document(page_content=source)],
        "Which services did he personally design or operate in production?",
    )
    assert ("requested_personal_production_scope:aws s3" not in failures) is accepted
