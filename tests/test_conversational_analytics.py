"""Conversational BI retrieves its implementation without inventing transcript work."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from app.graph.nodes import (
    _select_context_docs,
    generate_node,
    grade_documents_node,
    retrieve_node,
    verify_grounding_node,
)
from app.graph.state import BatchGradeResult, GeneratedAnswer
from app.services.evidence_policy import (
    constraint_failures,
    prepare_evidence,
    preserve_requested_evidence,
    retained_facet_indices,
    supplement_facets,
)
from pipeline.chunker import IntelligentChunker
from scripts.run_eval import check_facts, load_golden
from tests.prompt_fields import prompt_field
from tests.review_fixtures import review_sequence, scripted_review

ROOT = Path(__file__).resolve().parents[1]
FACET = "conversational_data_querying"


@pytest.fixture
def corpus():
    source = "90_website_canon_llms_full.txt"
    return IntelligentChunker().chunk_document(
        (ROOT / "data" / source).read_text(), {"source": source}
    )


@pytest.mark.parametrize(
    "question",
    [
        "what about conversational analytics ?",
        "Does Bolaji have conversational BI experience?",
        "What about conversational business intelligence?",
        "Does he have natural-language querying experience?",
        "Can he query business data using natural language?",
        "Can users ask questions of data in natural language?",
        "Et l’analytique conversationnelle ?",
        "Et la BI conversationnelle ?",
        "Peut-il interroger les données en langage naturel ?",
        "Does Bolaji have conversational BI experience? I mean querying business data, not sentiment analysis of call transcripts.",
        "What conversational BI experience does Bolaji have, and has he also analyzed support-call transcripts?",
        "What about conversational analytics? I mean querying business data, not sentiment analysis of call transcripts.",
        "Et la BI conversationnelle, pas l’analyse des transcriptions ?",
        "Has Bolaji analyzed call transcripts?\nAlso, does he have conversational BI experience?",
        "What about conversational analytics?\nI mean querying business data, not sentiment analysis of call transcripts.",
    ],
)
def test_business_querying_survives_retrieval_grading_and_context_budget(
    corpus, monkeypatch, question
):
    unrelated = [d for d in corpus if "MCP-enabled BigQuery" not in d.page_content][:8]
    search = Mock(documents=corpus)
    search.search.return_value = unrelated
    monkeypatch.setattr("app.graph.nodes._get_hybrid_search", lambda: search)
    state = {"query": question, "original_query": question}
    retrieved = retrieve_node(state)
    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = BatchGradeResult(
        relevant_indices=[]
    )
    monkeypatch.setattr("app.graph.nodes._get_llm", lambda **kwargs: model)
    graded = grade_documents_node({**state, **retrieved})
    context = _select_context_docs(graded["graded_documents"], question)

    assert len(context) == 1
    assert context[0].metadata["required_facet"] == FACET
    assert "MCP-enabled BigQuery integration in Claude" in context[0].page_content
    assert "existing Google Cloud IAM permissions" in context[0].page_content
    assert context[0].metadata["retrieval_method"] == "facet_lookup"
    # Facts stay in the original complete chunk, including its role context.
    assert any(context[0].page_content == d.page_content for d in corpus)
    assert "Data Director" in context[0].metadata["parent_context"]


@pytest.mark.parametrize(
    "question",
    [
        "What analytics has Bolaji done?",
        "What NLP or chatbot work has he done?",
        "What are Claude and MCP?",
        "Has he analyzed support-call transcripts for sentiment?",
        "What about conversational analytics of call transcripts?",
        "Does he analyze chatbot interactions or conversation summaries?",
        "Et l’analyse des transcriptions et des sentiments ?",
        # Keep explicit original intent when a normalization changes its meaning.
        "Analyze call transcripts for sentiment.\nconversational analytics",
    ],
)
def test_unrelated_and_transcript_intents_do_not_inherit_business_querying(
    corpus, question
):
    docs = supplement_facets(Mock(documents=corpus), question, [])
    assert not any(d.metadata.get("required_facet") == FACET for d in docs)


@pytest.mark.parametrize(
    "normalized",
    ["conversational BI", "Can he query business data using natural language?"],
)
def test_normalization_cannot_replace_original_transcript_intent(
    corpus, monkeypatch, normalized
):
    original = "Analyze call transcripts for sentiment."
    search = Mock(documents=corpus)
    search.search.return_value = []
    monkeypatch.setattr("app.graph.nodes._get_hybrid_search", lambda: search)
    state = {"original_query": original, "query": normalized}
    docs = retrieve_node(state)["documents"]
    assert not any(d.metadata.get("required_facet") == FACET for d in docs)
    scoped = supplement_facets(
        search,
        original + "\n" + normalized,
        [],
        protected_only=True,
        original_query=original,
    )
    assert not any(d.metadata.get("required_facet") == FACET for d in scoped)


@pytest.mark.parametrize("alteration", ["source", "section", "implementation"])
def test_protection_requires_the_actual_source_section_and_implementation(
    corpus, alteration
):
    question = "what about conversational analytics ?"
    original = next(d for d in corpus if "MCP-enabled BigQuery" in d.page_content)
    doc = original.model_copy(deep=True)
    if alteration == "source":
        doc.metadata["source"] = "unrelated.txt"
    elif alteration == "section":
        doc.metadata["section_header"] = "Another section"
    else:
        doc.page_content = doc.page_content.replace("MCP-enabled BigQuery", "Example")
    doc.metadata.update(required_facet=FACET, retain_requested_facet=True)

    assert supplement_facets(Mock(documents=[doc]), question, []) == []
    assert not retained_facet_indices([doc], question)
    assert original.metadata.get("required_facet") is None


def test_generation_recovery_and_overlapping_facets_keep_one_complete_chunk(corpus):
    question = (
        "For conversational analytics, how do metrics definitions and access work?"
    )
    search = Mock(documents=corpus)
    docs = supplement_facets(search, question, [], protected_only=True)
    docs = prepare_evidence(docs, question)
    context = _select_context_docs(docs, question)

    target = [d for d in context if "MCP-enabled BigQuery" in d.page_content]
    assert len(target) == 1
    assert len({d.page_content for d in context}) == len(context)
    assert retained_facet_indices(context, question)


def test_overlapping_facets_preserve_single_case_scope_before_deduplication(corpus):
    question = (
        "For conversational analytics, give one concrete case showing how metric "
        "definitions are reconciled and access permissions work."
    )
    hub = next(
        d for d in corpus if d.metadata["section_header"].startswith("Gozem Data Hub")
    )
    docs = supplement_facets(Mock(documents=corpus), question, [hub])
    context = _select_context_docs(prepare_evidence(docs, question), question)

    assert len(context) == 1
    assert "MCP-enabled BigQuery" in context[0].page_content
    assert not any(
        d.metadata["section_header"].startswith("Gozem Data Hub") for d in context
    )


@pytest.mark.parametrize(
    "normalized",
    [
        "What analytics work has Bolaji done?",
        "Has he analyzed support-call transcripts using conversational analytics?",
    ],
)
def test_generation_receives_full_evidence_despite_normalization(
    corpus, monkeypatch, normalized
):
    question = "what about conversational analytics ?"
    monkeypatch.setattr(
        "app.graph.nodes._get_hybrid_search", lambda: Mock(documents=corpus)
    )
    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = GeneratedAnswer(
        answer="Bolaji introduced governed natural-language access to enterprise data.",
        confidence=0.9,
    )
    monkeypatch.setattr("app.graph.nodes._get_llm", lambda **kwargs: model)

    result = generate_node(
        {
            "original_query": question,
            "query": normalized,
            "graded_documents": [],
            "user_language": "en",
        }
    )

    assert len(result["context_documents"]) == 1
    assert "MCP-enabled BigQuery" in result["context_documents"][0].page_content
    prompt = str(model.with_structured_output.return_value.invoke.call_args.args[0])
    assert "Selected senior users" in prompt
    assert "existing Google Cloud IAM permissions" in prompt


def test_golden_cases_reject_the_reported_denial_and_accept_scoped_evidence(corpus):
    denial = (
        "Bolaji's provided records do not document experience with conversational "
        "analytics. The retrieved evidence does not establish conversational "
        "analytics experience."
    )
    answer = (
        "Bolaji introduced an MCP-enabled BigQuery integration in Claude. Selected "
        "senior users could query enterprise data in natural language within their "
        "existing Google Cloud IAM permissions."
    )
    evidence = next(d for d in corpus if "MCP-enabled BigQuery" in d.page_content)
    result = {
        "grounding_checked": True,
        "agent_type": "professional",
        "evidence": [{**evidence.metadata, "content_preview": evidence.page_content}],
    }
    rows = load_golden(tags=["conversational_analytics"])
    assert len(rows) == 7
    for row in rows:
        if row["id"] == "conv-transcripts-en":
            assert not check_facts(answer, row, result=result)[0]
        else:
            assert not check_facts(denial, row, result=result)[0]
            assert check_facts(answer, row, result=result)[0]
            assert check_facts(
                answer.replace("MCP-enabled", "Model Context Protocol enabled"),
                row,
                result=result,
            )[0]


@pytest.mark.parametrize(
    "question",
    [
        "Does Bolaji have conversational BI experience?",
        "Can he query business data using natural language?",
        "Et l’analytique conversationnelle ?",
        "What conversational BI experience does he have, and has he also analyzed call transcripts?",
    ],
)
def test_conversational_integration_preserves_retrieved_access_boundary(
    corpus, question
):
    doc = next(d for d in corpus if "MCP-enabled BigQuery" in d.page_content)
    docs = prepare_evidence([doc], question)
    answer = (
        "Bolaji introduced an MCP-enabled BigQuery integration in Claude, allowing "
        "selected senior users to query enterprise data using natural language."
    )
    rule = "conversational_query_IAM_boundary_missing"
    assert rule in constraint_failures(answer, docs, question)

    restored, added = preserve_requested_evidence(answer, docs, question, "en")
    assert rule in added
    assert "existing Google Cloud IAM permissions" in restored
    assert "Selected senior users could query enterprise data" in restored
    assert rule not in constraint_failures(restored, docs, question)
    assert preserve_requested_evidence(restored, docs, question, "en") == (restored, [])

    # A named safeguard is required only with the matching retrieved record.
    assert preserve_requested_evidence(answer, [], question, "en") == (answer, [])
    for changed in [
        {"source": "unrelated.txt"},
        {"section_header": "Another section"},
        {"evidence_type": "interpretation"},
        {"evidence_type": "summary"},
        {"evidence_type": "pending_confirmation"},
    ]:
        wrong = doc.model_copy(deep=True)
        wrong.metadata.update(changed)
        assert rule not in constraint_failures(answer, [wrong], question)
    wrong = doc.model_copy(deep=True)
    wrong.page_content = wrong.page_content.replace(
        "MCP-enabled BigQuery", "Another tool"
    )
    assert rule not in constraint_failures(answer, [wrong], question)
    assert rule not in constraint_failures(
        answer, docs, "What about conversational analytics of call transcripts?"
    )


@pytest.mark.parametrize(
    "boundary",
    [
        "within their existing Google Cloud IAM permissions",
        "within their existing Google Cloud Identity and Access Management permissions",
    ],
)
def test_explicit_access_boundary_does_not_need_a_restoration(corpus, boundary):
    question = "what about conversational analytics ?"
    doc = next(d for d in corpus if "MCP-enabled BigQuery" in d.page_content)
    answer = (
        "Bolaji introduced an MCP-enabled BigQuery integration in Claude for "
        "selected senior users, " + boundary + "."
    )
    assert "conversational_query_IAM_boundary_missing" not in constraint_failures(
        answer, prepare_evidence([doc], question), question
    )


@pytest.mark.parametrize(
    "answer",
    [
        "Bolaji did not introduce a BigQuery integration in Claude.",
        "The BigQuery integration in Claude is not documented.",
        "The BigQuery integration in Claude was never implemented.",
        "I have insufficient information about a BigQuery integration in Claude.",
        "There is no evidence of a BigQuery integration in Claude.",
        "I don't have enough verified information about a BigQuery integration in Claude.",
        "Bolaji used BigQuery. Claude is also listed in the tool inventory.",
        "Bolaji used BigQuery and Claude independently.",
    ],
)
def test_access_restoration_does_not_activate_on_denials_or_separate_tools(
    corpus, answer
):
    question = "what about conversational analytics ?"
    doc = next(d for d in corpus if "MCP-enabled BigQuery" in d.page_content)
    assert "conversational_query_IAM_boundary_missing" not in constraint_failures(
        answer, prepare_evidence([doc], question), question
    )


@pytest.mark.parametrize("approved", [True, False])
def test_access_restoration_is_part_of_the_independently_reviewed_answer(
    corpus, monkeypatch, approved
):
    question = "Does Bolaji have conversational BI experience?"
    doc = next(d for d in corpus if "MCP-enabled BigQuery" in d.page_content)
    docs = prepare_evidence([doc], question)
    draft = "Bolaji introduced an MCP-enabled BigQuery integration in Claude."
    model = Mock()
    invoke = model.with_structured_output.return_value.invoke

    def unavailable(_messages):
        raise RuntimeError("No revision approval")

    invoke.side_effect = review_sequence(
        [scripted_review(is_grounded=approved), unavailable]
    )
    monkeypatch.setattr("app.graph.nodes._get_llm", lambda **kwargs: model)

    result = verify_grounding_node(
        {
            "query": question,
            "answer": draft,
            "context_documents": docs,
            "agent_type": "professional",
            "user_language": "en",
        }
    )

    messages = invoke.call_args_list[0].args[0]
    reviewed = prompt_field(messages[-1].content, "draft_answer")
    assert "existing Google Cloud IAM permissions" in reviewed
    assert result["grounding_checked"] is approved
    if approved:
        assert result["answer"] == reviewed
    else:
        assert result["answer"] != reviewed
