"""Real compiled graph transitions with scripted SDK and in-memory retrieval."""

import pytest

from app.graph.prompts import OUT_OF_SCOPE_ANSWERS
from app.graph.state import (
    BatchGradeResult,
    CriticReport,
    GeneratedAnswer,
    GuardrailScoring,
    QueryRewrite,
)
from app.graph.workflow import create_rag_workflow
from tests.review_fixtures import critic_report, reviewed_answer

pytestmark = pytest.mark.integration

BASE_PATH = ["guardrail", "condense_query", "retrieve", "grade_documents"]
FINAL_PATH = ["generate", "verify_grounding"]
RETRY_PATH = ["rewrite_query", "retrieve", "grade_documents"]


def run_graph(query, **overrides):
    state = {
        "query": query,
        "chat_history": [],
        "session_id": "graph-test",
        "user_language": "en",
        "retrieval_attempts": 0,
        "max_retrieval_attempts": 2,
        "reasoning_steps": [],
        "redirect_count": 0,
        **overrides,
    }
    path = []
    result = None
    for mode, event in create_rag_workflow().stream(
        state, config={"recursion_limit": 20}, stream_mode=["updates", "values"]
    ):
        if mode == "updates":
            path.extend(event)
        else:
            result = event
    return path, result


def routing(**overrides):
    return GuardrailScoring(
        score=90, category="professional", reasoning="Scripted routing", **overrides
    )


def test_compiled_graph_delivers_exact_verified_draft(grounded_workflow):
    record, script = grounded_workflow
    path, result = run_graph(record.question)
    assert path == BASE_PATH + FINAL_PATH
    assert result["answer"] == record.answer
    assert result["grounding_checked"] is True
    assert result["confidence"] == 0.9
    assert result["context_documents"][0].page_content == record.document.page_content
    assert result["retrieval_attempts"] == 1
    assert reviewed_answer(script.calls[-1]["contents"]) == record.answer
    assert not any(
        s.action in {"error", "fallback", "warning"} for s in result["reasoning_steps"]
    )


def test_compiled_graph_rewrites_after_low_relevance(scripted_sdk, workflow_record):
    r = workflow_record
    rewrite = "Find the Lumen test record"
    scripted_sdk(
        [
            (GuardrailScoring, routing()),
            (BatchGradeResult, BatchGradeResult(relevant_indices=[])),
            (QueryRewrite, QueryRewrite(rewritten_query=rewrite)),
            (BatchGradeResult, BatchGradeResult(relevant_indices=[0])),
            (GeneratedAnswer, GeneratedAnswer(answer=r.answer, confidence=0.9)),
            (CriticReport, critic_report()),
        ]
    )
    path, result = run_graph(r.question)
    assert path == BASE_PATH + RETRY_PATH + FINAL_PATH
    assert [c.args[0] for c in r.search.search.call_args_list] == [r.question, rewrite]
    assert result["retrieval_attempts"] == 2
    assert result["answer"] == r.answer
    assert result["grounding_checked"] is True


def test_compiled_graph_exhausts_empty_retrieval_without_releasing_draft(
    scripted_sdk, workflow_record
):
    r = workflow_record
    r.search.search.return_value = []
    script = scripted_sdk(
        [
            (GuardrailScoring, routing()),
            (QueryRewrite, QueryRewrite(rewritten_query="Find the Lumen test record")),
        ]
    )
    path, result = run_graph(r.question)
    assert path == BASE_PATH + RETRY_PATH + FINAL_PATH
    assert result["retrieval_attempts"] == 2
    assert result["context_documents"] == []
    assert result["grounding_checked"] is False
    assert result["confidence"] == 0.0
    assert "verified information" in result["answer"]
    assert len(script.calls) == 2


def test_compiled_graph_redirect_never_retrieves(scripted_sdk, workflow_record):
    script = scripted_sdk(
        [
            (
                GuardrailScoring,
                GuardrailScoring(
                    score=10, category="out_of_scope", reasoning="Off topic"
                ),
            ),
        ]
    )
    path, result = run_graph("What is the weather forecast?")
    assert path == ["guardrail", "out_of_scope"]
    workflow_record.search.search.assert_not_called()
    assert result["answer"] == OUT_OF_SCOPE_ANSWERS["first"]
    assert len(script.calls) == 1
    assert result["agent_type"] == "redirect"
    assert result["redirect_count"] == 1
    assert not result.get("grounding_checked", False)


@pytest.mark.parametrize("final_approved", [True, False])
def test_compiled_graph_repair_requires_independent_final_approval(
    scripted_sdk, workflow_record, final_approved
):
    r = workflow_record
    repaired = r.answer.replace("built", "created")
    script = scripted_sdk(
        [
            (GuardrailScoring, routing()),
            (BatchGradeResult, BatchGradeResult(relevant_indices=[0])),
            (GeneratedAnswer, GeneratedAnswer(answer=r.answer, confidence=0.9)),
            (CriticReport, critic_report(is_grounded=False)),
            (GeneratedAnswer, GeneratedAnswer(answer=repaired)),
            (CriticReport, critic_report(is_grounded=final_approved)),
        ]
    )
    path, result = run_graph(r.question)
    assert path == BASE_PATH + FINAL_PATH
    assert reviewed_answer(script.calls[-1]["contents"]) == repaired
    assert result["grounding_checked"] is final_approved
    if final_approved:
        assert result["answer"] == repaired
        assert result["confidence"] == 0.5
    else:
        assert result["answer"] not in {r.answer, repaired}
        assert result["confidence"] == 0.0


def test_compiled_graph_verifier_error_withholds_generated_answer(
    scripted_sdk, workflow_record
):
    r = workflow_record
    scripted_sdk(
        [
            (GuardrailScoring, routing()),
            (BatchGradeResult, BatchGradeResult(relevant_indices=[0])),
            (GeneratedAnswer, GeneratedAnswer(answer=r.answer, confidence=0.9)),
            (CriticReport, RuntimeError("scripted verifier failure")),
        ]
    )
    path, result = run_graph(r.question)
    assert path == BASE_PATH + FINAL_PATH
    assert result["answer"] != r.answer
    assert result["grounding_checked"] is False
    assert result["confidence"] == 0.0
    assert result["reasoning_steps"][-1].action == "warning"


def test_unscripted_sdk_call_cannot_be_swallowed_by_graph_fallback(workflow_record):
    with pytest.raises(pytest.fail.Exception, match="Unscripted external call"):
        run_graph(workflow_record.question)


def test_followup_uses_guardrail_condensation_before_first_retrieval(
    scripted_sdk, workflow_record
):
    r = workflow_record
    standalone = "What does the Lumen test record say?"
    script = scripted_sdk(
        [
            (
                GuardrailScoring,
                routing(standalone_query=standalone, retrieval_query_en=standalone),
            ),
            (BatchGradeResult, BatchGradeResult(relevant_indices=[0])),
            (GeneratedAnswer, GeneratedAnswer(answer=r.answer, confidence=0.9)),
            (CriticReport, critic_report()),
        ]
    )
    path, result = run_graph(
        "What does it say?", chat_history=[("Which record?", "The Lumen test record.")]
    )
    assert path == BASE_PATH + FINAL_PATH
    assert result["original_query"] == "What does it say?"
    assert result["query"] == standalone
    r.search.search.assert_called_once()
    assert r.search.search.call_args.args[0] == standalone
    assert result["answer"] == r.answer and result["grounding_checked"]
    assert len(script.calls) == 4  # Condense reuses the guardrail response.
