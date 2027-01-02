"""
Claim-level grounding verifier node (Phase 4 of the harness upgrade).
"""

from unittest.mock import Mock, patch

from langchain_core.documents import Document

from app.graph.nodes import verify_grounding_node
from app.graph.state import GeneratedAnswer
from tests.review_fixtures import critic_report


def _state(answer="Bolaji was Data Director until July 2026.", docs=None):
    if docs is None:
        docs = [
            Document(
                page_content="Data Director at Gozem, April 2025 - July 2026.",
                metadata={"source": "02.txt"},
            )
        ]
    return {
        "answer": answer,
        "agent_type": "professional",
        "confidence": 0.9,
        "context_documents": docs,
        "reasoning_steps": [],
    }


def _mock_llm(verdict, revision=""):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.side_effect = (
        [verdict]
        if verdict.is_grounded
        else [
            verdict,
            GeneratedAnswer(answer=revision),
            critic_report(is_grounded=True),
        ]
    )
    return llm


class TestVerifyGroundingNode:
    def test_grounded_answer_passes_through(self):
        verdict = critic_report(is_grounded=True)
        with patch("app.graph.nodes._get_llm", return_value=_mock_llm(verdict)):
            result = verify_grounding_node(_state())
        assert result["grounding_checked"] is True
        assert result["unsupported_claims"] == []
        assert "answer" not in result  # unchanged: no answer override

    def test_unsupported_claims_fail_closed_with_corrected_answer(self):
        verdict = critic_report(is_grounded=False, issues=["He won a Nobel prize"])
        with patch(
            "app.graph.nodes._get_llm",
            return_value=_mock_llm(
                verdict, "Bolaji was Data Director at Gozem until July 2026."
            ),
        ):
            result = verify_grounding_node(
                _state(answer="Bolaji was Data Director and won a Nobel prize.")
            )
        assert result["grounding_checked"] is True
        assert "critic:unsupported" in result["unsupported_claims"]
        assert "Nobel" not in str(result["unsupported_claims"])
        assert "Nobel" not in result["answer"]
        assert result["confidence"] <= 0.5

    def test_empty_corrected_answer_falls_back_to_refusal(self):
        verdict = critic_report(is_grounded=False, issues=["everything"])
        with patch("app.graph.nodes._get_llm", return_value=_mock_llm(verdict)):
            result = verify_grounding_node(_state())
        assert "verified information" in result["answer"]
        assert "@" not in result["answer"]
        assert result["grounding_checked"] is False

    def test_no_context_withholds_draft(self):
        state = _state(docs=[])
        with patch("app.graph.nodes._get_llm") as mock_get:
            result = verify_grounding_node(state)
        mock_get.assert_not_called()
        assert result["grounding_checked"] is False
        assert result["answer"] != state["answer"]
        assert "verified information" in result["answer"]
        assert result["confidence"] == 0.0

    def test_redirect_label_with_evidence_still_requires_verification(self):
        state = _state()
        state["agent_type"] = "redirect"
        with patch(
            "app.graph.nodes._get_llm",
            return_value=_mock_llm(critic_report(is_grounded=True)),
        ) as mock_get:
            result = verify_grounding_node(state)
        mock_get.assert_called_once()
        assert result["grounding_checked"] is True

    def test_verifier_error_withholds_unverified_answer(self):
        llm = Mock()
        llm.with_structured_output.return_value.invoke.side_effect = RuntimeError(
            "llm down"
        )
        with patch("app.graph.nodes._get_llm", return_value=llm):
            result = verify_grounding_node(_state())
        # The unsafe draft is never returned when verification fails.
        assert "verified information" in result["answer"]
        assert result["confidence"] == 0.0
        assert result["grounding_checked"] is False
        assert result["reasoning_steps"][-1].action == "warning"

    def test_disabled_verifier_withholds_draft(self, monkeypatch):
        monkeypatch.setenv("LLM_GROUNDING_VERIFIER_ENABLED", "false")
        from app.settings import get_settings

        get_settings.cache_clear()
        try:
            with patch("app.graph.nodes._get_llm") as mock_get:
                state = _state()
                result = verify_grounding_node(state)
            mock_get.assert_not_called()
            assert result["grounding_checked"] is False
            assert result["answer"] != state["answer"]
            assert "verified information" in result["answer"]
            assert result["confidence"] == 0.0
        finally:
            get_settings.cache_clear()


class TestGenerateNode:
    def test_chat_history_reaches_generation(self):
        """The last turns of conversation history must be injected into the
        generation prompt (app/history_store.py stores the pairs; this
        confirms they are consumed, not just stored)."""
        from app.graph.nodes import generate_node
        from app.graph.state import GeneratedAnswer

        llm = Mock()
        llm.with_structured_output.return_value.invoke.return_value = GeneratedAnswer(
            answer="ok", confidence=0.9
        )
        state = {
            "query": "tell me more",
            "chat_history": [
                ("What was his latest role?", "Data Director at Gozem."),
                ("When did it end?", "July 2026."),
                ("Where is he now?", "Little Rock, Arkansas."),
            ],
            "graded_documents": [
                Document(page_content="Data Director...", metadata={})
            ],
            "reasoning_steps": [],
        }
        with patch("app.graph.nodes._get_llm", return_value=llm):
            generate_node(state)

        messages = llm.with_structured_output.return_value.invoke.call_args[0][0]
        prompt_text = " ".join(str(m.content) for m in messages)
        assert "What was his latest role?" in prompt_text
        assert "Little Rock, Arkansas." in prompt_text
