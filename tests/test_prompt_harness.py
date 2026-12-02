"""
PART 3 prompt-harness behaviors: condense-first, language validation,
public-facts injection, and leak-stripper telemetry.
"""

import re
from unittest.mock import Mock, patch

import pytest
import yaml
from langchain_core.documents import Document

from app.graph.nodes import (
    _format_history,
    _sanitize_answer,
    _validate_answer_language,
    condense_query_node,
    generate_node,
)
from app.graph.prompts import (
    CRITIC_PROMPT,
    GENERATE_SYSTEM_PROMPTS,
    PROFILE_EVIDENCE_INSTRUCTION,
    REVISER_PROMPT,
)
from app.graph.state import CondensedQuery, GeneratedAnswer

HISTORY = [
    (
        "What is the Gozem Data Hub?",
        "The central data and AI workspace Bolaji built, serving 650+ people.",
    )
]


def _mock_structured(result):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = result
    return llm


def test_profile_instructions_stay_within_shared_and_role_budgets():
    def word_count(text):
        return len(re.findall(r"[\w'-]+", text))

    assert word_count(PROFILE_EVIDENCE_INSTRUCTION) <= 500
    prompts = [
        *GENERATE_SYSTEM_PROMPTS.values(),
        CRITIC_PROMPT.messages[0].prompt.template,
        REVISER_PROMPT.messages[0].prompt.template,
    ]
    for system in prompts:
        assert system.count(PROFILE_EVIDENCE_INSTRUCTION) == 1
        assert word_count(system.removeprefix(PROFILE_EVIDENCE_INSTRUCTION)) <= 300


@pytest.fixture
def public_facts_file(tmp_path, monkeypatch):
    import config
    from app.services.public_facts import load_public_facts

    monkeypatch.setattr(config, "DATA_PATH", str(tmp_path))
    load_public_facts.cache_clear()
    try:
        yield tmp_path / "public_facts.yaml"
    finally:
        load_public_facts.cache_clear()


class TestCondenseFirst:
    def test_pronoun_follow_up_is_condensed(self):
        verdict = CondensedQuery(
            standalone_query="How many people use the Gozem Data Hub?"
        )
        with patch("app.graph.nodes._get_llm", return_value=_mock_structured(verdict)):
            result = condense_query_node(
                {
                    "query": "How many people use it?",
                    "chat_history": HISTORY,
                    "reasoning_steps": [],
                }
            )
        assert result["query"] == "How many people use the Gozem Data Hub?"
        assert result["original_query"] == "How many people use it?"

    def test_no_history_is_passthrough_without_llm_call(self):
        with patch("app.graph.nodes._get_llm") as mock_get:
            result = condense_query_node(
                {
                    "query": "Where is Bolaji based?",
                    "chat_history": [],
                    "reasoning_steps": [],
                }
            )
        mock_get.assert_not_called()
        assert "query" not in result  # unchanged
        assert result["original_query"] == "Where is Bolaji based?"

    def test_condense_error_falls_back_to_raw_query(self):
        llm = Mock()
        llm.with_structured_output.return_value.invoke.side_effect = RuntimeError(
            "down"
        )
        with patch("app.graph.nodes._get_llm", return_value=llm):
            result = condense_query_node(
                {
                    "query": "How many people use it?",
                    "chat_history": HISTORY,
                    "reasoning_steps": [],
                }
            )
        assert "query" not in result
        assert result["original_query"] == "How many people use it?"

    def test_history_formatter_gives_full_turns(self):
        text = _format_history(HISTORY)
        assert "650+ people" in text  # not truncated at 60-80 chars


class TestLanguageValidator:
    def test_mismatch_detected(self):
        assert not _validate_answer_language(
            "Bolaji était Data Director chez Gozem jusqu'en juillet 2026, où il"
            " dirigeait toute la fonction données du groupe.",
            "English",
            "en",
        )

    def test_match_passes(self):
        assert _validate_answer_language(
            "Bolaji was Data Director at Gozem through July 2026.", "English", "en"
        )

    def test_generate_retries_on_language_mismatch(self):
        wrong = GeneratedAnswer(
            answer=(
                "Bolaji était le Data Director chez Gozem et il dirigeait toute la "
                "fonction données du groupe avec une équipe de quatorze personnes."
            ),
            confidence=0.9,
        )
        right = GeneratedAnswer(
            answer="Bolaji was Data Director at Gozem through July 2026.",
            confidence=0.9,
        )
        llm = Mock()
        llm.with_structured_output.return_value.invoke.side_effect = [wrong, right]
        state = {
            "query": "What was his latest role?",
            "user_language": "en",
            "graded_documents": [
                Document(page_content="Data Director...", metadata={})
            ],
            "chat_history": [],
            "reasoning_steps": [],
        }
        with patch("app.graph.nodes._get_llm", return_value=llm):
            result = generate_node(state)
        assert "Data Director at Gozem" in result["answer"]
        assert llm.with_structured_output.return_value.invoke.call_count == 2


class TestPolicyAsData:
    def test_generation_prompt_carries_date_and_selected_profile_evidence(self):
        captured = {}

        def capture_invoke(messages, **kwargs):
            captured["system"], captured["request"] = (m.content for m in messages)
            return GeneratedAnswer(answer="ok", confidence=0.9)

        llm = Mock()
        llm.with_structured_output.return_value.invoke.side_effect = capture_invoke
        state = {
            "query": "Where is Bolaji based?",
            "user_language": "en",
            "graded_documents": [Document(page_content="Little Rock", metadata={})],
            "chat_history": [],
            "reasoning_steps": [],
        }
        with patch("app.graph.nodes._get_llm", return_value=llm):
            generate_node(state)
        assert "Today's date:" in captured["request"]
        assert "Selected knowledge base passages:" in captured["request"]
        assert "Little Rock" in captured["request"]
        assert "Little Rock" not in captured["system"]
        assert "only factual evidence" in captured["system"]
        assert "when the visitor declines outreach" in captured["system"]

    @pytest.mark.parametrize(
        "publications",
        [["First article", "Deuxième article"], ["Updated article"], []],
        ids=["multiple-publications", "changed-publication", "no-publications"],
    )
    def test_public_facts_block_renders_generated_yaml(
        self, public_facts_file, publications
    ):
        from app.services.public_facts import load_public_facts, public_facts_block

        # Website refreshes may change the facts; rendering must still work.
        facts = {
            "location": "Example City",
            "nationality": "Example nationality",
            "publications": publications,
        }
        public_facts_file.write_text(
            yaml.safe_dump(facts, allow_unicode=True), encoding="utf-8"
        )

        assert load_public_facts() == facts
        expected_lines = [
            "- Based in: Example City",
            "- Nationality: Example nationality",
        ]
        expected_lines.extend(f"- Publication: {title}" for title in publications)
        assert public_facts_block() == "\n".join(expected_lines)

    @pytest.mark.parametrize(
        "content", [None, "", "{}"], ids=["missing", "empty", "empty-mapping"]
    )
    def test_public_facts_block_handles_unavailable_facts(
        self, public_facts_file, content
    ):
        from app.services.public_facts import load_public_facts, public_facts_block

        if content is not None:
            public_facts_file.write_text(content, encoding="utf-8")

        assert load_public_facts() == {}
        assert public_facts_block() == "(none)"


class TestLeakStripperTelemetry:
    def test_firing_is_logged(self, caplog):
        import logging

        with caplog.at_level(logging.INFO, logger="ibola.graph"):
            out = _sanitize_answer("Based on the provided context, Bolaji is great.")
        assert "provided context" not in out.lower()
        assert any("leak_stripper_fired" in r.message for r in caplog.records)

    def test_clean_answer_does_not_log(self, caplog):
        import logging

        with caplog.at_level(logging.INFO, logger="ibola.graph"):
            _sanitize_answer("Bolaji was Data Director at Gozem.")
        assert not any("leak_stripper_fired" in r.message for r in caplog.records)
