"""Structured uncertainty is data from this draft, never inferred from prose."""

from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from app.graph.nodes import _translate_draft
from app.graph.state import GeneratedAnswer


@pytest.mark.parametrize(
    "topics",
    [
        ["manager layers\nHe approved reviews."],
        ["formal authority. "],
        ["[a link](https://example.com)"],
        ["décision", "DÉCISION"],
        [str(i) + " topic" for i in range(9)],
        ["review " + "a" * 180],
        [1],
    ],
)
def test_unknown_topics_reject_malformed_payloads(topics):
    with pytest.raises(ValidationError):
        GeneratedAnswer(answer="Supported part.", unknown_details=topics)


def test_translation_keeps_body_and_uncertainty_topics_together():
    draft = GeneratedAnswer(
        answer="Bolaji worked with HR.",
        unknown_details=["formal review authority"],
        confidence=0.6,
    )
    translated = GeneratedAnswer(
        answer="Bolaji a collaboré avec les RH.",
        unknown_details=["l’autorité formelle pour les évaluations"],
    )
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [translated, GeneratedAnswer(answer=translated.answer)]
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = _translate_draft(draft, "French")
        with pytest.raises(ValueError, match="number of uncertainty topics"):
            _translate_draft(draft, "French")
    assert result.answer == translated.answer
    assert result.unknown_details == translated.unknown_details
    assert result.confidence == draft.confidence
    assert "formal review authority" in invoke.call_args.args[0][-1].content
