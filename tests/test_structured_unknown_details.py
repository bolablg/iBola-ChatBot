"""Structured uncertainty is data from this draft, never inferred from prose."""

import pytest
from pydantic import ValidationError

from app.graph.state import GeneratedAnswer


@pytest.mark.parametrize(
    "topics",
    [
        ["manager layers\nHe approved reviews."],
        ["formal authority. "],
        ["[a link](https://example.com)"],
        ["decision", "DECISION"],
        ["requested dataform public reference missing"],
        [str(i) + " topic" for i in range(9)],
        ["review " + "a" * 180],
        [1],
    ],
)
def test_unknown_topics_reject_malformed_payloads(topics):
    with pytest.raises(ValidationError):
        GeneratedAnswer(answer="Supported part.", unknown_details=topics)
