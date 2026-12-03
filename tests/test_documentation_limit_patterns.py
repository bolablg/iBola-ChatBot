"""Documentation topics accept literal and regex subject patterns."""

import pytest

from app.services.evidence_policy import _record_limit_subject, documentation_limits


@pytest.mark.parametrize(
    "target",
    [
        "Spark Structured Streaming",
        r"(?i)\bSpark Structured Streaming\b",
        r"(?:Spark Structured Streaming|Tool Alder)",
        r"\bSpark \S+ Streaming\b",
    ],
)
def test_regex_targets_preserve_complete_nominal_carriers_and_reject_finite_suffixes(
    target,
):
    prefix = "There is no documented project proving personal deployment of "
    assert not documentation_limits(prefix + "Spark Structured Streaming", [target])
    assert (
        _record_limit_subject(
            prefix + "Spark Structured Streaming and he operated Tool Cedar",
            [target],
            subject_pattern=target,
        )
        is None
    )
    assert documentation_limits(prefix + "Tool Cedar", [target]) == [target]


def test_alternative_targets_cannot_borrow_another_subjects_documentation_limit():
    answer = (
        "There is no documented project proving deployment of Tool Alder. "
        "Bolaji operated Spark Structured Streaming in production."
    )
    assert documentation_limits(
        answer, ["Spark Structured Streaming", r"(?:Tool Alder|Tool Cedar)"]
    ) == ["Spark Structured Streaming"]
