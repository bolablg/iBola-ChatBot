"""Explicit critic reports for delivery tests, never semantic model verdicts.

Historical bad/good answer texts stay in their existing fixtures. Revisions
must be supplied separately as GeneratedAnswer, not hidden in a critic report.
"""

import json
from types import SimpleNamespace

from defusedxml import ElementTree

from app.graph.state import ClaimAssessment, CriticReport, QuestionCoverage


def critic_report(
    *,
    is_grounded=True,
    addresses_question=True,
    is_complete=True,
    preserves_supported_content=True,
    issues=None,
    checked_limits=(),
):
    return CriticReport(
        is_grounded=is_grounded,
        addresses_question=addresses_question,
        is_complete=is_complete,
        preserves_supported_content=preserves_supported_content,
        claims=[
            ClaimAssessment(
                claim="Mocked candidate assessment",
                kind="profile_fact",
                status="accurate" if is_grounded else "unsupported",
                evidence_refs=[1] if is_grounded else [],
                explanation="Scripted delivery control, not a semantic evaluation",
            ),
            *(
                ClaimAssessment(
                    claim=topic,
                    kind="evidence_limit",
                    status="accurate",
                    evidence_refs=[],
                    explanation="Scripted assertion about the rendered record limit",
                    unknown_ref=ref,
                )
                for topic, ref in checked_limits
            ),
        ],
        issues=issues or [],
        question_coverage=[
            QuestionCoverage(
                requirement="Scripted delivery scope",
                resolution="supported_answer",
            ),
            *(
                QuestionCoverage(
                    requirement=topic,
                    resolution="explicit_unknown",
                    unknown_ref=ref,
                )
                for topic, ref in checked_limits
            ),
        ],
    )


def captured_critic_report(data):
    """Reuse a historical judgment, excluding its old embedded correction.

    The caller must script an explicit GeneratedAnswer for any repair. This
    adapter is test-only and does not claim to rejudge the historical answer.
    """
    return critic_report(
        is_grounded=data["is_grounded"],
        addresses_question=data.get("addresses_question", True),
        issues=data.get("unsupported_claims", []),
    )


def structured_sdk_response(parsed):
    """A native SDK response carries JSON text even when it also parses it."""
    return SimpleNamespace(
        parsed=parsed,
        text=(
            parsed.model_dump_json()
            if hasattr(parsed, "model_dump_json")
            else json.dumps(parsed)
        ),
    )


def reviewed_answer(request):
    """Read the exact decoded candidate submitted to the critic."""
    root = ElementTree.fromstring(f"<request>{request}</request>")
    answer = root.find("answer")
    assert answer is not None
    return answer.text or ""
