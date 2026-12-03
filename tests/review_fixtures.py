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


def in_requested_critic_format(response, sdk_call):
    """Encode scripted judgments in the exact wire shape requested by the adapter."""
    schema = sdk_call["config"].response_json_schema or {}
    if (
        schema.get("properties", {}).get("question_coverage", {}).get("type")
        != "object"
    ):
        return response
    payload = json.loads(response.text)
    body = "\n".join(part.text for turn in sdk_call["contents"] for part in turn.parts)
    requirements = json.loads(
        ElementTree.fromstring("<request>" + body + "</request>").findtext(
            "requirements"
        )
    )
    slots = {"additional": []}
    for row in payload["question_coverage"]:
        if row["requirement"] in requirements:
            key = "r" + str(requirements.index(row["requirement"]) + 1)
            slots[key] = {
                "resolution": row["resolution"],
                "unknown_ref": row.get("unknown_ref", 0),
            }
        else:
            slots["additional"].append(row)
    return structured_sdk_response({**payload, "question_coverage": slots})


def reviewed_answer(request):
    """Read the exact decoded candidate submitted to the critic."""
    root = ElementTree.fromstring(f"<request>{request}</request>")
    answer = root.find("answer")
    assert answer is not None
    return answer.text or ""


def scripted_review(
    *,
    is_grounded=True,
    addresses_question=True,
    unsupported_claims=(),
    is_complete=True,
    preserves_supported_content=True,
):
    """Script a delivery verdict while binding the new protocol's identities.

    This mock does not inspect factual support. Its flags are explicit test
    inputs, equivalent to the legacy global verdict. Native evals establish
    semantics; malformed/missing identity tests use hand-written reports.
    """

    def invoke(messages, **kwargs):
        root = ElementTree.fromstring(f"<request>{messages[-1].content}</request>")
        limits = json.loads(root.findtext("rendered_limits", "[]"))
        raw = root.findtext("requirements", "")
        try:
            requirements = json.loads(raw)
        except (ValueError, TypeError):
            requirements = ["Scripted delivery scope"]
        if not isinstance(requirements, list):
            requirements = ["Scripted delivery scope"]
        claims = [
            ClaimAssessment(
                claim="Scripted candidate assessment",
                kind="profile_fact",
                status="accurate" if is_grounded else "unsupported",
                evidence_refs=[1] if is_grounded else [],
                explanation="Scripted delivery control, not a semantic judgment",
            )
        ]
        coverage = {
            label: QuestionCoverage(requirement=label, resolution="supported_answer")
            for label in requirements
        }
        for limit in limits:
            claims.append(
                ClaimAssessment(
                    **limit["assessment_identity"],
                    status="accurate" if is_grounded else "unsupported",
                    evidence_refs=[],
                    explanation="Scripted assessment of the rendered boundary",
                )
            )
            coverage[limit["coverage_requirement"]] = QuestionCoverage(
                requirement=limit["coverage_requirement"],
                resolution="explicit_unknown" if is_grounded else "missing",
                unknown_ref=limit["unknown_ref"] if is_grounded else 0,
            )
        return CriticReport(
            is_grounded=is_grounded,
            addresses_question=addresses_question,
            is_complete=is_complete,
            preserves_supported_content=preserves_supported_content,
            claims=claims,
            question_coverage=list(coverage.values()),
            issues=list(unsupported_claims),
        )

    return invoke


def review_sequence(steps):
    """Run explicit critic/editor/critic responses without inventing approval."""
    pending = iter(steps)

    def invoke(messages, **kwargs):
        step = next(pending)
        return step(messages, **kwargs) if callable(step) else step

    return invoke
