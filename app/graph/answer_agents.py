"""KB-only review and minimal revision using the existing Gemini adapter.

The critic cannot edit an answer. The caller owns the shared SDK budget and
must obtain a new critic approval after normalizing any revision.
"""

import hashlib
import json
import re
import unicodedata
from copy import deepcopy
from string import Formatter

from app.graph.prompts import (
    CRITIC_PROMPT,
    DOCUMENTATION_LIMIT_TEMPLATES,
    QUESTION_COVERAGE_INSTRUCTION,
    REGISTERED_RECORD_LIMIT_TEMPLATES,
    REVISER_PROMPT,
    format_data_prompt,
)
from app.graph.state import (
    MAX_CRITIC_ISSUES,
    CriticReport,
    GeneratedAnswer,
    RenderedLimit,
    normalize_unknown_topic,
)


def render_unknown_details(answer, topics, language):
    """Render model topic labels as data in a single server-owned sentence."""
    if not topics:
        return answer, ()
    labels = [f"“{topic}”" for topic in topics]
    conjunction = " and "
    detail = (
        conjunction.join((", ".join(labels[:-1]), labels[-1]))
        if len(labels) > 1
        else labels[0]
    )
    sentence = DOCUMENTATION_LIMIT_TEMPLATES["en"].format(detail=detail)
    candidate = "\n\n".join(filter(None, (answer, sentence)))
    return candidate, tuple(RenderedLimit(sentence, topic) for topic in topics)


def collect_rendered_limits(answer, language, existing=()):
    """Bind registered server wording without assigning a factual verdict.

    Retain explicit topic identities and add only complete, bounded registered
    sentences. The critic still independently checks every added boundary.
    """
    limits = list(existing)
    known = {limit.sentence for limit in limits}
    lang = "en"
    for template in REGISTERED_RECORD_LIMIT_TEMPLATES[lang]:
        fields = list(Formatter().parse(template))
        if sum(field is not None for _, field, _, _ in fields) != 1:
            continue
        pattern = "".join(
            re.escape(literal) + (r"(?P<topic>[^\n]{1,180}?)" if field else "")
            for literal, field, _, _ in fields
        )
        for match in re.finditer(
            r"(?:^|(?<=[.!?])\s+)(?P<sentence>" + pattern + r")(?=\s|$)", answer
        ):
            topic = match["topic"]
            if re.search(r"[!?;]|\.\s|\b(?:he|she|they)\b", topic, re.I):
                continue
            sentence = match["sentence"]
            if sentence not in known:
                limits.append(RenderedLimit(sentence))
                known.add(sentence)
    return tuple(limits)


def _coverage_identity(limit):
    return (
        limit.topic
        or "documentation boundary "
        + hashlib.sha256(limit.sentence.encode()).hexdigest()[:12]
    )


def _assessment_claim(limit):
    return (
        DOCUMENTATION_LIMIT_TEMPLATES["en"].format(detail=limit.topic)
        if limit.topic
        else limit.sentence
    )


def _binding_text(value):
    return unicodedata.normalize("NFC", " ".join(value.split())).casefold()


def _active_rendered_limits(answer, rendered_limits):
    paragraphs = answer.split("\n\n")
    limits = tuple(
        limit
        for limit in rendered_limits
        if limit.sentence in answer
        and (
            not limit.topic
            or any(
                part == limit.sentence
                or part.startswith((limit.sentence + " ", limit.sentence + "\n"))
                for part in paragraphs
            )
        )
    )
    if any(limit.topic and limit not in limits for limit in rendered_limits):
        raise ValueError(
            "A generated uncertainty statement is absent from the candidate"
        )
    return limits


def _bound_critic_schema(limits):
    """Constrain identity copying, never the critic's independent verdict.

    Snapshot strings per review; neither another request nor a later revision
    can change this grammar. Local identity/status validation stays mandatory.
    """
    bindings = tuple(
        (_assessment_claim(limit), _coverage_identity(limit)) for limit in limits
    )

    class BoundCriticReport(CriticReport):
        @classmethod
        def provider_json_schema(cls):
            schema = CriticReport.provider_json_schema()
            for definition, discriminator, bound_value, value_index in (
                ("ClaimAssessment", "kind", "evidence_limit", 0),
                ("QuestionCoverage", "resolution", "explicit_unknown", 1),
            ):
                branches = []
                for branch in schema["$defs"][definition]["anyOf"]:
                    if branch["properties"][discriminator]["enum"] != [bound_value]:
                        branches.append(branch)
                        continue
                    field = (
                        "claim" if definition == "ClaimAssessment" else "requirement"
                    )
                    for ref, binding in enumerate(bindings, 1):
                        bound = deepcopy(branch)
                        bound["properties"][field]["enum"] = [binding[value_index]]
                        bound["properties"]["unknown_ref"].pop("minimum", None)
                        bound["properties"]["unknown_ref"]["enum"] = [ref]
                        branches.append(bound)
                schema["$defs"][definition]["anyOf"] = branches
            return schema

    return BoundCriticReport


class KnowledgeBaseCritic:
    """Assess the exact candidate against one immutable evidence context."""

    def __init__(self, llm, context: str, evidence_count: int):
        self._llm = llm
        self._context = context
        self._evidence_count = evidence_count

    def review(
        self,
        *,
        question,
        answer,
        original_answer,
        constraints,
        requirements=(),
        rendered_limits=(),
    ):
        limits = _active_rendered_limits(answer, rendered_limits)
        result = self._llm.with_structured_output(_bound_critic_schema(limits)).invoke(
            format_data_prompt(
                CRITIC_PROMPT,
                question=question,
                context=self._context,
                answer=answer,
                original_answer=original_answer if original_answer != answer else "",
                constraint_failures=constraints,
                rendered_limits=json.dumps(
                    [
                        (
                            {
                                "unknown_ref": i,
                                "coverage_requirement": _coverage_identity(limit),
                                "coverage_identity": {
                                    "requirement": _coverage_identity(limit),
                                    "unknown_ref": i,
                                },
                                "assessment_identity": {
                                    "claim": _assessment_claim(limit),
                                    "kind": "evidence_limit",
                                    "unknown_ref": i,
                                },
                                "topic": limit.topic,
                                "sentence": limit.sentence,
                            }
                            if not limit.topic
                            else {
                                "unknown_ref": i,
                                "topic": limit.topic,
                                "coverage_requirement": limit.topic,
                                "coverage_identity": {
                                    "requirement": _coverage_identity(limit),
                                    "unknown_ref": i,
                                },
                                "assessment_identity": {
                                    "claim": _assessment_claim(limit),
                                    "kind": "evidence_limit",
                                    "unknown_ref": i,
                                },
                                "rendered_sentence": limit.sentence,
                            }
                        )
                        for i, limit in enumerate(limits, 1)
                    ],
                    ensure_ascii=False,
                ),
                requirements=(
                    json.dumps(list(requirements), ensure_ascii=False)
                    if requirements
                    else QUESTION_COVERAGE_INSTRUCTION
                ),
            )
        )
        if not isinstance(result, CriticReport):
            raise ValueError("Critic returned an invalid report")
        # Validate every reference, including references in rejected claims.
        if any(
            ref < 1 or ref > self._evidence_count
            for claim in result.claims
            for ref in claim.evidence_refs
        ):
            raise ValueError("Critic referenced evidence outside this review")
        # Names are exact after surrounding-whitespace removal, case sensitive.
        labels = [row.requirement.strip() for row in result.question_coverage]
        if not set(requirements).issubset(labels):
            raise ValueError("Final critic dropped a requested requirement")
        for claim in result.claims:
            if (
                claim.kind == "evidence_limit"
                and not 1 <= claim.unknown_ref <= len(limits)
            ) or (claim.kind != "evidence_limit" and claim.unknown_ref):
                raise ValueError("Invalid rendered limit in claim assessment")
        mismatched_refs = {
            claim.unknown_ref
            for claim in result.claims
            if claim.kind == "evidence_limit"
            and _binding_text(claim.claim)
            != _binding_text(_assessment_claim(limits[claim.unknown_ref - 1]))
        }
        approved_refs = {
            claim.unknown_ref
            for claim in result.claims
            if claim.kind == "evidence_limit"
            and claim.status == "accurate"
            and claim.unknown_ref not in mismatched_refs
        }
        verified_refs = set()

        missing = []
        coverage = []
        for row in result.question_coverage:
            if row.resolution == "explicit_unknown":
                ref = row.unknown_ref
                limit = limits[ref - 1] if 1 <= ref <= len(limits) else None
                if (
                    limit is None
                    or _binding_text(row.requirement)
                    != _binding_text(_coverage_identity(limit))
                    or ref not in approved_refs
                ):
                    missing.append(row.requirement)
                    coverage.append(
                        {
                            **row.model_dump(),
                            "resolution": "missing",
                            "unknown_ref": 0,
                        }
                    )
                    continue
                verified_refs.add(ref)
            elif row.unknown_ref:
                raise ValueError("Only unknown resolutions may reference a limit")
            coverage.append(row.model_dump())
        unassessed = len(verified_refs) != len(limits)
        if missing or unassessed:
            # Keep coverage defects repairable without deleting original issues.
            issues = list(result.issues)
            if len(issues) < MAX_CRITIC_ISSUES:
                issues.append(
                    "Missing or unassessed rendered uncertainty in question_coverage"
                )
            result = CriticReport.model_validate(
                {
                    **result.model_dump(),
                    "is_complete": False,
                    "question_coverage": coverage,
                    # Every missing name remains in coverage even when the
                    # original issue list is full. No original issue is dropped.
                    "issues": issues,
                }
            )
        return result

    @staticmethod
    def approves(report: CriticReport) -> bool:
        if not (
            report.is_grounded
            and report.addresses_question
            and report.is_complete
            and report.preserves_supported_content
            and not report.issues
            and all(row.resolution != "missing" for row in report.question_coverage)
        ):
            return False
        if any(
            row.resolution == "supported_answer" for row in report.question_coverage
        ):
            if not any(claim.kind == "profile_fact" for claim in report.claims):
                return False
        material = False
        for claim in report.claims:
            if claim.kind == "nonfactual":
                if claim.status != "not_applicable" or claim.evidence_refs:
                    return False
            else:
                material = True
                if claim.status != "accurate":
                    return False
                if claim.kind == "profile_fact" and not claim.evidence_refs:
                    return False
        return material


def supported_remainder(answer, report):
    """Keep the reviewed sentence if it and one unsupported sentence are the entire draft."""
    if not (
        report.addresses_question
        and report.is_complete
        and report.preserves_supported_content
        and len(report.claims) == 2
        and all(
            row.resolution == "supported_answer" for row in report.question_coverage
        )
    ):
        return None
    rejected = [
        c
        for c in report.claims
        if c.kind == "profile_fact" and c.status == "unsupported"
    ]
    accurate = [
        c
        for c in report.claims
        if c.kind == "profile_fact" and c.status == "accurate" and c.evidence_refs
    ]
    if len(accurate) != 1 or len(rejected) != 1:
        return None
    good, bad = accurate[0].claim, rejected[0].claim
    # Only independent, verbatim sentences with no unassessed intervening text.
    if good == bad or not all(
        re.fullmatch(r"[^.!?\n]+[.]", text) for text in (good, bad)
    ):
        return None
    if any(
        re.fullmatch(re.escape(a) + r"\s+" + re.escape(b), answer)
        for a, b in ((good, bad), (bad, good))
    ):
        return good
    return None


class ResponseReviser:
    """Edit a rejected draft; its output is never delivery authorization."""

    def __init__(self, llm, context: str):
        self._model = llm.with_structured_output(GeneratedAnswer)
        self._context = context

    def revise(
        self, *, question, answer, report, constraints, language, rendered_limits
    ):
        limits = _active_rendered_limits(answer, rendered_limits)
        policy_labels = {
            _coverage_identity(limit).casefold()
            for limit in rendered_limits
            if not limit.topic
        }
        selectable = []
        seen = set(policy_labels)
        for row in report.question_coverage:
            if row.resolution == "explicit_unknown":
                if not 1 <= row.unknown_ref <= len(limits):
                    raise ValueError("Reviser received stale rendered-limit references")
                if not limits[row.unknown_ref - 1].topic:
                    continue
            try:
                label = normalize_unknown_topic(row.requirement)
            except ValueError:
                continue
            if label.casefold() not in seen:
                selectable.append(label)
                seen.add(label.casefold())
        requirements = tuple(selectable)
        result = self._model.invoke(
            format_data_prompt(
                REVISER_PROMPT,
                question=question,
                context=self._context,
                answer=answer,
                critique=report.model_dump_json(),
                constraint_failures=constraints,
                language=language,
                numbered_requirements=json.dumps(
                    [
                        {"requirement_ref": ref, "requirement": name}
                        for ref, name in enumerate(requirements, 1)
                    ],
                    ensure_ascii=False,
                ),
            )
        )
        if not isinstance(result, GeneratedAnswer):
            raise ValueError("Reviser returned an invalid answer")
        if result.unknown_details or any(
            ref > len(requirements) for ref in result.unknown_requirement_refs
        ):
            raise ValueError("Reviser must select unknowns from the current checklist")
        return GeneratedAnswer(
            answer=result.answer,
            confidence=result.confidence,
            unknown_details=tuple(
                requirements[ref - 1] for ref in result.unknown_requirement_refs
            ),
        )
