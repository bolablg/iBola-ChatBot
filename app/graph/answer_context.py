"""Bounded model-facing request data, separate from deterministic policy scope."""

import json
import re
from pathlib import Path

from app.services.evidence_policy import (
    _claim_clauses,
    _fold,
    _matches_detail_query,
    constraint_failures,
    policy_data,
    requested_non_use_statements,
    user_answer_scope,
)


def _excerpt(text, match):
    """Keep the whole matched source line, including any preceding qualifier."""
    start = text.rfind("\n", 0, match.start()) + 1
    end = text.find("\n", match.end())
    value = text[start : end if end >= 0 else len(text)].strip()
    return value if len(value) <= 800 else ""


def coverage_rules(documents, query, limit=12):
    """Describe only policy facets whose retrieved source and scope match."""
    selected = []
    policy = policy_data()
    for rule, ref, subject, statement in requested_non_use_statements(documents, query):
        if len(selected) >= limit:
            return selected
        selected.append(
            {
                "id": rule["id"],
                "description": rule["description"],
                "subject": subject,
                "evidence_refs": [ref],
                "supporting_text": [
                    {"evidence_ref": ref, "text": statement, "matched_text": statement}
                ],
            }
        )
    for group in ("required_details", "required_limits"):
        for rule in policy.get(group, []):
            if len(selected) >= limit:
                return selected
            if not rule.get("description") or not _matches_detail_query(rule, query):
                continue
            refs = []
            excerpts = []
            for ref, doc in enumerate(documents, 1):
                meta = doc.metadata
                if meta.get("evidence_type") not in {
                    None,
                    "curated",
                    "published",
                    "candidate_confirmed",
                }:
                    continue
                if rule.get("scope_id"):
                    if (meta.get("metric_scope") or {}).get("id") != rule["scope_id"]:
                        continue
                elif Path(meta.get("source", "")).name not in rule.get("sources", []):
                    continue
                if rule.get("section_pattern") and not re.search(
                    rule["section_pattern"], meta.get("section_header", "")
                ):
                    continue
                if rule.get("support_pattern"):
                    match = re.search(rule["support_pattern"], doc.page_content)
                    if not match:
                        continue
                    text = _excerpt(doc.page_content, match)
                    if text:
                        excerpts.append(
                            {
                                "evidence_ref": ref,
                                "text": text,
                                "matched_text": match.group(),
                            }
                        )
                refs.append(ref)
            if refs:
                selected.append(
                    {
                        "id": rule["id"],
                        "description": rule["description"],
                        "evidence_refs": refs,
                        "supporting_text": excerpts[:3],
                    }
                )
    return selected


def violation_context(identifiers, documents, *, answer="", query=""):
    """Point each failed constraint at actual matching retrieved text."""
    if not identifiers:
        return "none"
    policy = policy_data()
    rules = {
        rule["id"]: rule
        for group in (
            "assertion_rules",
            "metric_constraints",
            "required_limits",
            "required_details",
            "request_scopes",
            "experience_confirmations",
            "role_project_relations",
            "relationship_constraints",
            "editorial_constraints",
        )
        for rule in policy.get(group, [])
    }
    result = []
    assertion_ids = {rule["id"] for rule in policy.get("assertion_rules", [])}
    scope_ids = {rule["id"] for rule in policy.get("request_scopes", [])}
    detail_ids = {
        rule["id"]
        for group in ("required_details", "required_limits")
        for rule in policy.get(group, [])
    }
    clause_checks = {}
    for identifier in identifiers:
        rule = rules.get(identifier.split(":")[0], {})
        aliases = rule.get("subject_aliases", {})

        def canonical(value):
            value = _fold(value).casefold()
            return aliases.get(value, value)

        rejected = []
        if (
            answer
            and rule.get("id") in assertion_ids
            and rule.get("answer_pattern")
            and rule.get("subject_pattern")
        ):
            for clause in _claim_clauses(answer):
                clause = clause.strip()
                if not clause or len(clause) > 800 or clause not in answer:
                    continue
                matches = list(re.finditer(rule["answer_pattern"], _fold(clause)))
                groups = rule.get("answer_subject_groups", ())
                assertion_text = " ".join(
                    (
                        " ".join(match.groupdict().get(key) or "" for key in groups)
                        if groups
                        else match.group()
                    )
                    for match in matches
                )
                subjects = sorted(
                    set(re.findall(rule["subject_pattern"], assertion_text, re.I))
                )
                if not subjects or not matches:
                    continue
                if clause not in clause_checks:
                    clause_checks[clause] = set(
                        constraint_failures(clause, documents, query)
                    )
                if identifier in clause_checks[clause]:
                    rejected.append({"claim": clause, "subjects": subjects})
                if len(rejected) == 3:
                    break
        elif answer and rule.get("id") in scope_ids and rule.get("subject_pattern"):
            target = canonical(identifier.partition(":")[2].strip())
            for clause in _claim_clauses(answer):
                clause = clause.strip()
                if (
                    not target
                    or not clause
                    or len(clause) > 800
                    or clause not in answer
                ):
                    continue
                subjects = {
                    canonical(value)
                    for value in re.findall(rule["subject_pattern"], clause, re.I)
                }
                if target not in subjects:
                    continue
                if clause not in clause_checks:
                    clause_checks[clause] = set(
                        constraint_failures(clause, documents, query)
                    )
                if identifier in clause_checks[clause]:
                    rejected.append({"claim": clause, "subjects": [target]})
                if len(rejected) == 3:
                    break
        pattern = rule.get("personal_support_pattern") or rule.get("support_pattern")
        excerpts = []
        proof_records = []
        if pattern:
            for ref, doc in enumerate(documents, 1):
                meta = doc.metadata
                if meta.get("evidence_type") not in {
                    None,
                    "curated",
                    "published",
                    "candidate_confirmed",
                }:
                    continue
                if (
                    rule.get("sources")
                    and Path(meta.get("source", "")).name not in rule["sources"]
                ):
                    continue
                if (
                    rule.get("scope_id")
                    and (meta.get("metric_scope") or {}).get("id") != rule["scope_id"]
                ):
                    continue
                if rule.get("section_pattern") and not re.search(
                    rule["section_pattern"], meta.get("section_header", "")
                ):
                    continue
                subject = identifier.partition(":")[2].strip().casefold()
                for match in re.finditer(pattern, doc.page_content):
                    text = _excerpt(doc.page_content, match)
                    if text:
                        item = {"evidence_ref": ref, "text": text}
                        if rule.get("id") in detail_ids:
                            item["matched_text"] = match.group()
                        groups = rule.get("support_subject_groups", ())
                        proof_text = (
                            " ".join(match.groupdict().get(key) or "" for key in groups)
                            if groups
                            else match.group()
                        )
                        supported = {
                            canonical(value)
                            for value in re.findall(
                                rule.get("subject_pattern", r"(?!)"), proof_text, re.I
                            )
                        }
                        if subject:
                            if rule.get("subject_pattern"):
                                if canonical(subject) not in supported:
                                    continue
                            else:
                                names = {subject, canonical(subject)} | {
                                    name
                                    for name, value in aliases.items()
                                    if canonical(value) == canonical(subject)
                                }
                                if not any(
                                    re.search(
                                        r"(?<!\w)" + re.escape(name) + r"(?!\w)",
                                        proof_text,
                                        re.I,
                                    )
                                    for name in names
                                ):
                                    continue
                        if item not in excerpts:
                            excerpts.append(item)
                        if (item, supported) not in proof_records:
                            proof_records.append((item, supported))
        entry = {
            "id": identifier,
            "description": rule.get("description", ""),
            "supporting_text": excerpts[:3],
        }
        if rejected:
            for finding in rejected:
                subjects = {canonical(value) for value in finding["subjects"]}
                matched = []
                for item, supported in proof_records:
                    if subjects <= supported and item not in matched:
                        matched.append(item)
                finding["supporting_text"] = matched[:3]
            entry["supporting_text"] = []
            entry["rejected_candidate_clauses"] = rejected
        result.append(entry)
    return json.dumps(result, ensure_ascii=False)


def review_claim_findings(report, documents, query, *, include_explanations=True):
    """Reject accurate reviewer assertions that contradict existing source rules.

    Coverage/omission rules do not apply to individual assessed claims. This
    adds no verdicts or facts and cannot approve a report rejected elsewhere.
    """
    assertions = {rule["id"] for rule in policy_data().get("assertion_rules", [])}
    claims = "\n".join(
        text
        for claim in report.claims
        if claim.kind == "profile_fact" and claim.status == "accurate"
        for text in (
            (claim.claim, claim.explanation) if include_explanations else (claim.claim,)
        )
    )
    if not claims:
        return []
    failures = [
        identifier
        for identifier in constraint_failures(claims, documents, query)
        if identifier.split(":")[0] in assertions
    ]
    if not failures:
        return []
    findings = json.loads(
        violation_context(failures, documents, answer=claims, query=query)
    )
    for finding in findings:
        rejected = finding.pop("rejected_candidate_clauses", None)
        finding["rejected_review_claims"] = (
            rejected
            or [
                {"claim": text, "subjects": [], "supporting_text": []}
                for claim in report.claims
                if claim.kind == "profile_fact" and claim.status == "accurate"
                for text in (claim.claim, claim.explanation)
                if finding["id"] in constraint_failures(text, documents, query)
            ][:3]
        )
        finding["origin"] = "critic_claim_assessment"
    return findings


def question_context(state, documents, *, original_findings=None):
    """Keep latest intent, reference resolution and coverage hints distinct."""
    latest = state.get("original_query") or state.get("query", "")
    history = state.get("chat_history", [])
    scope = user_answer_scope(state)
    reference = history[-1][0][:1200] if history and scope != latest else ""
    data = {
        "latest_request": latest,
        "resolved_query": "",
        "reference_question": reference,
        "conversation_coverage": (
            [
                {"question": turn[0], "answer": turn[1]}
                for turn in history[-5:]
                if isinstance(turn, (list, tuple)) and len(turn) >= 2
            ]
            if scope != latest
            else []
        ),
        "coverage_rules": coverage_rules(documents, scope),
    }
    if original_findings and original_findings != "none":
        data["original_draft_findings"] = (
            json.loads(original_findings)
            if isinstance(original_findings, str)
            else original_findings
        )
    return json.dumps(data, ensure_ascii=False)
