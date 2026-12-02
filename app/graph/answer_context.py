"""Bounded model-facing request data, separate from deterministic policy scope."""

import json
import re
from pathlib import Path

from app.services.evidence_policy import (
    _fold,
    _matches_detail_query,
    policy_data,
    request_scope,
)

_REFERENCE = re.compile(
    r"(?i)\b(?:those|these|that|this|it|them|other|others|his|"
    r"ces|ceux|celles|cela|ca|autres|ce|cette|il|elle)\b"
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
                        excerpts.append({"evidence_ref": ref, "text": text})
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


def violation_context(identifiers, documents):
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
    for identifier in identifiers:
        rule = rules.get(identifier.split(":")[0], {})
        pattern = rule.get("personal_support_pattern") or rule.get("support_pattern")
        excerpts = []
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
                if rule.get("section_pattern") and not re.search(
                    rule["section_pattern"], meta.get("section_header", "")
                ):
                    continue
                subject = identifier.partition(":")[2].strip().casefold()
                alias = subject.removeprefix("aws ").removeprefix("apache ")
                for match in re.finditer(pattern, doc.page_content):
                    if subject and alias not in match.group().casefold():
                        continue
                    text = _excerpt(doc.page_content, match)
                    if text:
                        item = {"evidence_ref": ref, "text": text}
                        if item not in excerpts:
                            excerpts.append(item)
        result.append(
            {
                "id": identifier,
                "description": rule.get("description", ""),
                "supporting_text": excerpts[:3],
            }
        )
    return json.dumps(result, ensure_ascii=False)


def question_context(state, documents):
    """Keep latest intent, reference resolution and coverage hints distinct."""
    latest = state.get("original_query") or state.get("query", "")
    resolved = state.get("query", "")
    history = state.get("chat_history", [])
    reference = (
        history[-1][0][:400] if history and _REFERENCE.search(_fold(latest)) else ""
    )
    return json.dumps(
        {
            "latest_request": latest,
            "resolved_query": resolved if resolved != latest else "",
            "reference_question": reference,
            "coverage_rules": coverage_rules(documents, request_scope(state)),
        },
        ensure_ascii=False,
    )
