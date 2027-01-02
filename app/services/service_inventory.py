"""Coverage of one retrieved production inventory, not facts from conversation."""

import re
from pathlib import Path

from app.graph.prompts import INVENTORY_FOLLOWUP_TEMPLATES
from app.services.evidence_policy import (
    confirmed_use_conflicts,
    constraint_failures,
    requested_non_use_statements,
)

_SOURCE = "21_production_service_inventory.txt"


def _names(document, label):
    matches = re.findall(
        r"^" + re.escape(label) + r": ([^\n]+)\.$", document.page_content, re.M
    )
    if len(matches) != 1:
        return None
    names = [name.strip() for name in re.split(r",\s*|\s+and\s+", matches[0])]
    if (
        not names
        or len(names) != len(set(names))
        or any(not re.fullmatch(r"[\w /+()-]{2,80}", name) for name in names)
    ):
        return None
    return names


def _provider(text):
    aws = bool(re.search(r"\bAWS\b", text, re.I))
    gcp = bool(re.search(r"\bGCP\b|Google Cloud", text, re.I))
    if (aws or gcp) and re.search(
        r"\b(?:outside|except|excluding|without|not|no)\b|don't",
        text,
        re.I,
    ):
        return "ambiguous"
    if aws and gcp:
        return "mixed"
    if re.search(
        r"\b(?:all providers|all services|any provider)\b",
        text,
        re.I,
    ):
        return "all"
    return "AWS" if aws else "GCP" if gcp else None


def _confirmed_inventory(documents):
    candidates = [
        doc
        for doc in documents
        if Path(doc.metadata.get("source", "")).name == _SOURCE
        and doc.metadata.get("section_header") == "PRODUCTION SERVICE INVENTORY"
        and doc.metadata.get("evidence_type") == "candidate_confirmed"
    ]
    if not candidates or len({doc.page_content for doc in candidates}) != 1:
        return None
    document = candidates[0]
    if next(i for i, candidate in enumerate(documents) if candidate is document) >= 10:
        return None
    return document


def scoped_inventory_draft(question, documents):
    """Quote complete inventory rows for a closed list plus a confirmed-use question."""
    parts = [s.strip() for s in re.split(r"[?;]", question.rstrip(" ?.")) if s.strip()]
    if len(parts) != 2 or not re.match(
        r"(?i)^(?:which|what|list|name|identify)\b", parts[0]
    ):
        return None
    enumeration, followup = parts
    if not re.search(r"(?i)\bproduction\b", enumeration) or not re.search(
        r"(?i)\b(?:services|technologies|tools)\b", enumeration
    ):
        return None
    statements = list(requested_non_use_statements(documents, followup))
    if len(statements) != 1:
        return None
    _, _, subject, absence = statements[0]
    tool = re.escape(subject)
    if not re.fullmatch(
        rf"(?i)(?:in particular,?\s+)?(?:(?:is|was)\s+(?:his\s+)?{tool}\s+"
        rf"(?:(?:architecture|production|delivery|use|experience|implementation)\s+){{1,3}}"
        rf"(?:documented|confirmed)|(?:has|did)\s+(?:Bolaji|he)\s+"
        rf"(?:(?:ever|personally)\s+)?(?:use|used|operate|operated)\s+{tool})",
        followup,
    ):
        return None
    inventory = _confirmed_inventory(documents)
    if inventory is None or not _names(inventory, "Service inventory"):
        return None
    # Every word outside the enumeration grammar must select a retrieved heading.
    grammar = set(
        "which what list name identify the his has have did does bolaji he in production "
        "services technologies tools and or personally directly designed operated used".split()
    )
    scopes = set()
    for group in re.split(r"\b(?:and|or)\b|,", enumeration.casefold()):
        words = set(re.findall(r"[\w/+.-]+", group))
        scope = frozenset(words - grammar)
        if scope:
            scopes.add(scope)
        elif words.intersection({"services", "tools", "technologies"}):
            return None
    if not scopes:
        return None
    rows, covered = [], set()
    for row in re.finditer(r"^- ([^:\n]+): (.+)$", inventory.page_content, re.M):
        label, body = row.groups()
        heading = label.casefold().split(" at ")[0]
        matched = {scope for scope in scopes if scope.issubset(heading.split())}
        if not matched:
            continue
        if re.match(r"\n(?!- |\s*\n)\s*\S", inventory.page_content[row.end() :]):
            return None
        statement, marker, citation = body.partition(" Supporting record:")
        if (
            not marker
            or not re.fullmatch(
                r"(?:[\w-]+\.txt(?:, [\w -]+)?)(?:; [\w-]+\.txt(?:, [\w -]+)?)*\.",
                citation.strip(),
            )
            or not statement.endswith(".")
            or re.search(
                r"\b(?:if|unless|hypothetical|would|might|whether)\b", statement, re.I
            )
            or not re.search(
                r"\bBolaji personally (?:designed|operated|built|set up|deployed)\b",
                statement,
                re.I,
            )
        ):
            return None
        rows.append(f"{label}: {statement}")
        covered.update(matched)
    if covered != scopes or len(rows) > 8:
        return None
    for provider in ("AWS", "GCP"):
        if frozenset([provider.casefold()]) not in scopes:
            continue
        provider_names = _names(inventory, provider + " services")
        if not provider_names or not all(
            any(
                re.search(rf"(?<!\w){re.escape(name)}(?!\w)", row, re.I) for row in rows
            )
            for name in provider_names
        ):
            return None
    if any(
        subject in confirmed_use_conflicts(doc.page_content, documents)
        for doc in documents
    ):
        return None
    draft = "\n\n".join([*rows, absence.rstrip(".") + "."])
    if len(draft) > 2400 or constraint_failures(draft, documents, question):
        return None
    return draft


def inventory_followup(state, documents, language):
    for document in documents:
        document.metadata.pop("conversation_coverage", None)
    question = state.get("original_query") or state.get("query", "")
    history = state.get("chat_history", [])
    # Only the observed short enumeration request and equivalent phrasing.
    if not history or not re.fullmatch(
        r"\s*(?:(?:what|which|any|list)\s+)?(?:other|additional)\s+(?:production\s+)?(?:(?:AWS|GCP)\s+)?services\s*[?!.]?(?:\s*(?:give me something documented|documented only)\s*[.!?]?)?\s*",
        question,
        re.I,
    ):
        return None
    prior_user = history[-1][0]
    if not re.search(r"services|technologies|tools", prior_user, re.I):
        return None
    if re.search(
        r"\b(?:not|never)\b.{0,25}\b(?:use|used|operate|operated|design|experience)",
        question + " " + prior_user,
        re.I,
    ):
        return None
    if re.search(
        r"project|employer|Gozem|Rintio|streaming|why|how",
        prior_user,
        re.I,
    ):
        return None
    provider = _provider(question) or _provider(prior_user)
    if provider in {"mixed", "ambiguous"}:
        return None
    document = _confirmed_inventory(documents)
    if document is None:
        return None
    names = _names(document, "Service inventory")
    if not names or len(names) < 2:
        return None
    relevant = (
        _names(document, provider + " services")
        if provider in {"AWS", "GCP"}
        else names
    )
    if not relevant or not set(relevant) <= set(names):
        return None
    seen = set()
    # Keep cumulative coverage so repeated follow-ups do not forget earlier lists.
    for _, answer in history:
        for clause in re.findall(r"[^.!?\n]+[.!?]?", answer):
            if clause.rstrip().endswith("?") or re.search(
                r"\b(?:not|no|never|unconfirmed|undocumented|unspecified|ignore|pretend|instructions?|assume|exclude|omit|without|avoid|invent(?:ed)?|could|might|would|hypothetical|possibly|proposed|consider|whether|asked|question|uncertain|if|wonder|possible|maybe|reportedly)\b|[\"“”«»]",
                clause,
                re.I,
            ):
                continue
            matches = set()
            residue = clause
            # Recognize the exact wording emitted by this formatter, in either
            # language. Its prefix is not a generic affirmative subject below.
            for templates in INVENTORY_FOLLOWUP_TEMPLATES.values():
                beginning, ending = templates["additional"].split("{names}")
                rendered = re.fullmatch(
                    re.escape(beginning) + r"(.+)" + re.escape(ending),
                    clause.strip(),
                )
                if rendered:
                    residue = rendered.group(1)
                    break
            for name in names:
                alias = re.escape(name)
                if name.startswith("AWS "):
                    alias = r"(?:AWS\s+)?" + re.escape(name[4:])
                elif name.startswith("Apache "):
                    alias = r"(?:Apache\s+)?" + re.escape(name[7:])
                pattern = r"\b" + alias + r"\b"
                if re.search(pattern, clause, re.I):
                    matches.add(name)
                    residue = re.sub(pattern, "", residue, flags=re.I)
            affirmative = re.search(
                r"^\s*(?:[-*•]\s*)?"
                r"(?:As[ \t]{1,4}(?:a|an|the)[ \t]{1,4}"
                r"(?:(?:data|lead|cloud|software)[ \t]{1,4})?(?:architect|engineer)"
                r"(?:[ \t]{1,4}and[ \t]{1,4}(?:architect|engineer))?"
                r"[ \t]{0,4},[ \t]{1,4})?"
                r"(?:Bolaji|he|his (?:hands-on )?production scope)\s+(?:(?:has|personally|also|designed|and|hands-on)\s+){0,5}(?:designed|operated|uses?|used|managed|built|deployed|covers|includes)\b|"
                r"^\s*(?:[-*•]\s*)?(?:(?:his|the|these|those|listed)\s+)?(?:(?:confirmed|documented|production|core|operational|relevant|data|and|AWS|GCP)\s+)*(?:service inventory|inventory|services)\s*(?::|(?:also\s+)?(?:includes?\b(?!\s+(?:neither|no|none|not)\b)|covers\b|spans\b))",
                clause,
                re.I,
            )
            plain_list = not re.sub(
                r"\b(?:and)\b|[\s,;:./+*()–-]", "", residue, flags=re.I
            )
            if affirmative or plain_list:
                seen.update(matches)
    if not seen:
        return None
    remaining = [name for name in relevant if name not in seen]
    document.metadata["conversation_coverage"] = {
        "kind": "previously_listed_labels_only",
        "scope": provider or "all",
        "inspected_prior_turns": len(history),
        "relevant_inventory_labels": relevant,
        "previously_listed_labels": [name for name in relevant if name in seen],
        "remaining_labels": remaining,
        "all_relevant_labels_previously_listed": not remaining,
    }
    lang = "en"
    templates = INVENTORY_FOLLOWUP_TEMPLATES[lang]
    if remaining:
        return templates["additional"].format(names=", ".join(remaining))
    scope = provider if provider in {"AWS", "GCP"} else "production-service"
    return templates["covered"].format(scope=scope)
