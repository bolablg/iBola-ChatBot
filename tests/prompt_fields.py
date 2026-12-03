"""Inspect decoded prompt data while asserting the structured field exists."""

import json

from defusedxml import ElementTree


def prompt_field(text, field):
    root = ElementTree.fromstring("<inputs>" + text + "</inputs>")
    element = root.find(field)
    if element is None and field == "draft_answer":
        element = root.find("answer")
    if element is None and field == "retrieved_evidence":
        element = root.find("context")
    if element is None and field == "user_question":
        element = root.find("question")
    assert element is not None, f"Missing prompt field: {field}"
    return element.text or ""


def latest_question(text, field="user_question"):
    """Read current scope from either a plain or structured request envelope."""
    value = prompt_field(text, field)
    if value.startswith("{"):
        return json.loads(value)["latest_request"]
    return value
