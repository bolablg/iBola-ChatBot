"""Language preferences cannot select a separate response implementation."""

from app.graph.answer_agents import render_unknown_details
from app.graph.service import AgenticRAGService


def test_welcome_and_reply_preference_use_english(test_client):
    response = test_client.post(
        "/welcome", json={"session_id": "visitor", "browser_language": "xx-ZZ"}
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["detected_language"] == "en"
    assert payload["welcome_messages"][0].startswith("Hello!")


def test_identity_and_contact_paths_use_english():
    assert (
        "AI assistant"
        in AgenticRAGService._identity_response("session", "xx")["answer"]
    )
    assert "resume" in AgenticRAGService._resume_response("session", "xx")["answer"]


def test_unknown_detail_boundary_uses_english():
    answer, limits = render_unknown_details("", ("scope",), "unknown")
    assert answer == "The retrieved evidence does not establish “scope”."
    assert len(limits) == 1


def test_redirects_use_english_copy_for_each_turn():
    from app.graph.nodes import out_of_scope_node

    for previous, phrase in enumerate(
        ("I can only answer", "Chat ended", "Chat ended")
    ):
        result = out_of_scope_node({"user_language": "xx", "redirect_count": previous})
        assert phrase in result["answer"]
        assert result["redirect_count"] == previous + 1
        assert result["should_end_chat"] == bool(previous)
