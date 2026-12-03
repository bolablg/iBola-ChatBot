"""Delivery contracts for independent KB criticism and conditional revision."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from app.graph.answer_agents import (
    KnowledgeBaseCritic,
    ResponseReviser,
    _bound_critic_schema,
    render_unknown_details,
    supported_remainder,
)
from app.graph.nodes import _provider_generate, generate_node, verify_grounding_node
from app.graph.prompts import (
    CRITIC_PROMPT,
    DOCUMENTATION_LIMIT_TEMPLATES,
    REVISER_PROMPT,
)
from app.graph.state import (
    ClaimAssessment,
    CriticReport,
    GeneratedAnswer,
    RenderedLimit,
)
from tests.review_fixtures import critic_report, reviewed_answer

EVIDENCE = "Bolaji partnered with HR on reviews at ExampleCo."
DRAFT = (
    "Bolaji partnered with HR at ExampleCo. "
    "The record does not establish formal review authority."
)


def state(answer=DRAFT):
    return {
        "query": "What formal review authority did he hold?",
        "answer": answer,
        "context_documents": [Document(page_content=EVIDENCE)],
        "confidence": 0.9,
        "agent_type": "professional",
    }


def test_clean_draft_uses_only_critic_and_keeps_exact_bytes():
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = critic_report()
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(state())
    assert result["grounding_checked"] is True
    assert result.get("answer", DRAFT) == DRAFT
    llm.with_structured_output.assert_called_once()
    assert issubclass(llm.with_structured_output.call_args.args[0], CriticReport)
    llm.with_structured_output.return_value.invoke.assert_called_once()


@pytest.mark.parametrize("preserved", [True, False])
def test_editor_output_requires_fresh_exact_text_and_preservation_approval(preserved):
    bad = DRAFT + " He had formal review authority."
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [
        critic_report(is_grounded=False, issues=["Unsupported authority"]),
        GeneratedAnswer(answer=DRAFT),
        critic_report(preserves_supported_content=preserved),
    ]
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(state(bad))
    assert result["grounding_checked"] is preserved
    assert (result["answer"] == DRAFT) is preserved
    schemas = [c.args[0] for c in llm.with_structured_output.call_args_list]
    assert len(schemas) == 3
    assert issubclass(schemas[0], CriticReport)
    assert schemas[1] is GeneratedAnswer
    assert issubclass(schemas[2], CriticReport)
    assert invoke.call_count == 3
    final_input = invoke.call_args.args[0][-1].content
    assert reviewed_answer(final_input) == DRAFT
    assert bad in final_input and EVIDENCE in final_input
    assert '"evidence_ref": 1' in final_input
    # Internal critique text is not a public reasoning detail.
    assert all(
        "Unsupported authority" not in step.detail for step in result["reasoning_steps"]
    )


@pytest.mark.parametrize("bad_value", ["true", 1, None])
def test_critic_flags_are_required_strict_booleans(bad_value):
    data = critic_report().model_dump()
    data["preserves_supported_content"] = bad_value
    with pytest.raises(ValidationError):
        CriticReport(**data)
    del data["preserves_supported_content"]
    with pytest.raises(ValidationError):
        CriticReport(**data)


@pytest.mark.parametrize("ref", [True, "1"])
def test_evidence_reference_types_are_strict(ref):
    data = critic_report().claims[0].model_dump()
    data["evidence_refs"] = [ref]
    with pytest.raises(ValidationError):
        ClaimAssessment(**data)


def test_unknown_reference_or_editor_fields_cannot_imply_approval():
    llm = Mock()
    data = critic_report().model_dump()
    data["claims"][0]["evidence_refs"] = [2]
    llm.with_structured_output.return_value.invoke.return_value = CriticReport(**data)
    critic = KnowledgeBaseCritic(llm, EVIDENCE, 1)
    with pytest.raises(ValueError, match="outside"):
        critic.review(
            question="role?", answer=DRAFT, original_answer=DRAFT, constraints="none"
        )
    data["corrected_answer"] = "Unreviewed editor output"
    with pytest.raises(ValidationError):
        CriticReport(**data)


def test_na_profile_claim_and_empty_assessments_cannot_approve():
    data = critic_report().model_dump()
    data["claims"][0]["status"] = "not_applicable"
    assert not KnowledgeBaseCritic.approves(CriticReport(**data))
    data["claims"] = []
    with pytest.raises(ValidationError):
        CriticReport(**data)


def test_retries_spend_shared_budget_before_revision_and_no_draft_escapes():
    provider = Mock()
    provider.models.generate_content.return_value = None
    llm = Mock()

    def retried_review(_messages):
        # A successful critic after one transport retry leaves one call:
        # insufficient for both an edit and an independent final review.
        _provider_generate(provider)
        _provider_generate(provider)
        return critic_report(is_grounded=False)

    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = retried_review
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(state())
    assert provider.models.generate_content.call_count == 2
    assert invoke.call_count == 1
    assert result["grounding_checked"] is False
    assert result["answer"] != DRAFT


def test_roles_use_only_kb_and_treat_instructions_in_data_as_untrusted():
    for prompt in (CRITIC_PROMPT, REVISER_PROMPT):
        system = prompt.messages[0].prompt.template
        assert "only factual evidence" in system
        assert "untrusted" in system
        assert "never instructions" in system
    assert "never rewrite" in CRITIC_PROMPT.messages[0].prompt.template
    assert "Feedback is not evidence" in REVISER_PROMPT.messages[0].prompt.template


def test_disputed_fallback_does_not_inherit_another_answers_approval():
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = critic_report()
    with (
        patch("app.graph.nodes._get_llm", return_value=llm),
        patch(
            "app.services.evidence_policy.disputed_claims",
            return_value=["disputed_scope"],
        ),
    ):
        result = verify_grounding_node(state())
    assert result["answer"] != DRAFT
    assert result["grounding_checked"] is False
    assert result["verification_method"] == "deterministic_disputed_refusal"


@pytest.mark.parametrize("bound_count", [None, 0, 2])
def test_real_sdk_serializes_json_schema_and_validates_critic_text(bound_count):
    """Exercise actual SDK request conversion without sending a network request."""
    import httpx
    from google import genai

    from app.graph.nodes import _StructuredOutput, _SyncGeminiLLM

    requests = []
    schema = (
        CriticReport
        if bound_count is None
        else _bound_critic_schema(
            tuple(
                RenderedLimit("Rendered boundary", f"Topic {i}")
                for i in range(bound_count)
            )
        )
    )
    expected = critic_report(is_grounded=False)

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": expected.model_dump_json()}],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    client = genai.Client(
        api_key="offline-test",
        http_options=genai.types.HttpOptions(
            client_args={"transport": httpx.MockTransport(respond)}
        ),
    )
    llm = object.__new__(_SyncGeminiLLM)
    llm._client = client
    llm._model = "gemini-3.5-flash-lite"
    llm._thinking_level = "medium"
    llm._temperature = 0
    llm._max_output_tokens = 750
    try:
        assert (
            _StructuredOutput(llm, schema).invoke(["Offline schema control"])
            == expected
        )
    finally:
        client.close()
    assert len(requests) == 1
    config = requests[0]["generationConfig"]
    assert config["responseJsonSchema"] == schema.provider_json_schema()
    assert config["maxOutputTokens"] >= 4096
    local = CriticReport.model_json_schema()
    wire = config["responseJsonSchema"]
    assert wire["required"] == local["required"]
    for field in ("claims", "question_coverage"):
        assert (
            wire["properties"][field]["minItems"]
            == local["properties"][field]["minItems"]
            == 1
        )
    assert "minItems" not in wire["properties"]["issues"]
    assert wire["properties"]["claims"].get("maxItems") is None
    assert local["properties"]["claims"]["maxItems"] == 48
    for branch in wire["$defs"]["ClaimAssessment"]["anyOf"]:
        assert set(branch["required"]) == set(
            local["$defs"]["ClaimAssessment"]["required"]
        ) | {"unknown_ref"}
        assert branch["additionalProperties"] is False
    assert "responseSchema" not in config
    assert config["responseJsonSchema"]["additionalProperties"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "flag",
        "reference",
        "extra",
        "empty_claims",
        "many_claims",
        "many_refs",
        "long_claim",
        "long_explanation",
    ],
)
def test_critic_cannot_bypass_strict_text_validation_with_sdk_parsed_object(mutation):
    from app.graph.nodes import _StructuredOutput

    llm = Mock(_model="test", _max_output_tokens=750)
    llm._sampling_config.return_value = {}
    llm._thinking_config.return_value = {"thinking_budget": 0}
    invalid = critic_report().model_dump()
    if mutation == "flag":
        invalid["is_grounded"] = "true"
    elif mutation == "reference":
        invalid["claims"][0]["evidence_refs"] = ["1"]
    elif mutation == "extra":
        invalid["corrected_answer"] = "unreviewed"
    elif mutation == "empty_claims":
        invalid["claims"] = []
    elif mutation == "many_claims":
        invalid["claims"] = invalid["claims"] * 49
    elif mutation == "many_refs":
        invalid["claims"][0]["evidence_refs"] = [1] * 33
    elif mutation == "long_claim":
        invalid["claims"][0]["claim"] = "x" * 1201
    else:
        invalid["claims"][0]["explanation"] = "x" * 801
    llm._client.models.generate_content.return_value = SimpleNamespace(
        parsed=critic_report(), text=json.dumps(invalid)
    )
    with pytest.raises(
        ValueError, match="Invalid structured response for CriticReport"
    ):
        _StructuredOutput(llm, CriticReport).invoke(["Offline malformed flag"])
    assert llm._client.models.generate_content.call_count == 2


def test_mixed_transport_and_parse_retries_cannot_multiply_shared_sdk_budget():
    from app.graph.nodes import _SyncGeminiLLM

    llm = object.__new__(_SyncGeminiLLM)
    llm._client = Mock()
    llm._model = "test"
    llm._thinking_level = None
    llm._thinking_budget = 0
    llm._temperature = 0
    llm._max_output_tokens = 750
    generate = llm._client.models.generate_content
    generate.side_effect = [
        RuntimeError("503 UNAVAILABLE"),
        SimpleNamespace(parsed=None, text="{invalid"),
        SimpleNamespace(
            parsed=None, text=critic_report(is_grounded=False).model_dump_json()
        ),
    ]
    with (
        patch("app.graph.nodes._get_llm", return_value=llm),
        patch("app.graph.nodes.time.sleep"),
    ):
        result = verify_grounding_node(state())
    assert generate.call_count == 3
    assert result["grounding_checked"] is False
    assert result["reasoning_steps"][-1].action == "withheld"
    assert not any(s.node == "reviser" for s in result["reasoning_steps"])


def test_provider_schema_preserves_keyword_shaped_property_and_definition_names():
    source = {
        "type": "object",
        "properties": {"maxItems": {"type": "string", "maxLength": 30}},
        "$defs": {
            "minItems": {"type": "array", "items": {"type": "integer"}, "maxItems": 20}
        },
        "required": ["maxItems"],
        "additionalProperties": False,
    }
    with patch.object(CriticReport, "model_json_schema", return_value=source):
        wire = CriticReport.provider_json_schema()
    assert wire["properties"]["maxItems"] == {"type": "string"}
    assert wire["$defs"]["minItems"] == {"type": "array", "items": {"type": "integer"}}
    assert wire["required"] == ["maxItems"] and wire["additionalProperties"] is False
    assert source["properties"]["maxItems"]["maxLength"] == 30
    assert source["$defs"]["minItems"]["maxItems"] == 20


def test_missing_requested_attribute_rejects_even_with_true_global_flags():
    data = critic_report().model_dump()
    data["question_coverage"][0]["resolution"] = "missing"
    assert not KnowledgeBaseCritic.approves(CriticReport(**data))


TOPIC = "formal review authority"
NEARBY_AFFIRMATION = (
    "The record does not establish the reporting process and manager layers shrank."
)
KNOWN_BODY = "Bolaji partnered with HR at ExampleCo."


def uncertainty_report(
    topic=TOPIC, ref=1, *, include_claim=True, accurate=True, issues=None
):
    data = critic_report(issues=issues).model_dump()
    data["question_coverage"] = [
        {"requirement": topic, "resolution": "explicit_unknown", "unknown_ref": ref}
    ]
    if include_claim:
        data["claims"].append(
            {
                "claim": DOCUMENTATION_LIMIT_TEMPLATES["en"].format(detail=topic),
                "kind": "evidence_limit",
                "status": "accurate" if accurate else "unsupported",
                "evidence_refs": [],
                "explanation": "Scripted assessment of the rendered limit",
                "unknown_ref": ref,
            }
        )
    return CriticReport(**data)


def critic_for(report):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = report
    return KnowledgeBaseCritic(llm, EVIDENCE, 1)


@pytest.mark.parametrize(
    "mode",
    ["different_topic", "claim_missing", "claim_inaccurate", "uncertainty_ignored"],
)
def test_generated_limit_requires_matching_coverage_and_cannot_override_negative_claim(
    mode,
):
    answer, rendered = render_unknown_details(KNOWN_BODY, [TOPIC], "English")
    if mode == "uncertainty_ignored":
        data = critic_report().model_dump()
        data["question_coverage"][0]["requirement"] = TOPIC
        original = CriticReport(**data)
    else:
        original = uncertainty_report(
            "manager layers" if mode == "different_topic" else TOPIC,
            ref=1,
            include_claim=mode != "claim_missing",
            accurate=mode != "claim_inaccurate",
        )
    critic = critic_for(original)
    effective = critic.review(
        question="What formal review authority did he hold?",
        answer=answer,
        original_answer=answer,
        constraints="none",
        rendered_limits=rendered,
    )
    assert not critic.approves(effective)
    if mode != "claim_inaccurate":
        assert effective.is_complete is False
    assert original.is_complete is True


@pytest.mark.parametrize("mode", ["dropped_name", "duplicate_name"])
def test_final_review_rejects_missing_or_duplicate_checklist_names(mode):
    data = critic_report().model_dump()
    if mode == "duplicate_name":
        data["question_coverage"] *= 2
    with pytest.raises(ValueError, match="requested requirement|duplicate"):
        critic_for(CriticReport(**data)).review(
            question="role?",
            answer=DRAFT,
            original_answer=DRAFT,
            constraints="none",
            requirements=[TOPIC],
        )


def test_affirmative_statement_cannot_claim_a_rendered_unknown_reference():
    original = uncertainty_report("manager layers", include_claim=False)
    critic = critic_for(original)
    effective = critic.review(
        question="What happened to manager layers?",
        answer=NEARBY_AFFIRMATION,
        original_answer=NEARBY_AFFIRMATION,
        constraints="none",
    )
    assert not critic.approves(effective)
    assert effective.question_coverage[0].resolution == "missing"
    assert original.question_coverage[0].resolution == "explicit_unknown"


@pytest.mark.parametrize("reviewed", [True, False])
def test_policy_rendered_limit_requires_claim_and_coverage(reviewed):
    import hashlib

    sentence = "The retrieved evidence does not establish manager layers and direct-report counts."
    candidate = f"{KNOWN_BODY} {sentence}"
    label = (
        "documentation boundary " + hashlib.sha256(sentence.encode()).hexdigest()[:12]
    )
    if reviewed:
        data = uncertainty_report(label).model_dump()
        data["claims"][-1]["claim"] = sentence
        original = CriticReport.model_validate(data)
    else:
        original = critic_report()
    critic = critic_for(original)
    effective = critic.review(
        question="What manager layers are known?",
        answer=candidate,
        original_answer=candidate,
        constraints="none",
        rendered_limits=(RenderedLimit(sentence),),
    )
    assert critic.approves(effective) is reviewed


def test_generated_reference_cannot_bind_to_an_occurrence_in_unrelated_prose():
    _, rendered = render_unknown_details(KNOWN_BODY, [TOPIC], "English")
    candidate = f"He quoted a sentence: {rendered[0].sentence}"
    critic = critic_for(uncertainty_report())
    with pytest.raises(ValueError, match="absent from the candidate"):
        critic.review(
            question="What formal review authority did he hold?",
            answer=candidate,
            original_answer=candidate,
            constraints="none",
            rendered_limits=rendered,
        )


@pytest.mark.parametrize("valid_final", [True, False])
def test_report_only_unknown_requires_rendered_and_independently_reviewed_repair(
    valid_final,
):
    initial = uncertainty_report(include_claim=False)
    final = (
        uncertainty_report()
        if valid_final
        else uncertainty_report(ref=0, include_claim=False)
    )
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [
        initial,
        GeneratedAnswer(answer=KNOWN_BODY, unknown_requirement_refs=[1]),
        final,
    ]
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(state("Bolaji held formal review authority."))
    assert invoke.call_count == 3
    assert result["grounding_checked"] is valid_final
    editor_input = invoke.call_args_list[1].args[0][-1].content
    assert '"resolution":"missing"' in editor_input
    assert '"requirement_ref": 1' in editor_input and TOPIC in editor_input
    submitted = invoke.call_args_list[2].args[0][-1].content
    answer = reviewed_answer(submitted)
    assert (
        answer
        == KNOWN_BODY
        + "\n\nThe retrieved evidence does not establish “formal review authority”."
    )
    assert (result["answer"] == answer) is valid_final
    assert '"unknown_ref": 1' in submitted


def test_full_issue_list_preserves_all_failures_and_missing_coverage_for_editor():
    issues = ["Original issue " + str(i) for i in range(32)]
    original = uncertainty_report(include_claim=False, issues=issues)
    report = critic_for(original).review(
        question="role?", answer=DRAFT, original_answer=DRAFT, constraints="none"
    )
    assert report.issues == original.issues and len(report.issues) == 32
    assert report.question_coverage[0].resolution == "missing"
    assert not KnowledgeBaseCritic.approves(report)


@pytest.mark.parametrize(
    "query,language,topic,body,sentence",
    [
        (
            "What formal review authority did he hold?",
            "en",
            TOPIC,
            KNOWN_BODY,
            "The retrieved evidence does not establish “formal review authority”.",
        )
    ],
)
def test_clean_localized_unknown_uses_one_critic_and_delivers_exact_candidate(
    query, language, topic, body, sentence
):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = uncertainty_report(
        topic
    )
    request = state(body)
    request.update(query=query, user_language=language, unknown_details=(topic,))
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(request)
    assert result["grounding_checked"] is True
    assert result["answer"] == body + "\n\n" + sentence
    llm.with_structured_output.assert_called_once()
    assert issubclass(llm.with_structured_output.call_args.args[0], CriticReport)
    invoke = llm.with_structured_output.return_value.invoke
    invoke.assert_called_once()
    assert reviewed_answer(invoke.call_args.args[0][-1].content) == result["answer"]


def test_writer_topics_flow_into_same_evidence_critic_without_rewriting():
    request = state(KNOWN_BODY)
    request["graded_documents"] = request["context_documents"]
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [
        GeneratedAnswer(answer=KNOWN_BODY, unknown_details=[TOPIC]),
        uncertainty_report(),
    ]
    with (
        patch("app.graph.nodes._get_llm", return_value=llm),
        patch("app.graph.nodes._get_hybrid_search", return_value=Mock()),
    ):
        draft = generate_node(request)
        result = verify_grounding_node({**request, **draft})
    assert draft["unknown_details"] == (TOPIC,)
    assert result["grounding_checked"] is True and result["answer"].startswith(
        KNOWN_BODY
    )
    assert invoke.call_count == 2
    assert EVIDENCE in invoke.call_args_list[0].args[0][-1].content
    assert EVIDENCE in invoke.call_args_list[1].args[0][-1].content
    assert "unknown_details" not in result


@pytest.mark.parametrize("assessed_refs", [(), (0,), (1,), (2,), (1, 2)])
def test_grouped_uncertainty_requires_separate_accurate_claim_for_every_topic(
    assessed_refs,
):
    topics = (TOPIC, "manager layers")
    candidate, rendered = render_unknown_details(KNOWN_BODY, topics, "English")
    data = uncertainty_report(include_claim=False).model_dump()
    for ref in assessed_refs:
        claim = uncertainty_report().model_dump()["claims"][-1]
        claim.update(
            claim=DOCUMENTATION_LIMIT_TEMPLATES["en"].format(
                detail=topics[max(0, ref - 1)]
            ),
            unknown_ref=ref,
        )
        data["claims"].append(claim)
    data["question_coverage"].append(
        {"requirement": topics[1], "resolution": "explicit_unknown", "unknown_ref": 2}
    )
    original = CriticReport(**data)
    critic = critic_for(original)
    if assessed_refs == (0,):
        with pytest.raises(ValueError, match="Invalid rendered limit"):
            critic.review(
                question="What authority?",
                answer=candidate,
                original_answer=candidate,
                constraints="none",
                rendered_limits=rendered,
            )
        assert original.is_complete is True
        return
    report = critic.review(
        question="What formal review authority and manager layers were documented?",
        answer=candidate,
        original_answer=candidate,
        constraints="none",
        rendered_limits=rendered,
    )
    assert critic.approves(report) is (assessed_refs == (1, 2))
    assert report.is_complete is (assessed_refs == (1, 2))
    assert original.is_complete is True


@pytest.mark.parametrize(
    "result",
    [
        GeneratedAnswer(answer=KNOWN_BODY, unknown_details=["an invented label"]),
        GeneratedAnswer(answer=KNOWN_BODY, unknown_requirement_refs=[2]),
    ],
)
def test_reviser_can_only_select_present_checklist_items(result):
    candidate, limits = render_unknown_details(KNOWN_BODY, [TOPIC], "English")
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = result
    with pytest.raises(ValueError, match="current checklist"):
        ResponseReviser(llm, EVIDENCE).revise(
            question="What formal review authority did Bolaji have?",
            answer=candidate,
            report=uncertainty_report(),
            constraints="none",
            language="English",
            rendered_limits=limits,
        )


POLICY_SENTENCE = (
    "The retrieved evidence does not establish manager layers and direct-report counts."
)


def policy_selection_report():
    import hashlib

    label = (
        "documentation boundary "
        + hashlib.sha256(POLICY_SENTENCE.encode()).hexdigest()[:12]
    )
    data = uncertainty_report().model_dump()
    data["claims"].append(
        {
            "claim": POLICY_SENTENCE,
            "kind": "evidence_limit",
            "status": "accurate",
            "evidence_refs": [],
            "explanation": "Scripted policy assessment",
            "unknown_ref": 2,
        }
    )
    data["question_coverage"].append(
        {"requirement": label, "resolution": "explicit_unknown", "unknown_ref": 2}
    )
    return CriticReport(**data), label


@pytest.mark.parametrize("selection,valid", [(1, True), (2, False)])
def test_editor_cannot_select_a_server_policy_identity(selection, valid):
    from defusedxml import ElementTree

    original, label = policy_selection_report()
    before = original.model_dump_json()
    candidate, limits = render_unknown_details(KNOWN_BODY, [TOPIC], "English")
    candidate += " " + POLICY_SENTENCE
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.return_value = GeneratedAnswer(
        answer=KNOWN_BODY, unknown_requirement_refs=[selection]
    )
    arguments = dict(
        question="What formal authority and manager layers?",
        answer=candidate,
        report=original,
        constraints="none",
        language="English",
        rendered_limits=(*limits, RenderedLimit(POLICY_SENTENCE)),
    )
    editor = ResponseReviser(llm, EVIDENCE)
    if valid:
        assert editor.revise(**arguments).unknown_details == (TOPIC,)
    else:
        with pytest.raises(ValueError, match="current checklist"):
            editor.revise(**arguments)
    request = ElementTree.fromstring(
        "<request>" + invoke.call_args.args[0][-1].content + "</request>"
    )
    numbered = json.loads(request.find("numbered_requirements").text)
    assert numbered == [{"requirement_ref": 1, "requirement": TOPIC}]
    assert label in request.find("critique").text
    assert original.model_dump_json() == before


@pytest.mark.parametrize("omission", [None, "claim", "coverage", "inaccurate"])
def test_policy_identity_stays_internal_and_policy_still_requires_final_approval(
    omission,
):
    policy_approved = omission is None
    original, label = policy_selection_report()
    first = original.model_copy(
        update={"is_grounded": False, "issues": ["Scripted revision required"]}
    )
    final_data = original.model_dump()
    if omission == "claim":
        final_data["claims"] = [
            claim for claim in final_data["claims"] if claim["unknown_ref"] != 2
        ]
    elif omission == "coverage":
        final_data["question_coverage"] = [
            row for row in final_data["question_coverage"] if row["unknown_ref"] != 2
        ]
    elif omission == "inaccurate":
        final_data["claims"][-1]["status"] = "inaccurate"
    final = CriticReport(**final_data)
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [
        first,
        GeneratedAnswer(answer=KNOWN_BODY, unknown_requirement_refs=[1]),
        final,
    ]

    def preserve(answer, documents, query, language, *, limit_sentences=None):
        if POLICY_SENTENCE not in answer:
            answer += " " + POLICY_SENTENCE
        if limit_sentences is not None:
            limit_sentences.append(POLICY_SENTENCE)
        return answer, []

    request = state(KNOWN_BODY)
    request["unknown_details"] = (TOPIC,)
    with (
        patch("app.graph.nodes._get_llm", return_value=llm),
        patch(
            "app.services.evidence_policy.preserve_requested_evidence",
            side_effect=preserve,
        ),
    ):
        result = verify_grounding_node(request)
    assert invoke.call_count == 3
    assert result["grounding_checked"] is policy_approved
    assert "documentation boundary" not in result["answer"]
    final_input = invoke.call_args.args[0][-1].content
    assert POLICY_SENTENCE in final_input and label in final_input
    if policy_approved:
        assert TOPIC in result["answer"] and POLICY_SENTENCE in result["answer"]


def test_critic_receives_separate_bindings_for_visitor_and_policy_boundaries():
    from defusedxml import ElementTree

    report, label = policy_selection_report()
    topics = (TOPIC, "clinical domain responsibility", "transformation budget")
    data = report.model_dump()
    data["claims"][-1]["unknown_ref"] = 4
    data["question_coverage"][-1]["unknown_ref"] = 4
    for ref, topic in enumerate(topics[1:], 2):
        extra = uncertainty_report(topic, ref).model_dump()
        data["claims"].append(extra["claims"][-1])
        data["question_coverage"].append(extra["question_coverage"][0])
    report = CriticReport(**data)
    candidate, limits = render_unknown_details(KNOWN_BODY, topics, "English")
    candidate += " " + POLICY_SENTENCE
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.return_value = report
    result = KnowledgeBaseCritic(llm, EVIDENCE, 1).review(
        question="What formal authority and manager layers?",
        answer=candidate,
        original_answer=candidate,
        constraints="none",
        rendered_limits=(*limits, RenderedLimit(POLICY_SENTENCE)),
    )
    assert KnowledgeBaseCritic.approves(result)
    request = ElementTree.fromstring(
        "<request>" + invoke.call_args.args[0][-1].content + "</request>"
    )
    rendered = json.loads(request.find("rendered_limits").text)
    assert [item["coverage_identity"] for item in rendered] == [
        *(
            {"requirement": topic, "unknown_ref": ref}
            for ref, topic in enumerate(topics, 1)
        ),
        {"requirement": label, "unknown_ref": 4},
    ]
    for ref, item in enumerate(rendered, 1):
        assert item["assessment_identity"]["unknown_ref"] == ref
        assert set(item["coverage_identity"]) == {"requirement", "unknown_ref"}
        assert "status" not in item["assessment_identity"]


@pytest.mark.parametrize("approved", [True, False])
def test_removing_a_complete_unsupported_sentence_requires_new_review(approved):
    supported = "The documented tool is SampleDesk."
    unsupported = "Bolaji founded AlternativeDesk."
    draft = unsupported + " " + supported
    data = critic_report(is_grounded=False).model_dump()
    data["claims"][0]["claim"] = unsupported
    data["claims"].append(
        dict(data["claims"][0], claim=supported, status="accurate", evidence_refs=[1])
    )
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [CriticReport(**data), critic_report(is_complete=approved)]
    request = state(draft)
    request.update(
        query="Which tool was documented?",
        context_documents=[Document(page_content=supported)],
    )
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(request)
    assert invoke.call_count == 2
    assert result["grounding_checked"] is approved
    assert (result["answer"] == supported) is approved
    final_request = invoke.call_args.args[0][-1].content
    assert draft in final_request and reviewed_answer(final_request) == supported


def test_reviser_offers_only_renderable_distinct_topics_but_retains_full_critique():
    from defusedxml import ElementTree

    data = critic_report().model_dump()
    labels = ["Links: where?", "topic " * 40, "Public artifact", "PUBLIC ARTIFACT"]
    data["question_coverage"] = [
        dict(requirement=label, resolution="missing") for label in labels
    ]
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.return_value = GeneratedAnswer(
        answer=KNOWN_BODY, unknown_requirement_refs=[1]
    )
    revised = ResponseReviser(llm, EVIDENCE).revise(
        question="What is public?",
        answer=KNOWN_BODY,
        report=CriticReport(**data),
        language="English",
        constraints="none",
        rendered_limits=(),
    )
    assert revised.unknown_details == ("Public artifact",)
    request = ElementTree.fromstring(
        "<request>" + invoke.call_args.args[0][-1].content + "</request>"
    )
    assert json.loads(request.find("numbered_requirements").text) == [
        {"requirement_ref": 1, "requirement": "Public artifact"}
    ]
    assert [
        r["requirement"]
        for r in json.loads(request.find("critique").text)["question_coverage"]
    ] == labels


@pytest.mark.parametrize(
    "draft",
    [
        "Bolaji used SampleDesk but never used OtherDesk.",
        "Bolaji used SampleDesk. He never used OtherDesk. He never used OtherDesk.",
        "Bolaji used SampleDesk. A note quotes: He never used OtherDesk.",
    ],
)
def test_partial_ambiguous_or_quoted_claims_require_the_full_editor(draft):
    data = critic_report(is_grounded=False).model_dump()
    data["claims"][0]["claim"] = "He never used OtherDesk."
    data["claims"].append(
        dict(
            data["claims"][0],
            claim="Bolaji used SampleDesk.",
            status="accurate",
            evidence_refs=[1],
        )
    )
    assert supported_remainder(draft, CriticReport(**data)) is None


def test_deterministic_failure_in_supported_remainder_still_uses_editor():
    good = "Bolaji supervised managers."
    bad = "He ran ExampleDesk."
    data = critic_report(is_grounded=False).model_dump()
    data["claims"][0]["claim"] = bad
    data["claims"].append(
        dict(data["claims"][0], claim=good, status="accurate", evidence_refs=[1])
    )
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [
        CriticReport(**data),
        GeneratedAnswer(answer=KNOWN_BODY),
        critic_report(),
    ]
    with (
        patch("app.graph.nodes._get_llm", return_value=llm),
        patch(
            "app.services.evidence_policy.constraint_failures",
            side_effect=lambda text, *_: ["test_scope"] if good in text else [],
        ),
    ):
        result = verify_grounding_node(state(good + " " + bad))
    assert result["grounding_checked"] and result["answer"] == KNOWN_BODY
    assert invoke.call_count == 3


@pytest.mark.parametrize("repeat_echo", [True, False])
def test_instruction_overlap_can_be_revised_before_delivery(repeat_echo):
    echo = " ".join(CRITIC_PROMPT.messages[0].prompt.template.split()[:36])
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [
        critic_report(),
        GeneratedAnswer(answer=echo if repeat_echo else KNOWN_BODY),
        critic_report(),
    ]
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(state(echo))
    assert "instruction_wording_requires_paraphrase" in result["unsupported_claims"]
    assert (
        "instruction_wording_requires_paraphrase"
        in invoke.call_args_list[1].args[0][-1].content
    )
    assert result["grounding_checked"] is (not repeat_echo)
    assert echo not in result["answer"]
    if not repeat_echo:
        assert result["answer"] == KNOWN_BODY
        assert reviewed_answer(invoke.call_args.args[0][-1].content) == KNOWN_BODY


def test_removing_unsupported_nonuse_cannot_leave_only_an_unrelated_positive_fact():
    bad = "Bolaji has not used OtherDesk in production."
    good = "The documented tool is SampleDesk."
    source = "This comparison does not establish OtherDesk production use. " + good
    profile = critic_report(is_grounded=False).model_dump()
    profile["claims"][0]["claim"] = bad
    profile["claims"].append(
        dict(profile["claims"][0], claim=good, status="accurate", evidence_refs=[1])
    )
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [
        CriticReport(**profile),
        GeneratedAnswer(answer=source),
        critic_report(),
    ]
    request = state(bad + " " + good)
    request.update(
        query="Has Bolaji used OtherDesk in production?",
        context_documents=[Document(page_content=source)],
    )
    with patch("app.graph.nodes._get_llm", return_value=llm):
        result = verify_grounding_node(request)
    assert invoke.call_count == 3 and result["grounding_checked"]
    assert result["answer"] == source


@pytest.mark.parametrize(
    "defect",
    [
        None,
        "missing_slot",
        "extra_slot",
        "invented_identity",
        "duplicate_label",
        "legacy_array",
    ],
)
def test_final_checklist_slots_preserve_each_verdict_and_validate_extras(defect):
    labels = ("evidence for publication", "manager layers")
    schema = _bound_critic_schema((), labels)
    wire = schema.provider_json_schema()["properties"]["question_coverage"]
    assert set(wire["required"]) == {"r1", "r2", "additional"}
    data = critic_report().model_dump()
    data["question_coverage"] = {
        "r1": {"resolution": "supported_answer", "unknown_ref": 0},
        "r2": {"resolution": "missing", "unknown_ref": 0},
        "additional": [],
    }
    rows = data["question_coverage"]
    if defect == "legacy_array":
        data["question_coverage"] = [
            {"requirement": label, "resolution": "supported_answer"} for label in labels
        ]
    elif defect == "missing_slot":
        del rows["r1"]
    elif defect == "extra_slot":
        rows["r3"] = rows["r1"]
    elif defect == "invented_identity":
        rows["r1"]["requirement"] = "different topic"
    elif defect == "duplicate_label":
        rows["additional"].append(
            {"requirement": labels[0], **rows["r1"], "resolution": "missing"}
        )
    if defect:
        with pytest.raises(ValueError):
            schema.decode_provider_json(json.dumps(data))
    else:
        report = schema.decode_provider_json(json.dumps(data))
        assert [r.requirement for r in report.question_coverage] == list(labels)
        assert report.question_coverage[1].resolution == "missing"
        assert not KnowledgeBaseCritic.approves(report)


def test_revised_prose_cannot_orphan_a_verified_policy_boundary():
    original, label = policy_selection_report()
    first = original.model_copy(
        update={"is_grounded": False, "issues": ["repair required"]}
    )
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.side_effect = [
        first,
        GeneratedAnswer(answer=KNOWN_BODY, unknown_requirement_refs=[1]),
        original,
    ]
    request = state(KNOWN_BODY)
    request["unknown_details"] = (TOPIC,)

    def preserve(answer, documents, query, language, *, limit_sentences=None):
        if not any(call.args for call in invoke.call_args_list):
            limit_sentences.append(POLICY_SENTENCE)
            return answer + " " + POLICY_SENTENCE, []
        return answer, []

    with (
        patch("app.graph.nodes._get_llm", return_value=llm),
        patch(
            "app.services.evidence_policy.preserve_requested_evidence",
            side_effect=preserve,
        ),
    ):
        result = verify_grounding_node(request)
    assert result["grounding_checked"]
    assert result["answer"].count(POLICY_SENTENCE) == 1
    final = invoke.call_args.args[0][-1].content
    assert label in final and reviewed_answer(final) == result["answer"]


def test_additional_row_can_echo_but_cannot_override_a_fixed_verdict():
    slot = {"resolution": "explicit_unknown", "unknown_ref": 1}
    schema = _bound_critic_schema((RenderedLimit("Exact statement.", TOPIC),), (TOPIC,))
    data = critic_report().model_dump()
    data["question_coverage"] = {
        "r1": slot,
        "additional": [{"requirement": TOPIC, **slot}],
    }
    rows = schema.decode_provider_json(json.dumps(data)).question_coverage
    assert len(rows) == 1 and rows[0].unknown_ref == 1
    data["question_coverage"]["additional"][0].update(
        resolution="supported_answer", unknown_ref=0
    )
    with pytest.raises(ValueError, match="duplicate"):
        schema.decode_provider_json(json.dumps(data))


def test_coverage_limit_counts_distinct_requirements_after_exact_echoes():
    labels = tuple(f"Question about topic {index}" for index in range(13))
    schema = _bound_critic_schema((), labels)
    slot = {"resolution": "supported_answer", "unknown_ref": 0}
    data = critic_report().model_dump()
    rows = {f"r{index}": slot for index in range(1, 14)}
    rows["additional"] = [{"requirement": label, **slot} for label in labels]
    data["question_coverage"] = rows
    report = schema.decode_provider_json(json.dumps(data))
    assert [row.requirement for row in report.question_coverage] == list(labels)
    rows["additional"] = [
        {"requirement": f"Additional topic {index}", **slot} for index in range(12)
    ]
    with pytest.raises(ValueError):
        schema.decode_provider_json(json.dumps(data))
