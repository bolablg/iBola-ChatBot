"""
LangGraph node functions for the agentic RAG workflow.

Each node takes ``dict`` (state values) and returns a partial ``dict`` update.
Nodes that call the LLM use structured Pydantic outputs for deterministic parsing.
Every node wraps its logic in try/except with graceful fallbacks.
"""

from __future__ import annotations

import json
import logging
import re
import time
from contextvars import ContextVar
from functools import wraps
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.messages import SystemMessage

import config
from app.graph.answer_context import (
    question_context,
    review_claim_findings,
    violation_context,
)
from app.graph.prompts import (
    BATCH_GRADE_PROMPT,
    CONDENSE_PROMPT,
    GENERATE_PROMPT,
    GENERATE_SYSTEM_PROMPTS,
    GUARDRAIL_PROMPT,
    INSUFFICIENT_EVIDENCE_ANSWERS,
    LANGUAGE_RETRY_INSTRUCTION,
    OUT_OF_SCOPE_PROMPT,
    REWRITE_PROMPT,
    STRUCTURED_OUTPUT_RECOVERY_PROMPT,
    TRANSLATE_DRAFT_PROMPT,
    TRANSLATE_PROMPT,
    answer_echoes_prompt,
    format_data_prompt,
)
from app.graph.state import (
    AgentCategory,
    BatchGradeResult,
    CondensedQuery,
    CriticReport,
    GeneratedAnswer,
    GradeDocuments,
    GuardrailScoring,
    QueryRewrite,
    ReasoningStep,
    RenderedLimit,
    RoutingDestination,
)
from app.services.public_facts import public_facts_block

logger = logging.getLogger("ibola.graph")


def _format_history(chat_history: list, turns: int = 3, cap: int | None = 400) -> str:
    """Full recent turns, each capped, for condense/guardrail/rewrite prompts.

    60-80-char summaries starved these sub-agents of the context they need
    to resolve pronouns and topic continuity (measured defect cluster).
    """
    if not chat_history:
        return "(none)"
    recent = chat_history[-turns:]
    return "\n".join(
        f"User: {user[:cap]}\nAssistant: {bot[:cap]}" for user, bot in recent
    )


# ---------------------------------------------------------------------------
# Shared LLM helpers (lazy-initialised singletons)
# ---------------------------------------------------------------------------

_llms: Dict[str, Any] = {}
_hybrid_search = None
_lock = __import__("threading").Lock()
_LLM_TIMEOUT_SECONDS = 15.0
_LLM_MAX_RETRIES = 1
_LLM_MAX_OUTPUT_TOKENS = 750
_STRUCTURED_OUTPUT_RECOVERY_RETRIES = 1
_grounding_provider_calls = ContextVar("grounding_provider_calls", default=None)


def _gemini_prompt_parts(messages):
    instructions = []
    content = []
    for message in messages:
        if isinstance(message, SystemMessage):
            instructions.append(message.content)
        elif isinstance(message, str):
            content.append(message)
        elif hasattr(message, "content"):
            content.append(message.content)
    return "\n\n".join(instructions), "\n\n".join(content)


def _bounded_grounding_calls(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        token = _grounding_provider_calls.set(3)
        try:
            return function(*args, **kwargs)
        finally:
            _grounding_provider_calls.reset(token)

    return wrapped


def _provider_generate(client, **kwargs):
    """Count SDK invocations, including transient and parse retries."""
    remaining = _grounding_provider_calls.get()
    if remaining is not None:
        if remaining <= 0:
            raise RuntimeError("Grounding provider call budget exhausted")
        _grounding_provider_calls.set(remaining - 1)
    return client.models.generate_content(**kwargs)


def _is_transient_llm_error(exc: Exception) -> bool:
    """Return whether a Gemini failure is safe to retry once."""
    status = str(getattr(exc, "status_code", getattr(exc, "code", ""))).lower()
    if status in {"429", "500", "502", "503", "504"}:
        return True

    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "429",
            "500 internal",
            "502 bad gateway",
            "503",
            "504 gateway",
            "resource exhausted",
            "resource_exhausted",
            "rate limit",
            "too many requests",
            "service unavailable",
            "temporarily unavailable",
            "unavailable",
            "high demand",
        )
    )


def _verifier_failure_category(exc: Exception) -> str:
    """Bounded diagnostics, without exposing provider messages or evidence."""
    from json import JSONDecodeError

    from pydantic import ValidationError

    if (
        isinstance(exc, RuntimeError)
        and str(exc) == "Grounding provider call budget exhausted"
    ):
        return "call_budget_exhausted"
    if _is_transient_llm_error(exc):
        return "provider_unavailable"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ValidationError):
        return "schema_validation_failed"
    if isinstance(exc, (TypeError, JSONDecodeError)):
        return "invalid_structured_output"
    if isinstance(exc, ValueError):
        if str(exc).startswith("Invalid structured response for "):
            return "invalid_structured_output"
        return "invalid_request_or_configuration"
    return "verifier_unavailable"


def _invoke_with_retry(call, operation: str):
    """Invoke a Gemini call with bounded retries for transient failures."""
    for attempt in range(_LLM_MAX_RETRIES + 1):
        try:
            return call()
        except Exception as exc:
            final_attempt = attempt >= _LLM_MAX_RETRIES
            if final_attempt or not _is_transient_llm_error(exc):
                raise

            delay = 0.5 * (2**attempt)
            logger.warning(
                "Transient Gemini %s failure (attempt %d/%d): %s; " "retrying in %.1fs",
                operation,
                attempt + 1,
                _LLM_MAX_RETRIES + 1,
                exc,
                delay,
            )
            time.sleep(delay)


def _gemini_messages(messages):
    """Separate application system instructions from text conversation turns.

    Callers construct system messages from the prompt registry. Retrieved text,
    history and questions remain human-message data, even if they contain role
    labels. Reject unsupported inputs instead of silently dropping their meaning.
    """
    from google.genai import types
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    system_parts = []
    contents = []
    for message in messages:
        if isinstance(message, str):
            text, role = message, "user"
        elif isinstance(message, (SystemMessage, HumanMessage, AIMessage)):
            text = message.content
            if not isinstance(text, str):
                raise ValueError("Gemini adapter supports text messages only")
            if isinstance(message, SystemMessage):
                if contents:
                    raise ValueError("System messages must precede conversation turns")
                system_parts.append(text)
                continue
            if isinstance(message, AIMessage) and (
                message.tool_calls
                or message.invalid_tool_calls
                or message.additional_kwargs.get("function_call")
                or message.additional_kwargs.get("tool_calls")
            ):
                raise ValueError("Gemini adapter does not support tool calls")
            role = "model" if isinstance(message, AIMessage) else "user"
        else:
            raise ValueError("Unsupported Gemini message type")
        contents.append(types.Content(role=role, parts=[types.Part(text=text)]))
    if not contents:
        raise ValueError("Gemini requires a conversation turn")
    return "\n\n".join(system_parts) or None, contents


class _SyncGeminiLLM:
    """Minimal sync Gemini wrapper compatible with LangChain prompt templates.

    Bypasses ChatGoogleGenerativeAI which hangs inside uvicorn due to
    async event-loop conflicts in the google-genai SDK.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        temperature: float,
        max_output_tokens: int,
        thinking_budget: int | None = None,
        thinking_level: str | None = None,
    ):
        from google import genai

        if thinking_level is not None and thinking_budget is not None:
            raise ValueError("Specify a thinking level or budget, not both")
        if model.startswith("gemini-3."):
            if thinking_budget is not None:
                raise ValueError("Use a thinking level for this model")
            thinking_level = thinking_level or "low"
        self._model = model
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._thinking_budget = 0 if thinking_budget is None else thinking_budget
        self._thinking_level = thinking_level
        self._client = genai.Client(api_key=api_key)

    def _thinking_config(self):
        level = getattr(self, "_thinking_level", None)
        return (
            {"thinking_level": level}
            if level is not None
            else {"thinking_budget": self._thinking_budget}
        )

    def _sampling_config(self):
        if self._model.startswith("gemini-3.5-flash-lite"):
            return {}
        return {"temperature": self._temperature}

    def invoke(self, messages, **kwargs):
        """Accept LangChain message list, return an object with .content."""
        from langchain_core.messages import AIMessage

        system_instruction, contents = _gemini_messages(messages)

        response = _invoke_with_retry(
            lambda: _provider_generate(
                self._client,
                model=self._model,
                contents=contents,
                config={
                    "system_instruction": system_instruction,
                    **self._sampling_config(),
                    "max_output_tokens": self._max_output_tokens,
                    "thinking_config": self._thinking_config(),
                },
            ),
            "text generation",
        )
        return AIMessage(content=response.text or "")

    def with_structured_output(self, schema):
        """Return a wrapper that parses JSON into the given Pydantic schema."""
        return _StructuredOutput(self, schema)


class _StructuredOutput:
    """Wraps _SyncGeminiLLM to parse responses into Pydantic models."""

    def __init__(self, llm: _SyncGeminiLLM, schema):
        self._llm = llm
        self._schema = schema

    def invoke(self, messages, **kwargs):
        import json as _json

        from google import genai

        system_instruction, contents = _gemini_messages(messages)
        is_critic = isinstance(self._schema, type) and issubclass(
            self._schema, CriticReport
        )

        def generate(instruction):
            return _invoke_with_retry(
                lambda: _provider_generate(
                    self._llm._client,
                    model=self._llm._model,
                    contents=contents,
                    config=genai.types.GenerateContentConfig(
                        system_instruction=instruction,
                        response_mime_type="application/json",
                        **(
                            {
                                "response_json_schema": self._schema.provider_json_schema()
                            }
                            if is_critic
                            else {"response_schema": self._schema}
                        ),
                        **self._llm._sampling_config(),
                        max_output_tokens=(
                            max(
                                self._llm._max_output_tokens,
                                (
                                    4096
                                    if is_critic
                                    else (
                                        2048 if self._schema is GeneratedAnswer else 0
                                    )
                                ),
                            )
                        ),
                        thinking_config=genai.types.ThinkingConfig(
                            **self._llm._thinking_config()
                        ),
                    ),
                ),
                "structured generation",
            )

        for attempt in range(_STRUCTURED_OUTPUT_RECOVERY_RETRIES + 1):
            try:
                attempt_instruction = system_instruction
                if attempt:
                    attempt_instruction = "\n\n".join(
                        filter(
                            None,
                            (system_instruction, STRUCTURED_OUTPUT_RECOVERY_PROMPT),
                        )
                    )
                response = generate(attempt_instruction)

                # The critic uses full JSON Schema on the wire. Validate the
                # actual JSON text with the strict local model, regardless of
                # whether the SDK also supplies a parsed object.
                if is_critic:
                    return CriticReport.model_validate_json(response.text)

                # The Google GenAI SDK parses structured responses into the
                # requested Pydantic model when it can. Prefer that result so
                # a malformed or truncated text representation is not parsed
                # a second time by the application.
                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, self._schema):
                    return parsed
                if isinstance(parsed, dict):
                    return self._schema(**parsed)
                if hasattr(parsed, "model_dump"):
                    return self._schema(**parsed.model_dump())

                data = _json.loads(getattr(response, "text", None))
                return self._schema(**data)
            except (TypeError, ValueError) as exc:
                if attempt >= _STRUCTURED_OUTPUT_RECOVERY_RETRIES:
                    # Validation errors may contain the rejected model text.
                    # Keep it out of logs and outward workflow diagnostics.
                    raise ValueError(
                        f"Invalid structured response for {self._schema.__name__}"
                    ) from None

                logger.warning(
                    "Gemini structured output parse failed for %s (attempt %d/%d): "
                    "%s; retrying",
                    self._schema.__name__,
                    attempt + 1,
                    _STRUCTURED_OUTPUT_RECOVERY_RETRIES + 1,
                    type(exc).__name__,
                )


def _get_llm(
    temperature: float = 0.0,
    thinking_budget: int | None = None,
    model: str | None = None,
    thinking_level: str | None = None,
):
    """Return a sync Gemini LLM (no async event-loop issues)."""
    from app.settings import get_settings

    settings = get_settings()
    if thinking_level is not None and thinking_budget is not None:
        raise ValueError("Specify a thinking level or budget, not both")
    selected_model = model or settings.llm.model_name
    modern = not selected_model.startswith("gemini-2.5")
    if modern and thinking_budget is not None:
        raise ValueError("Use a thinking level for this model")
    if thinking_level is None and thinking_budget is None:
        if modern:
            thinking_level = settings.llm.default_thinking_level
        else:
            thinking_budget = 0
    effective_temperature = (
        None if selected_model.startswith("gemini-3.5-flash-lite") else temperature
    )
    key = f"llm-{selected_model}-{effective_temperature}-think{thinking_budget}-{thinking_level}"
    if key not in _llms:
        with _lock:
            if key not in _llms:
                from app.settings import get_settings

                settings = get_settings()
                _llms[key] = _SyncGeminiLLM(
                    model=selected_model,
                    api_key=config.GEMINI_API_KEY,
                    temperature=temperature,
                    max_output_tokens=_LLM_MAX_OUTPUT_TOKENS,
                    thinking_budget=thinking_budget,
                    thinking_level=thinking_level,
                )
    return _llms[key]


def _get_hybrid_search():
    global _hybrid_search
    if _hybrid_search is None:
        with _lock:
            if _hybrid_search is None:
                from app.services.advanced_rag import hybrid_search

                _hybrid_search = hybrid_search
    return _hybrid_search


# ===================================================================
# NODE: guardrail
# ===================================================================


def guardrail_node(state: dict) -> dict:
    """Score the query for relevance (0-100) and classify it."""
    query = state.get("query", "")
    chat_history = state.get("chat_history", [])

    try:
        from app.settings import get_settings

        llm = _get_llm(temperature=0.0, **get_settings().llm.routing_parameters())
        structured_llm = llm.with_structured_output(GuardrailScoring)
        result: GuardrailScoring = structured_llm.invoke(
            format_data_prompt(
                GUARDRAIL_PROMPT,
                query=query,
                history_summary=_format_history(chat_history),
                public_facts=public_facts_block(),
            )
        )

        raw_category = result.category.lower().strip()
        try:
            category = AgentCategory(raw_category)
        except ValueError:
            category = (
                AgentCategory.OUT_OF_SCOPE
                if result.score < 50
                else AgentCategory.PROFESSIONAL
            )

        # One normalized decision drives the graph and its agent metadata.
        # An out-of-scope category cannot send a redirect-labelled draft to RAG.
        score = (
            min(result.score, 59)
            if category == AgentCategory.OUT_OF_SCOPE
            else result.score
        )
        if score >= 60:
            destination = RoutingDestination.RETRIEVE
            if category == AgentCategory.OUT_OF_SCOPE:
                category = AgentCategory.PROFESSIONAL
        else:
            destination = RoutingDestination.OUT_OF_SCOPE
            category = AgentCategory.OUT_OF_SCOPE

        # Condense rides the same call: standalone + English retrieval forms.
        # Without history there is nothing to resolve, so a "rewrite" can only
        # be a hallucinated different question: accept the standalone form
        # only on follow-up turns, but always accept the English retrieval
        # form (retrieval-only, never shown to the user).
        standalone = (result.standalone_query or "").strip() or query
        if not chat_history:
            standalone = query
        retrieval_query = (result.retrieval_query_en or "").strip() or standalone

        return {
            "guardrail_score": score,
            "category": category,
            "routing_destination": destination,
            "original_query": query,
            "query": standalone,
            "retrieval_query": retrieval_query,
            "agent_type": (
                category.value if category != AgentCategory.OUT_OF_SCOPE else "redirect"
            ),
            "reasoning_steps": state.get("reasoning_steps", [])
            + [
                ReasoningStep(
                    node="guardrail",
                    action="scored",
                    detail=(
                        f"score={score} cat={category.value} "
                        f"standalone={standalone[:40]} "
                        f"reason={result.reasoning[:60]}"
                    ),
                )
            ],
        }

    except Exception as exc:
        logger.warning("Guardrail node fallback: %s", exc)
        return {
            "guardrail_score": 50,
            "category": AgentCategory.PROFESSIONAL,
            "routing_destination": RoutingDestination.RETRIEVE,
            "agent_type": "professional",
            "reasoning_steps": state.get("reasoning_steps", [])
            + [
                ReasoningStep(
                    node="guardrail",
                    action="fallback",
                    detail=f"error={exc!s:.80}",
                )
            ],
        }


# ===================================================================
# NODE: condense_query
# ===================================================================


def condense_query_node(state: dict) -> dict:
    """Rewrite the question standalone against history before FIRST retrieval.

    Two jobs in one temp-0 call:
      1. Standalone rewriting (pronoun/ellipsis resolution against history),
         the condense-before-retrieve pattern whose absence was the largest
         measured defect cluster.
      2. English retrieval-query normalization: the KB is mostly English, so
         French queries lexically miss chunks their English twins hit (the
         dominant round-2 defect theme). The English form is used ONLY for
         retrieval; the reply language comes from ``original_query``.

    Normally a FREE passthrough: the guardrail emits both rewrites in its own
    structured call (one round trip saved per turn). This node only makes its
    own LLM call as a fallback when the guardrail errored out.
    """
    query = state.get("query", "")
    chat_history = state.get("chat_history", [])
    user_language = state.get("user_language", "en")
    steps = list(state.get("reasoning_steps", []))

    if state.get("retrieval_query"):
        # Guardrail already condensed in the same call
        return {"reasoning_steps": steps}

    needs_translation = _detect_reply_language(query, user_language) != "English"
    if (not chat_history and not needs_translation) or not query.strip():
        return {"original_query": query, "reasoning_steps": steps}

    try:
        llm = _get_llm(temperature=0.0)
        structured_llm = llm.with_structured_output(CondensedQuery)
        result: CondensedQuery = structured_llm.invoke(
            format_data_prompt(
                CONDENSE_PROMPT, history=_format_history(chat_history), query=query
            )
        )
        standalone = result.standalone_query.strip() or query
        retrieval_query = result.retrieval_query_en.strip() or standalone
    except Exception as exc:
        logger.warning("Condense fallback (using raw query): %s", exc)
        steps.append(
            ReasoningStep(node="condense_query", action="error", detail=str(exc)[:80])
        )
        return {"original_query": query, "reasoning_steps": steps}

    steps.append(
        ReasoningStep(
            node="condense_query",
            action="condensed" if standalone != query else "unchanged",
            detail=(
                f"old={query[:40]} new={standalone[:40]} "
                f"retrieval_en={retrieval_query[:40]}"
            ),
        )
    )
    return {
        "original_query": query,
        "query": standalone,
        "retrieval_query": retrieval_query,
        "reasoning_steps": steps,
    }


# ===================================================================
# NODE: retrieve
# ===================================================================


# Temporal queries ("latest role", "where does he work now") must rank the
# current-status and most-recent-role chunks first: with all Gozem roles
# ended, generic role chunks otherwise crowd out the "tenure ended" answer.
_TEMPORAL_QUERY_PATTERN = __import__("re").compile(
    r"\b(latest|current(ly)?|now|today|still|recent|present|last (role|job|"
    r"position)|dernier|derniere|dernière|actuel(le(ment)?)?|aujourd'hui|"
    r"maintenant|encore|toujours)\b",
    __import__("re").IGNORECASE,
)


def _temporal_boost(query: str, docs: List[Document]) -> List[Document]:
    """For temporal queries, rank chunks by their structured recency signal.

    Chunks carry ``latest_year`` metadata (extracted at ingestion; 9999 for
    ongoing "Present" engagements). Stable sort, so hybrid-search order is
    preserved within the same year. Policy as data: no source-name lists,
    no prose rules that rot when the KB changes.
    """
    if not _TEMPORAL_QUERY_PATTERN.search(query):
        return docs

    def recency(doc: Document) -> int:
        try:
            return int(
                doc.metadata.get("scope_year") or doc.metadata.get("latest_year") or 0
            )
        except (TypeError, ValueError):
            return 0

    return [
        doc
        for _, doc in sorted(
            enumerate(docs), key=lambda pair: (-recency(pair[1]), pair[0])
        )
    ]


# Highlight-seeking asks ("impress me", "why should we hire him", "give me
# the highlights") carry no lexical overlap with the pitch content, so they
# retrieved generic prose with no numbers (measured defect n19). Augment the
# search with the pitch vocabulary.
_HIGHLIGHT_QUERY_PATTERN = __import__("re").compile(
    r"\b(impress|highlights?|why (should|would)|why hire|stand ?out|"
    r"elevator pitch|top achievements?|best (work|achievements?)|"
    r"sell me|convince me|pourquoi (recruter|embaucher|lui)|"
    r"impressionne|points? forts?|meilleures? (realisations?|réalisations?))\b",
    __import__("re").IGNORECASE,
)
_HIGHLIGHT_TERMS = (
    "highlights achievements cloud cost reduction platform team "
    "automation tools marketplace outcomes professional experience"
)


# Topic cues for compound-question fan-out. When a query references more than
# one of these domains, each gets its own retrieval so neither half is starved.
_SUBTOPIC_CUES = {
    "education": (
        "degree",
        "diploma",
        "master",
        "msc",
        "bachelor",
        "studied",
        "education",
        "university",
        "certification",
        "diplome",
        "diplôme",
        "etudes",
        "études",
        "formation",
        "universite",
        "université",
    ),
    "role": ("role", "job", "position", "poste", "emploi", "travaille", "work"),
    "skills": ("skill", "tool", "technology", "competence", "compétence", "stack"),
    "community": ("community", "isheero", "takwimu", "award", "prix", "recherche"),
}


def _compound_subqueries(query: str):
    """Return per-domain sub-queries when a question spans multiple domains."""
    low = query.lower()
    if " and " not in low and " et " not in low and "?" not in low[:-1]:
        return []
    hit = [dom for dom, cues in _SUBTOPIC_CUES.items() if any(c in low for c in cues)]
    if len(hit) < 2:
        return []
    # One focused sub-query per matched domain so each is retrieved on its own.
    return [f"Bolaji BALOGOUN {dom} {query}" for dom in hit]


_CAREER_QUESTION = re.compile(
    r"\b(?:roles?|jobs?|positions?|career|employment|rôles?|postes?|emploi|carri[eè]re)\b"
    r"|\bwhat (?:was|did) (?:bolaji(?: balogoun)?|he) (?:doing|do)\b"
    r"|\bque faisait (?:bolaji|il)\b",
    re.IGNORECASE,
)
_JUNIOR_MENTORING_QUESTION = re.compile(
    r"\b(?:mentor\w*|coach\w*|encadr\w*)\b.*\b(?:junior|intern|graduate|stagiaire)\b"
    r"|\b(?:junior|intern|graduate|stagiaire)\b.*\b(?:mentor\w*|coach\w*|encadr\w*)\b",
    re.IGNORECASE,
)


def _career_year(original: str, query: str) -> str | None:
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", original))
    if len(years) == 1 and (
        _CAREER_QUESTION.search(original) or _CAREER_QUESTION.search(query)
    ):
        return next(iter(years))
    return None


def _supplement_focused_evidence(
    search, original: str, query: str, documents: List[Document], limit: int
) -> List[Document]:
    """Protect a focused lexical candidate from broad hybrid-result truncation."""
    year = _career_year(original, query)
    if year:
        focused_query = f"employment role timeline {year}"
    elif _JUNIOR_MENTORING_QUESTION.search(original):
        focused_query = f"{original} live coding explanatory code review intern"
    else:
        return documents
    index = getattr(search, "bm25_index", None)
    if index is None or index.is_built is not True:
        return documents
    pairs = index.search(focused_query, top_k=limit if year else 1)
    if year:
        pairs = [
            (document, score)
            for document, score in pairs
            if (document.metadata.get("source") or document.metadata.get("filename"))
            == "91_role_timeline.txt"
            and re.search(
                rf"^- (?:In|En) {year}, ", document.page_content, re.MULTILINE
            )
        ][:1]
    if not pairs:
        return documents

    from app.services.advanced_rag import _annotate_retrieval

    best = _annotate_retrieval(pairs)[0]
    best.metadata["retrieval_method"] = "bm25"
    candidates = [best] + [
        document for document in documents if document.page_content != best.page_content
    ]
    return candidates[:limit]


def _prioritize_career_year(
    original: str, query: str, documents: List[Document]
) -> List[Document]:
    """Surface an exact employment timeline entry before the grading cutoff."""
    year = _career_year(original, query)
    if not year:
        return documents

    entry_pattern = re.compile(rf"^- (?:In|En) {year}, [^\n]+\n?", re.MULTILINE)
    for index, document in enumerate(documents):
        source = document.metadata.get("source") or document.metadata.get("filename")
        if source != "91_role_timeline.txt":
            continue
        header, divider, body = document.page_content.partition("\n\n")
        if not divider:
            header, body = "", header
        entry = entry_pattern.search(body)
        if entry:
            focused = document.model_copy(
                update={
                    "page_content": (
                        f"{header}{divider}{entry.group().rstrip()}\n\n"
                        f"{body[:entry.start()]}{body[entry.end():]}"
                    ),
                    "metadata": document.metadata.copy(),
                }
            )
            return [focused, *documents[:index], *documents[index + 1 :]]
    return documents


def retrieve_node(state: dict) -> dict:
    """Retrieve documents using resilient hybrid retrieval with lexical fallback.

    Search preference: retry rewrite > English-normalized retrieval query >
    raw query. The English form exists because the KB is English and BM25 is
    lexical; generation still answers in the user's language.
    """
    category = state.get("category", AgentCategory.PROFESSIONAL)
    query = (
        state.get("rewritten_query")
        or state.get("retrieval_query")
        or state.get("query", "")
    ).strip()
    attempts = state.get("retrieval_attempts", 0)

    # Highlight-seeking asks: augment the search vocabulary so the pitch block
    # (data/17_highlights_pitch.txt) is retrievable.
    original = state.get("original_query") or query
    if _HIGHLIGHT_QUERY_PATTERN.search(original):
        query = f"{query} {_HIGHLIGHT_TERMS}"

    if not query:
        return {
            "documents": [],
            "retrieval_attempts": attempts + 1,
            "reasoning_steps": state.get("reasoning_steps", [])
            + [
                ReasoningStep(
                    node="retrieve",
                    action="skipped",
                    detail="empty query after sanitization",
                )
            ],
        }

    try:
        from app.settings import get_settings

        search_settings = get_settings().search
        search = _get_hybrid_search()
        cat_filter = category.value if category != AgentCategory.OUT_OF_SCOPE else None
        docs: List[Document] = search.search(
            query,
            top_k=search_settings.vector_top_k,
            use_hybrid=search_settings.use_hybrid,
            use_reranker=search_settings.use_reranker,
            category_filter=cat_filter,
        )
        # Compound questions ("role AND degree") otherwise fill the whole
        # context with the dominant sub-topic and drop the other half
        # (measured defect n09). Fan out a search per detected sub-topic and
        # Prepend each sub-topic's best chunk to protect it from the context cutoff.
        subqueries = _compound_subqueries(query)
        if subqueries:
            candidates = {doc.page_content: doc for doc in docs}
            leaders: dict[str, Document] = {}
            for sub in subqueries:
                extra = search.search(
                    sub,
                    top_k=3,
                    use_hybrid=search_settings.use_hybrid,
                    use_reranker=search_settings.use_reranker,
                    category_filter=None,
                )
                if extra:
                    best = extra[0]
                    leaders.setdefault(best.page_content, best)
                for doc in extra:
                    candidates.setdefault(doc.page_content, doc)
            for content in leaders:
                candidates.pop(content)
            # Keep focused results in front regardless of their dates.
            docs = list(leaders.values()) + _temporal_boost(
                query, list(candidates.values())
            )
        else:
            docs = _temporal_boost(query, docs)
        docs = _supplement_focused_evidence(
            search, original, query, docs, search_settings.vector_top_k
        )
        docs = _prioritize_career_year(original, query, docs)
        from app.services.evidence_policy import prepare_evidence, supplement_facets

        docs = supplement_facets(
            search, "\n".join(filter(None, (original, query))), docs
        )
        docs = prepare_evidence(docs, original or query)

        return {
            "documents": docs,
            "retrieval_attempts": attempts + 1,
            "reasoning_steps": state.get("reasoning_steps", [])
            + [
                ReasoningStep(
                    node="retrieve",
                    action="fetched",
                    detail=(
                        f"docs={len(docs)} attempt={attempts + 1} "
                        f"query={query[:60]} mode=hybrid"
                    ),
                )
            ],
        }

    except Exception as exc:
        logger.warning("Retrieve node error: %s", exc)
        return {
            "documents": [],
            "retrieval_attempts": attempts + 1,
            "reasoning_steps": state.get("reasoning_steps", [])
            + [ReasoningStep(node="retrieve", action="error", detail=str(exc)[:80])],
        }


# ===================================================================
# NODE: grade_documents
# ===================================================================


def _grading_snippet(index: int, doc: Document, query: str = "") -> str:
    """Snippet the grader sees: metadata line + first 1000 chars.

    The previous 300-char window dropped facts that lived past the chunk's
    header (measured misses: Takwimu LAB, AI4D award, 9 business units).
    """
    meta = doc.metadata or {}
    header_bits = [
        str(meta.get("title") or meta.get("filename") or meta.get("source") or "")
    ]
    if meta.get("section_header"):
        header_bits.append(str(meta["section_header"]))
    header = " | ".join(bit for bit in header_bits if bit)
    text = doc.page_content
    if query and len(text) > 1000:
        terms = set(re.findall(r"\w{4,}", query.casefold()))
        paragraphs = text.split("\n\n")
        ranked = sorted(
            enumerate(paragraphs),
            key=lambda item: len(
                terms & set(re.findall(r"\w{4,}", item[1].casefold()))
            ),
            reverse=True,
        )
        chosen = {i for i, _ in ranked[:2]}
        # Whole paragraphs retain neighboring negation and numerical qualifiers.
        excerpt = "\n\n".join(p for i, p in enumerate(paragraphs) if i in chosen)
        text = excerpt[:3000]
    else:
        text = text[:1000]
    kind = (doc.metadata or {}).get("evidence_type", "curated")
    facet = meta.get("required_facet", "")
    return f"[DOC {index}] ({header}; evidence_type={kind}; requested_facet={facet}):\n{text}"


def grade_documents_node(state: dict) -> dict:
    """Grade retrieved documents for relevance using structured output."""
    query = state.get("query", "")
    documents = state.get("documents", [])
    steps = list(state.get("reasoning_steps", []))

    if not documents:
        steps.append(
            ReasoningStep(
                node="grade_documents", action="empty", detail="no docs to grade"
            )
        )
        return {"graded_documents": [], "reasoning_steps": steps}

    # Build a single prompt listing all documents for batch grading
    doc_summaries = "\n\n".join(
        _grading_snippet(i, doc, query) for i, doc in enumerate(documents)
    )

    try:
        from app.settings import get_settings

        llm = _get_llm(temperature=0.0, **get_settings().llm.routing_parameters())
        structured_llm = llm.with_structured_output(BatchGradeResult)
        result: BatchGradeResult = structured_llm.invoke(
            format_data_prompt(BATCH_GRADE_PROMPT, query=query, docs=doc_summaries)
        )

        # Filter to valid indices only
        valid_indices = {
            idx for idx in result.relevant_indices if 0 <= idx < len(documents)
        }
        from app.services.evidence_policy import retained_facet_indices

        valid_indices |= retained_facet_indices(
            documents, "\n".join(filter(None, (state.get("original_query"), query)))
        )
        graded = [doc for index, doc in enumerate(documents) if index in valid_indices]

    except Exception:
        # Heuristic fallback: keep docs with substantial content
        graded = [doc for doc in documents if len(doc.page_content.strip()) > 50]

    steps.append(
        ReasoningStep(
            node="grade_documents",
            action="graded",
            detail=f"kept={len(graded)}/{len(documents)}",
        )
    )
    return {"graded_documents": graded, "reasoning_steps": steps}


# ===================================================================
# NODE: rewrite_query
# ===================================================================


def rewrite_query_node(state: dict) -> dict:
    """Rewrite the query for a better retrieval attempt, using chat history."""
    query = state.get("query", "")
    chat_history = state.get("chat_history", [])
    steps = list(state.get("reasoning_steps", []))

    # Full recent turns so the rewriter can resolve pronouns / context
    history_str = _format_history(chat_history)

    try:
        llm = _get_llm(temperature=0.3)
        structured_llm = llm.with_structured_output(QueryRewrite)
        result: QueryRewrite = structured_llm.invoke(
            format_data_prompt(REWRITE_PROMPT, query=query, history=history_str)
        )
        new_query = result.rewritten_query

    except Exception as exc:
        logger.warning("Query rewrite fallback: %s", exc)
        # Fallback: append keywords
        new_query = f"{query} Bolaji BALOGOUN data science experience"

    steps.append(
        ReasoningStep(
            node="rewrite_query",
            action="rewritten",
            detail=f"old={query[:40]} new={new_query[:40]}",
        )
    )
    return {"rewritten_query": new_query, "reasoning_steps": steps}


# ===================================================================
# NODE: generate
# ===================================================================


# Phrases that leak RAG/context internals to the user. Stripped post-generation.
_LEAK_PHRASES = [
    # "provided context" variants
    (
        r"\b(?:based on|according to|from|in|within)\s+(?:the\s+)?provided\s+context\b",
        "",
    ),
    (
        r"\b(?:the\s+)?provided\s+context\s+(?:does\s+not|doesn't)\s+"
        r"(mention|contain|specify|indicate|provide|establish|document|confirm|state)\b",
        r"The record does not \1",
    ),
    (
        r"\b(?:the\s+)?provided\s+context\s+(indicates|shows|contains|suggests|mentions)\b",
        r"The record \1",
    ),
    # "the context" variants
    (r"\b(?:based on|according to|from|in)\s+(?:the\s+)?context\b", ""),
    (
        r"\b(?:the\s+)?context\s+(?:does\s+not|doesn't)\s+(mention|contain|specify|indicate|provide|establish|document|confirm|state)\b",
        r"The record does not \1",
    ),
    # AFFIRMATIVE context mentions ("the context does mention", "the context
    # mentions/shows/indicates"), the negated forms above missed these (s07)
    (
        r"\b(?:the\s+)?context\s+(?:does\s+)?(?:mention|mentions|show|shows|"
        r"indicate|indicates|state|states|note|notes)\b",
        "",
    ),
    # "based on (the) information available" / "information I have" / "information provided"
    (
        r"\b(?:based on|according to|from)\s+(?:the\s+)?information\s+(?:available|provided|I\s+have)\b[,\s]*",
        "",
    ),
    (
        r"\b(?:based on|from)\s+(?:what\s+(?:I\s+know|is\s+known|is\s+available))\b[,\s]*",
        "",
    ),
    (r"\bin (?:the\s+)?information provided\b", ""),
    (r"\bthe information provided\b", "what I know"),
    # "the documents" / "the data"
    (r"\bthe documents?\s+(?:provided|indicate|show|mention|contain)\b", ""),
    (r"\bfrom (?:the\s+)?(?:knowledge base|data I have|my knowledge)\b", ""),
    (r"\b(?:the\s+)?(?:retrieved|fetched)\s+(?:documents?|content|data)\b", ""),
    # "there is no mention/information", deflection phrasing
    (
        r"\bthere\s+(?:(?:is|are)\s+no|isn't|aren't)\s+(?:specific\s+)?(?:mention|information|details?|data)\s+(?:of|about|regarding|on)\b",
        "The record does not specify",
    ),
    # "it is not specified" / "not mentioned in"
    (
        r"\bnot\s+(?:specifically\s+)?(?:mentioned|specified|detailed)\s+in\s+(?:the\s+)?(?:context|information|documents?)\b",
        "not documented",
    ),
    # Cleanup patterns
    (r"^\s*[,.]\s*", ""),  # strip leading comma/period after substitution
    (r"\s+([,.!?])", r"\1"),  # remove space before punctuation
    (r"\s+,\s*", ", "),  # normalize comma spacing
    (r"\s{2,}", " "),  # collapse double spaces
]


# French detection markers, split by ambiguity. STRONG tokens are
# unambiguously French; WEAK tokens also appear in English text ("role",
# "experience", "est") and previously misfired: "What was his latest role?"
# was classified French and answered in French (measured defect s01).
_FR_STRONG = frozenset(
    {
        "quel",
        "quelle",
        "quels",
        "quelles",
        "quoi",
        "où",
        "quand",
        "comment",
        "pourquoi",
        "combien",
        "cette",
        "ces",
        "du",
        "au",
        "aux",
        "chez",
        "travaille",
        "travailler",
        "travaillait",
        "expérience",
        "rôle",
        "poste",
        "emploi",
        "entreprise",
        "société",
        "équipe",
        "equipe",
        "parle",
        "parler",
        "parlez",
        "dites",
        "raconte",
        "compétences",
        "competences",
        "bonjour",
        "salut",
        "merci",
        "dernier",
        "derniere",
        "dernière",
        "actuellement",
        "aujourd'hui",
        "maintenant",
        "encore",
        "toujours",
        "était",
        "etait",
        "été",
        "publie",
        "publié",
        "études",
        "etudes",
        "diplôme",
        "diplome",
        "langues",
    }
)

_FR_WEAK = frozenset(
    {
        "qui",
        "que",
        "ou",
        "est",
        "sont",
        "ce",
        "le",
        "la",
        "les",
        "un",
        "une",
        "des",
        "de",
        "il",
        "elle",
        "son",
        "sa",
        "ses",
        "mon",
        "ma",
        "mes",
        "avec",
        "sans",
        "pour",
        "dans",
        "sur",
        "entre",
        "et",
        "en",
    }
)


def _detect_reply_language(query: str, user_language: str = "en") -> str:
    """Return 'French' or 'English' for the reply.

    Requires UNAMBIGUOUS French evidence (strong markers, elisions like
    "qu'a", or accented characters) so English questions containing shared
    vocabulary ("role", "experience") are never misrouted to French.
    """
    import re as _re

    default = "French" if user_language.lower().startswith("fr") else "English"
    if not query:
        return default

    tokens = _re.findall(r"[a-zA-ZÀ-ÿ']+", query.lower())
    if not tokens:
        return default

    strong = sum(1 for t in tokens if t in _FR_STRONG)
    # Elisions (qu'a, j'ai, l'entreprise, d'une) are unambiguous French
    strong += sum(1 for t in tokens if _re.match(r"^(?:qu|j|l|d|n|s|m)'\w", t))
    weak = sum(1 for t in tokens if t in _FR_WEAK)
    has_accent = bool(_re.search(r"[àâçéèêëîïôùûÿœæ]", query.lower()))

    if has_accent and (strong + weak) >= 1:
        return "French"
    if strong >= 1 and (strong + weak) >= 2:
        return "French"
    if len(tokens) <= 5 and strong >= 1:
        return "French"
    if user_language.lower().startswith("fr") and (strong + weak) >= 1:
        return "French"
    return "English"


def _sanitize_answer(answer: str) -> str:
    """Strip RAG/context leakage phrases from generated answers.

    Defense-in-depth: the prompt already forbids these phrases, but LLMs
    occasionally slip. Every firing is logged as prompt-defect telemetry:
    a rising firing rate means a prompt regression, so watch the
    'leak_stripper_fired' log lines.
    """
    import re as _re

    out = answer
    # Cleanup-only patterns at the tail are formatting, not leaks
    substantive = _LEAK_PHRASES[:-4]
    cleanup = _LEAK_PHRASES[-4:]

    for pattern, replacement in substantive:
        out, n = _re.subn(pattern, replacement, out, flags=_re.IGNORECASE)
        if n:
            logger.info("leak_stripper_fired pattern=%r count=%d", pattern[:60], n)
    for pattern, replacement in cleanup:
        out = _re.sub(pattern, replacement, out, flags=_re.IGNORECASE)
    return out.strip()


def _validate_answer_language(
    answer: str, reply_language: str, user_language: str
) -> bool:
    """True when the answer's detected language matches the requested one."""
    if not answer:
        return True
    detected = _detect_reply_language(answer, user_language)
    return detected == reply_language


def _translate_answer(answer: str, reply_language: str) -> str:
    """Deterministic translation fallback for the language validator."""
    llm = _get_llm(temperature=0.0)
    response = llm.invoke(
        format_data_prompt(
            TRANSLATE_PROMPT, target_language=reply_language, text=answer
        )
    )
    return response.content.strip() or answer


def _translate_draft(draft: GeneratedAnswer, reply_language: str) -> GeneratedAnswer:
    if not draft.unknown_details:
        return draft.model_copy(
            update={"answer": _translate_answer(draft.answer, reply_language)}
        )
    llm = _get_llm(temperature=0.0)
    translated = llm.with_structured_output(GeneratedAnswer).invoke(
        format_data_prompt(
            TRANSLATE_DRAFT_PROMPT,
            target_language=reply_language,
            draft=draft.model_dump_json(
                exclude={"confidence", "unknown_requirement_refs"}
            ),
        )
    )
    if translated.unknown_requirement_refs:
        raise ValueError("Draft translation returned revision-only checklist IDs")
    if len(translated.unknown_details) != len(draft.unknown_details):
        raise ValueError("Draft translation changed the number of uncertainty topics")
    return translated.model_copy(update={"confidence": draft.confidence})


def _select_context_docs(
    graded_docs: List[Document], query="", original_query=None
) -> List[Document]:
    """Pick the generation context: budgeted and near-duplicate-free."""
    try:
        from app.settings import get_settings

        budget = get_settings().search.generation_context_docs
        overlap_cap = get_settings().search.context_dedup_overlap
    except Exception:
        budget, overlap_cap = 5, 0.8

    def _overlap(a: str, b: str) -> float:
        ta, tb = set(a.lower().split()), set(b.lower().split())
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / min(len(ta), len(tb))

    from app.services.evidence_policy import (
        focus_single_case,
        focused_case_context,
        retained_facet_indices,
    )

    focused = focus_single_case(graded_docs, query, original_query)
    graded_docs = (
        focused_case_context(graded_docs, query) if focused is graded_docs else focused
    )
    protected = retained_facet_indices(graded_docs, query)
    selected: List[Document] = [
        doc for i, doc in enumerate(graded_docs) if i in protected
    ][: min(3, budget)]
    for doc in graded_docs:
        if len(selected) >= budget:
            break
        if doc in selected:
            continue
        if any(
            _overlap(doc.page_content, kept.page_content) > overlap_cap
            for kept in selected
        ):
            continue
        selected.append(doc)
    return selected


def _evidence_context(documents: List[Document]) -> str:
    """Serialize evidence identity alongside content, not just ranking metadata."""
    import json

    return "\n\n---\n\n".join(
        json.dumps(
            {
                "evidence_ref": index,
                **{
                    key: doc.metadata.get(key)
                    for key in (
                        "chunk_id",
                        "source",
                        "section_header",
                        "parent_context",
                        "scope_context",
                        "evidence_type",
                        "metric_scope",
                        "conversation_coverage",
                        "required_facet",
                    )
                },
            },
            ensure_ascii=False,
        )
        + "\n"
        + doc.page_content
        for index, doc in enumerate(documents, start=1)
    )


def generate_node(state: dict) -> dict:
    """Generate the final answer from graded documents.

    Uses a thinking budget to improve answer coherence on nuanced questions,
    and structured output (GeneratedAnswer) for LLM self-assessed confidence.
    """
    query = state.get("query", "")
    category = state.get("category", AgentCategory.PROFESSIONAL)
    graded_docs = state.get("graded_documents", [])
    chat_history = state.get("chat_history", [])
    steps = list(state.get("reasoning_steps", []))

    # Build context from graded documents: settings-driven budget with a
    # near-duplicate filter (five tight chunks beat fifty loose ones; dupes
    # waste tokens and invite hallucinated merges).
    from app.services.evidence_policy import (
        prepare_evidence,
        supplement_facets,
        user_answer_scope,
    )

    scope = user_answer_scope(state)
    try:
        graded_docs = supplement_facets(
            _get_hybrid_search(), scope, graded_docs, protected_only=True
        )
    except Exception as exc:
        logger.warning("Generation facet lookup unavailable: %s", exc)
    context_docs = _select_context_docs(
        prepare_evidence(graded_docs, scope),
        scope,
        original_query=state.get("original_query") or query,
    )
    if not context_docs:
        steps.append(
            ReasoningStep(node="generate", action="insufficient_evidence", detail="")
        )
        return {
            "answer": _insufficient_answer(state),
            "confidence": 0.0,
            "unknown_details": (),
            "context_documents": [],
            "reasoning_steps": steps,
        }
    if context_docs:
        context = _evidence_context(context_docs)
    else:
        context = "(No relevant context found.)"

    # Include conversational coverage only when the current user request needs it.
    history_str = ""
    original = state.get("original_query") or query
    if chat_history and scope != original:
        history_str = _format_history(chat_history, turns=5, cap=None)

    # The reply language is decided ONCE from the question the user typed
    # (original_query survives condensation) and passed explicitly; the
    # validator below enforces it instead of exhorting the model.
    user_language = state.get("user_language", "en")
    language_source = state.get("original_query") or query
    reply_language = _detect_reply_language(language_source, user_language)

    system_prompt = GENERATE_SYSTEM_PROMPTS.get(
        category, GENERATE_SYSTEM_PROMPTS[AgentCategory.PROFESSIONAL]
    )
    today = __import__("datetime").date.today().isoformat()

    def _call_generate(extra_instruction: str = "") -> GeneratedAnswer:
        from app.settings import get_settings

        generation_settings = get_settings().llm
        llm = _get_llm(
            temperature=generation_settings.generation_temperature,
            **generation_settings.thinking_parameters(generation=True),
        )
        structured_llm = llm.with_structured_output(GeneratedAnswer)
        result = structured_llm.invoke(
            format_data_prompt(
                GENERATE_PROMPT,
                system_prompt=system_prompt + extra_instruction,
                reply_language=reply_language,
                today=today,
                context=context,
                chat_history=history_str or "(none)",
                query=question_context(state, context_docs),
            )
        )
        if result.unknown_requirement_refs:
            raise ValueError("Draft writer returned revision-only checklist IDs")
        return result

    from app.services.experience_status import experience_status_answer
    from app.services.service_inventory import inventory_followup

    followup = inventory_followup(state, context_docs, reply_language)
    status_answer = experience_status_answer(state, context_docs, reply_language)
    if status_answer is not None:
        steps.append(
            ReasoningStep(
                node="generate",
                action="retrieved_experience_status",
                detail="explicit non-use and a scoped evidence limit",
            )
        )
    if followup is not None:
        steps.append(
            ReasoningStep(
                node="generate",
                action="inventory_coverage",
                detail="retrieved inventory minus prior listed labels",
            )
        )
    unknown_details = ()
    try:
        result = (
            GeneratedAnswer(answer=status_answer, confidence=0.9)
            if status_answer is not None
            else (
                GeneratedAnswer(answer=followup, confidence=0.9)
                if followup is not None
                else _call_generate()
            )
        )
        answer = _sanitize_answer(result.answer)
        confidence = result.confidence
        unknown_details = result.unknown_details

        # Language validator: retry once with a corrective instruction, then
        # translate the chosen body and its labels together if needed.
        def language_matches(body, labels):
            return _validate_answer_language(
                " ".join((body, *labels)), reply_language, user_language
            )

        if not language_matches(answer, unknown_details):
            logger.info("language_mismatch detected=not-%s; retrying", reply_language)
            steps.append(
                ReasoningStep(
                    node="generate",
                    action="language_retry",
                    detail=f"expected={reply_language}",
                )
            )
            try:
                retry = _call_generate(
                    LANGUAGE_RETRY_INSTRUCTION.format(reply_language=reply_language)
                )
                retried = _sanitize_answer(retry.answer)
                if language_matches(retried, retry.unknown_details):
                    answer = retried
                    confidence = retry.confidence
                    unknown_details = retry.unknown_details
                else:
                    translated = _translate_draft(
                        result.model_copy(update={"answer": answer}), reply_language
                    )
                    localized = _sanitize_answer(translated.answer)
                    if not language_matches(localized, translated.unknown_details):
                        raise ValueError(
                            "Translated draft has the wrong reply language"
                        )
                    answer = localized
                    unknown_details = translated.unknown_details
                    steps.append(
                        ReasoningStep(
                            node="generate",
                            action="language_translated",
                            detail=reply_language,
                        )
                    )
            except Exception as exc:
                logger.warning("Language retry failed (keeping draft): %s", exc)

    except Exception as exc:
        logger.error("Generate node error: %s", exc)
        steps.append(
            ReasoningStep(node="generate", action="error", detail=str(exc)[:80])
        )
        answer = (
            "I'm having trouble generating a response right now. "
            "Please try again, or reach out to Bolaji at hello@bolablg.com."
        )
        confidence = 0.0
        unknown_details = ()

    steps.append(
        ReasoningStep(
            node="generate",
            action="answered",
            detail=(
                f"docs_used={len(context_docs)}/{len(graded_docs)} "
                f"confidence={confidence:.2f} lang={reply_language}"
            ),
        )
    )

    return {
        "answer": answer,
        "confidence": confidence,
        "unknown_details": unknown_details,
        "context_documents": context_docs,
        "requires_grounding": bool(context_docs),
        "reasoning_steps": steps,
    }


# ===================================================================
# NODE: verify_grounding
# ===================================================================


# Keep failed verification concise and respect requests for no outreach.
def _insufficient_answer(state: dict) -> str:
    language = _detect_reply_language(
        state.get("original_query") or state.get("query", ""),
        state.get("user_language", "en"),
    )
    lang = "fr" if language == "French" else "en"
    return INSUFFICIENT_EVIDENCE_ANSWERS[lang].format(
        contact_email=config.CONTACT_EMAIL
    )


def _verification_scope(state):
    """Use only current and referential user text for answer constraints."""
    from app.services.evidence_policy import user_answer_scope

    return user_answer_scope(state)


def verify_grounding_node(state: dict) -> dict:
    """Validate the exact delivered text, including deterministic restorations."""
    from app.graph.answer_agents import collect_rendered_limits, render_unknown_details
    from app.graph.answer_completeness import (
        preserve_primary_language,
        preserve_requested_degrees,
    )
    from app.graph.numeric_grounding import preserve_percentage_qualifiers
    from app.graph.prompts import DISPUTED_EVIDENCE_ANSWERS
    from app.services.evidence_policy import (
        disputed_claims,
        prepare_evidence,
        preserve_project_identity,
        preserve_requested_evidence,
    )

    query = _verification_scope(state)
    docs = prepare_evidence(state.get("context_documents", []) or [], query)
    from app.services.service_inventory import inventory_followup

    language = _detect_reply_language(
        state.get("original_query") or state.get("query", ""),
        state.get("user_language", "en"),
    )
    # Recompute once from this request after discarding incoming metadata.
    followup = inventory_followup(state, docs, language)
    draft = state.get("answer", "")
    draft, primary_added = preserve_primary_language(draft, docs, query, language)
    draft, degree_added = preserve_requested_degrees(draft, docs, query, language)
    draft, numeric_facts = preserve_percentage_qualifiers(draft, docs, language)
    draft, project_names = preserve_project_identity(draft, docs, query, language)
    draft, rendered_limits = render_unknown_details(
        draft, state.get("unknown_details", ()), language
    )
    policy_limits: list[str] = []
    draft, restored_details = preserve_requested_evidence(
        draft, docs, query, language, limit_sentences=policy_limits
    )
    coverage = next(
        (
            doc.metadata["conversation_coverage"]
            for doc in docs
            if doc.metadata.get("conversation_coverage")
        ),
        {},
    )
    # This exact registered observation contains no profile claim. Its proof is
    # the ordered difference of current retrieved labels and prior listed labels.
    # Every additional-service or modified answer still uses the LLM verifier.
    if (
        followup is not None
        and draft == followup
        and coverage.get("relevant_inventory_labels")
        and coverage.get("remaining_labels") == []
        and coverage.get("all_relevant_labels_previously_listed") is True
    ):
        return {
            "answer": draft,
            "context_documents": docs,
            "grounding_checked": True,
            "verification_method": "retrieved_inventory_conversation_coverage",
            "unsupported_claims": [],
            "reasoning_steps": list(state.get("reasoning_steps", []))
            + [
                ReasoningStep(
                    node="verify_grounding",
                    action="verified_conversation_coverage",
                    detail="exact registered observation; current retrieved labels already listed",
                )
            ],
        }
    verification_state = {**state, "answer": draft, "context_documents": docs}
    result = _verify_grounding_llm_node(
        verification_state,
        rendered_limits=collect_rendered_limits(
            draft,
            language,
            rendered_limits
            + tuple(
                RenderedLimit(sentence) for sentence in dict.fromkeys(policy_limits)
            ),
        ),
    )
    result["verification_method"] = (
        "llm_claim_grounding" if result.get("grounding_checked") else "unverified"
    )
    result["context_documents"] = docs
    if result.get("grounding_checked"):
        final_answer = result.get("answer", draft)
        violations = disputed_claims(final_answer)
        if violations:
            lang = "fr" if language == "French" else "en"
            result.update(
                answer=DISPUTED_EVIDENCE_ANSWERS[lang],
                confidence=0.0,
                grounding_checked=False,
                verification_method="deterministic_disputed_refusal",
                unsupported_claims=violations,
            )
            result["reasoning_steps"].append(
                ReasoningStep(
                    node="verify_grounding",
                    action="disputed_claim_withheld",
                    detail=", ".join(violations),
                )
            )
        elif draft != state.get("answer", "") and "answer" not in result:
            result["answer"] = draft
        steps = result.get("reasoning_steps", [])
        if restored_details:
            steps.append(
                ReasoningStep(
                    node="verify_grounding",
                    action="requested_evidence_preserved",
                    detail=", ".join(restored_details),
                )
            )
        if project_names:
            steps.append(
                ReasoningStep(
                    node="verify_grounding",
                    action="project_identity_preserved",
                    detail=", ".join(project_names),
                )
            )
        if primary_added:
            steps.append(
                ReasoningStep(
                    node="verify_grounding",
                    action="primary_language_preserved",
                    detail="explicit retrieved primary language",
                )
            )
        if degree_added:
            steps.append(
                ReasoningStep(
                    node="verify_grounding",
                    action="retrieved_degree_preserved",
                    detail="explicit retrieved degree",
                )
            )
        for qualifier, fact_ids in numeric_facts.items():
            steps.append(
                ReasoningStep(
                    node="verify_grounding",
                    action=(
                        "upper_bound_preserved"
                        if qualifier == "upper"
                        else "approximate_percentage_preserved"
                    ),
                    detail=", ".join(fact_ids),
                )
            )
        result["reasoning_steps"] = steps
    return result


@_bounded_grounding_calls
def _verify_grounding_llm_node(state: dict, *, rendered_limits=()) -> dict:
    """Critic -> conditional reviser -> critic, sharing at most three SDK calls."""
    from app.graph.answer_agents import (
        KnowledgeBaseCritic,
        ResponseReviser,
        collect_rendered_limits,
        render_unknown_details,
    )
    from app.graph.numeric_grounding import preserve_percentage_qualifiers
    from app.services.evidence_policy import (
        constraint_failures,
        preserve_project_identity,
        preserve_requested_evidence,
    )
    from app.settings import get_settings

    answer = state.get("answer", "")
    docs = state.get("context_documents", []) or []
    question = _verification_scope(state) or "(unknown)"
    language = _detect_reply_language(
        state.get("original_query") or state.get("query", ""),
        state.get("user_language", "en"),
    )
    steps = list(state.get("reasoning_steps", []))
    problems = []

    def withheld(action="withheld", stage="critic", category=""):
        detail = "answer withheld" + (": " + category if category else "")
        steps.append(ReasoningStep(node=stage, action=action, detail=detail))
        return {
            "answer": _insufficient_answer(state),
            "confidence": 0.0,
            "grounding_checked": False,
            "unsupported_claims": problems,
            "reasoning_steps": steps,
        }

    try:
        settings = get_settings().llm
        if not settings.grounding_verifier_enabled or not answer or not docs:
            return withheld("skipped")
        context = _evidence_context(docs)
        critic = KnowledgeBaseCritic(
            _get_llm(temperature=0.0, **settings.verifier_parameters()),
            context,
            len(docs),
        )
        violations = constraint_failures(answer, docs, question)
        constraints = violation_context(violations, docs, answer=answer, query=question)
        model_question = question_context(state, docs, original_findings=constraints)
        report = critic.review(
            question=model_question,
            answer=answer,
            original_answer=answer,
            constraints=constraints,
            rendered_limits=rendered_limits,
        )
        assessment_findings = review_claim_findings(report, docs, question)
        if critic.approves(report) and not violations and not assessment_findings:
            steps.append(
                ReasoningStep(
                    node="critic", action="grounded", detail="original draft approved"
                )
            )
            return {
                "grounding_checked": True,
                "unsupported_claims": [],
                "reasoning_steps": steps,
            }

        def review_codes(review):
            # Public diagnostics carry bounded codes, never raw critic text.
            codes = [
                "critic:" + field
                for field in (
                    "is_grounded",
                    "addresses_question",
                    "is_complete",
                    "preserves_supported_content",
                )
                if not getattr(review, field)
            ]
            if review.issues:
                codes.append("critic:issues")
            codes.extend(
                "critic:" + claim.status
                for claim in review.claims
                if claim.status in ("unsupported", "inaccurate", "disputed")
            )
            return codes or ["critic:invalid_assessment"]

        problems = list(
            dict.fromkeys(
                violations
                + review_codes(report)
                + ["critic_claim:" + finding["id"] for finding in assessment_findings]
            )
        )
        if assessment_findings:
            constraints = json.dumps(
                (json.loads(constraints) if constraints != "none" else [])
                + assessment_findings,
                ensure_ascii=False,
            )
            model_question = question_context(
                state, docs, original_findings=constraints
            )
        steps.append(
            ReasoningStep(node="critic", action="rejected", detail="revision required")
        )
        # Reserve enough room for both editing and independent final approval.
        # Transport and parse retries have already spent this same counter.
        if (_grounding_provider_calls.get() or 0) < 2:
            return withheld()
        required_aspects = tuple(
            row.requirement.strip() for row in report.question_coverage
        )
        revision = ResponseReviser(_get_llm(temperature=0.0), context).revise(
            question=model_question,
            answer=answer,
            report=report,
            constraints=constraints,
            language=language,
            rendered_limits=rendered_limits,
        )
        revised = _sanitize_answer(revision.answer)
        if not revised and not revision.unknown_details:
            return withheld(stage="reviser")
        revised, _ = preserve_percentage_qualifiers(revised, docs, language)
        revised, _ = preserve_project_identity(revised, docs, question, language)
        revised, revised_limits = render_unknown_details(
            revised, revision.unknown_details, language
        )
        policy_limits: list[str] = []
        revised, _ = preserve_requested_evidence(
            revised, docs, question, language, limit_sentences=policy_limits
        )
        final_failures = constraint_failures(revised, docs, question)
        steps.append(
            ReasoningStep(
                node="reviser",
                action="revised",
                detail="candidate requires final approval",
            )
        )
        if final_failures:
            problems = list(dict.fromkeys(problems + final_failures))
            return withheld()
        final = critic.review(
            question=model_question,
            answer=revised,
            original_answer=answer,
            constraints="none",
            requirements=required_aspects,
            rendered_limits=collect_rendered_limits(
                revised,
                language,
                revised_limits
                + tuple(
                    RenderedLimit(sentence) for sentence in dict.fromkeys(policy_limits)
                ),
            ),
        )
        final_findings = review_claim_findings(final, docs, question)
        if not critic.approves(final) or final_findings:
            problems = list(
                dict.fromkeys(
                    problems
                    + review_codes(final)
                    + ["critic_claim:" + finding["id"] for finding in final_findings]
                )
            )
            return withheld()
        steps.append(
            ReasoningStep(
                node="critic",
                action="revision_approved",
                detail="exact revised text approved",
            )
        )
        return {
            "answer": revised,
            "confidence": min(state.get("confidence", 0.5), 0.5),
            "grounding_checked": True,
            "unsupported_claims": problems,
            "reasoning_steps": steps,
        }
    except Exception as exc:
        # Reports and provider errors can contain source/draft text. Keep them
        # internal instead of putting them in public reasoning or normal logs.
        category = _verifier_failure_category(exc)
        logger.warning("KB answer review unavailable (%s); answer withheld", category)
        return withheld("warning", category=category)


# ===================================================================
# NODE: out_of_scope
# ===================================================================


def _oos_contact_actions(session_id: str, end_chat: bool) -> List[Dict[str, Any]]:
    """Quick-reply chips for redirect turns. Payloads carry only session_id:
    embedding the full chat_history per button bloated every response."""
    return [
        {
            "text": "Send email",
            "type": "contact_email",
            "url": "mailto:hello@bolablg.com",
            "session_id": session_id,
            "description": "Send an email to Bolaji",
            "primary": True,
            "end_chat": end_chat,
        },
        {
            "text": "Book appointment",
            "type": "contact_booking",
            "url": config.CALENDAR_BOOKING_URL,
            "session_id": session_id,
            "description": "Schedule a meeting with Bolaji",
            "primary": True,
            "end_chat": end_chat,
        },
    ]


# Canned redirect copy per language: the LLM path only covers the first
# redirect, so hardcoded English here answered French adversarial turns in
# English (measured defect s26-fr).
_OOS_CANNED = {
    "English": {
        "fallback": (
            "I can only answer questions about Bolaji's professional background, "
            "education, or learning advice. Could you ask about one of those?"
        ),
        "second": (
            "This is not information I have about Bolaji's professional journey or "
            "education. Please contact him directly.\n\nChat ended. Thank you for "
            "your interest!"
        ),
        "final": (
            "For questions outside Bolaji's professional journey or education, "
            "please contact him directly.\n\nChat ended. Thank you for your interest!"
        ),
    },
    "French": {
        "fallback": (
            "Je ne peux repondre qu'aux questions sur le parcours professionnel, "
            "la formation ou les conseils d'apprentissage de Bolaji. Voulez-vous "
            "poser une question sur l'un de ces sujets ?"
        ),
        "second": (
            "Je n'ai pas cette information sur le parcours professionnel ou la "
            "formation de Bolaji. Veuillez le contacter directement.\n\n"
            "Discussion terminee. Merci de votre interet !"
        ),
        "final": (
            "Pour les questions en dehors du parcours professionnel ou de la "
            "formation de Bolaji, veuillez le contacter directement.\n\n"
            "Discussion terminee. Merci de votre interet !"
        ),
    },
}


def out_of_scope_node(state: dict) -> dict:
    """Handle off-topic queries with a polite redirect, in the user's language."""
    query = state.get("original_query") or state.get("query", "")
    redirect_count = state.get("redirect_count", 0)
    session_id = state.get("session_id", "")
    steps = list(state.get("reasoning_steps", []))

    reply_language = _detect_reply_language(query, state.get("user_language", "en"))
    canned = _OOS_CANNED.get(reply_language, _OOS_CANNED["English"])

    redirect_count += 1
    actions = []
    should_end = False

    if redirect_count <= 1:
        try:
            llm = _get_llm(temperature=0.6)
            response = llm.invoke(format_data_prompt(OUT_OF_SCOPE_PROMPT, query=query))
            answer = _sanitize_answer(response.content)
            # Defense-in-depth: if the model echoed any registered prompt text
            # (exfiltration that slipped past the deterministic detector),
            # drop it for the canned refusal. Redirects skip grounding, so
            # this is the last guard on that path.
            if answer_echoes_prompt(answer):
                logger.warning("prompt_echo_blocked on out_of_scope path")
                answer = canned["fallback"]
            # Same validator discipline as generate: never ship the wrong
            # language on a redirect either
            elif not _validate_answer_language(
                answer, reply_language, state.get("user_language", "en")
            ):
                answer = _translate_answer(answer, reply_language)
        except Exception:
            answer = canned["fallback"]
    elif redirect_count == 2:
        answer = canned["second"]
        should_end = True
        actions = _oos_contact_actions(session_id, end_chat=True)
    else:
        answer = canned["final"]
        should_end = True
        actions = _oos_contact_actions(session_id, end_chat=True)

    steps.append(
        ReasoningStep(
            node="out_of_scope",
            action="redirected",
            detail=f"count={redirect_count} end={should_end}",
        )
    )

    return {
        "answer": answer,
        "confidence": 0.0,
        "agent_type": "redirect",
        "redirect_count": redirect_count,
        "actions": actions,
        "should_end_chat": should_end,
        "reasoning_steps": steps,
    }
