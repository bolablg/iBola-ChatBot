"""
Agentic RAG graph state and structured output models.
All LLM calls that require deterministic parsing use Pydantic structured outputs.
"""

import unicodedata
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple

from langchain_core.documents import Document
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
)
from typing_extensions import TypedDict

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AgentCategory(str, Enum):
    PROFESSIONAL = "professional"
    EDUCATION = "education"
    LEARNING = "learning"
    OUT_OF_SCOPE = "out_of_scope"


class RoutingDestination(str, Enum):
    RETRIEVE = "retrieve"
    OUT_OF_SCOPE = "out_of_scope"
    GENERATE = "generate"
    REWRITE_QUERY = "rewrite_query"


# ---------------------------------------------------------------------------
# Structured LLM output models
# ---------------------------------------------------------------------------


class GuardrailScoring(BaseModel):
    """Structured output for guardrail evaluation — temperature 0.0.

    Also carries the condense rewrites (standalone + English retrieval form)
    so scoring and condensation share ONE LLM call per turn: the separate
    condense call added ~1-1.5s to every retrieval turn (measured p95 8.5s
    vs the 6s target).
    """

    score: int = Field(
        ge=0,
        le=100,
        description="Relevance score 0-100. High = on-topic about Bolaji's professional life, education, or learning advice.",
    )
    category: str = Field(
        description="One of: professional, education, learning, out_of_scope"
    )
    reasoning: str = Field(description="One-sentence explanation of the score.")
    standalone_query: str = Field(
        default="",
        description=(
            "The query rewritten as a standalone English question with "
            "pronouns and ellipsis resolved against the "
            "chat history. Keep an already standalone English question intact."
        ),
    )
    retrieval_query_en: str = Field(
        default="",
        description=(
            "The standalone question in ENGLISH, used only to search an "
            "English knowledge base. Equal to standalone_query when the "
            "question is already English."
        ),
    )


class GradeDocuments(BaseModel):
    """Binary relevance grading for a retrieved document — temperature 0.0."""

    is_relevant: bool = Field(
        description="True if the document helps answer the query."
    )
    reasoning: str = Field(default="", description="Brief explanation.")


class BatchGradeResult(BaseModel):
    """Structured output for batch document grading — temperature 0.0."""

    relevant_indices: List[int] = Field(
        description=(
            "List of 0-based document indices that are relevant to the query. "
            "Empty list if none are relevant."
        ),
    )


class QueryRewrite(BaseModel):
    """Structured output for query rewriting — temperature 0.3."""

    rewritten_query: str = Field(
        description="Improved, more specific query for better retrieval."
    )


class CondensedQuery(BaseModel):
    """Structured output for condense-first standalone rewriting, temp 0."""

    standalone_query: str = Field(
        description=(
            "The follow-up question rewritten as a fully standalone question "
            "in English, with every pronoun and ellipsis "
            "resolved against the conversation."
        )
    )
    retrieval_query_en: str = Field(
        default="",
        description=(
            "The standalone English question used to "
            "search an English knowledge base. Equal to standalone_query "
            "when the question is already in English."
        ),
    )


def normalize_unknown_topic(value: str) -> str:
    """Validate and normalize one topic before it can appear in visitor copy."""
    from app.services.evidence_policy import is_policy_rule_label

    label = " ".join(unicodedata.normalize("NFC", value).split())
    if (
        not label
        or len(label) > 180
        or label.endswith(".")
        or is_policy_rule_label(label)
        or not any(char.isalpha() for char in label)
        or any(
            unicodedata.category(char)[0] == "C"
            or not (
                char.isalnum()
                or unicodedata.category(char).startswith("M")
                or char in " .,'’()/+#&-"
            )
            for char in value
        )
    ):
        raise ValueError("Unknown details must be short plain-text topic labels")
    return label


class GeneratedAnswer(BaseModel):
    """Structured generation output."""

    answer: str = Field(description="The English answer to the user's question.")
    confidence: float = Field(
        ge=0.0, le=1.0, default=0.8, description="Confidence in the answer."
    )
    unknown_details: Tuple[StrictStr, ...] = Field(default=(), max_length=8)
    unknown_requirement_refs: Tuple[StrictInt, ...] = Field(default=(), max_length=8)

    @field_validator("unknown_requirement_refs")
    @classmethod
    def validate_unknown_requirement_refs(cls, values):
        if any(ref < 1 or ref > 24 for ref in values) or len(set(values)) != len(
            values
        ):
            raise ValueError(
                "Unknown requirement references must be distinct checklist IDs"
            )
        return values

    @field_validator("unknown_details")
    @classmethod
    def validate_unknown_details(cls, values):
        labels = [normalize_unknown_topic(value) for value in values]
        if len({label.casefold() for label in labels}) != len(labels):
            raise ValueError("Unknown topic labels must be distinct")
        return tuple(labels)


@dataclass(frozen=True)
class RenderedLimit:
    sentence: str
    topic: str = ""


class ClaimAssessment(BaseModel):
    """One critic finding, bound to numbered evidence in this invocation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim: str = Field(min_length=1, max_length=1200)
    kind: Literal["profile_fact", "evidence_limit", "nonfactual"]
    status: Literal[
        "accurate", "inaccurate", "disputed", "unsupported", "not_applicable"
    ]
    evidence_refs: List[StrictInt] = Field(max_length=32)
    explanation: str = Field(min_length=1, max_length=800)
    unknown_ref: StrictInt = Field(
        default=0, description="Reference for an app policy limit only. Otherwise 0."
    )


class QuestionCoverage(BaseModel):
    """Semantic verdict for a requested fact or rendered uncertainty."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement: str = Field(min_length=1, max_length=240)
    resolution: Literal["supported_answer", "explicit_unknown", "missing"]
    unknown_ref: StrictInt = 0


MAX_CRITIC_ISSUES = 32


class CriticReport(BaseModel):
    """Review only. Required strict flags prevent implicit approval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    is_grounded: StrictBool
    addresses_question: StrictBool
    is_complete: StrictBool
    preserves_supported_content: StrictBool
    claims: List[ClaimAssessment] = Field(min_length=1, max_length=48)
    question_coverage: List[QuestionCoverage] = Field(min_length=1, max_length=24)
    issues: List[str] = Field(max_length=MAX_CRITIC_ISSUES)

    @field_validator("question_coverage")
    @classmethod
    def validate_coverage_labels(cls, rows):
        labels = [row.requirement.strip() for row in rows]
        if not all(labels) or len(labels) != len(set(labels)):
            raise ValueError("Invalid or duplicate question requirements")
        return rows

    @classmethod
    def provider_json_schema(cls):
        """Keep the provider grammar small; enforce all bounds on returned JSON.

        Counted nested arrays can exceed Gemini's grammar state limit. Only
        top-level nonempty arrays retain their minimum on the wire. Types,
        required fields, enums and forbidden extra fields stay in the grammar.
        """

        def simplify(schema):
            result = {
                key: value
                for key, value in schema.items()
                if key not in {"minItems", "maxItems", "minLength", "maxLength"}
            }
            # Property and definition names are data, not schema keywords.
            for key in ("properties", "$defs", "definitions"):
                if key in result:
                    result[key] = {
                        name: simplify(child) for name, child in result[key].items()
                    }
            for key in ("items", "additionalProperties"):
                if isinstance(result.get(key), dict):
                    result[key] = simplify(result[key])
            for key in ("anyOf", "allOf", "oneOf", "prefixItems"):
                if key in result:
                    result[key] = [simplify(child) for child in result[key]]
            return result

        from app.graph.prompts import (
            CRITIC_CLAIM_STATUS_DESCRIPTION,
            CRITIC_COVERAGE_LABEL_DESCRIPTION,
            CRITIC_UNKNOWN_REFERENCE_DESCRIPTION,
        )

        local_schema = cls.model_json_schema()
        schema = simplify(local_schema)
        for name, prop in local_schema.get("properties", {}).items():
            if prop.get("type") == "array" and prop.get("minItems") == 1:
                schema["properties"][name]["minItems"] = 1
        label = (
            schema.get("$defs", {})
            .get("QuestionCoverage", {})
            .get("properties", {})
            .get("requirement")
        )
        if label is not None:
            label["description"] = CRITIC_COVERAGE_LABEL_DESCRIPTION
        status = (
            schema.get("$defs", {})
            .get("ClaimAssessment", {})
            .get("properties", {})
            .get("status")
        )
        if status is not None:
            status["description"] = CRITIC_CLAIM_STATUS_DESCRIPTION
        unknown_ref = (
            schema.get("$defs", {})
            .get("ClaimAssessment", {})
            .get("properties", {})
            .get("unknown_ref")
        )
        if unknown_ref is not None:
            unknown_ref["description"] = CRITIC_UNKNOWN_REFERENCE_DESCRIPTION
        claim = schema.get("$defs", {}).get("ClaimAssessment")
        if claim is not None:
            branches = []
            for kind in ("profile_fact", "evidence_limit", "nonfactual"):
                branch = deepcopy(claim)
                props = branch["properties"]
                props["kind"]["enum"] = [kind]
                props["status"]["enum"] = (
                    ["not_applicable"]
                    if kind == "nonfactual"
                    else ["accurate", "inaccurate", "disputed", "unsupported"]
                )
                props["unknown_ref"].pop("default", None)
                if kind == "evidence_limit":
                    props["unknown_ref"]["minimum"] = 1
                else:
                    props["unknown_ref"]["enum"] = [0]
                branch["required"] = list(
                    dict.fromkeys([*branch["required"], "unknown_ref"])
                )
                branches.append(branch)
            schema["$defs"]["ClaimAssessment"] = {"anyOf": branches}
        coverage = schema.get("$defs", {}).get("QuestionCoverage")
        if coverage is not None:
            branches = []
            for resolution in ("supported_answer", "explicit_unknown", "missing"):
                branch = deepcopy(coverage)
                props = branch["properties"]
                props["resolution"]["enum"] = [resolution]
                props["unknown_ref"].pop("default", None)
                if resolution == "explicit_unknown":
                    props["unknown_ref"]["minimum"] = 1
                else:
                    props["unknown_ref"]["enum"] = [0]
                branch["required"] = list(
                    dict.fromkeys([*branch["required"], "unknown_ref"])
                )
                branches.append(branch)
            schema["$defs"]["QuestionCoverage"] = {"anyOf": branches}
        return schema


class ReasoningStep(BaseModel):
    """Tracks a single step in the agent workflow for debugging / tracing."""

    node: str
    action: str
    detail: str = ""


# ---------------------------------------------------------------------------
# Graph State — passed through every node
# ---------------------------------------------------------------------------


@dataclass
class GraphState:
    """Mutable state passed through the LangGraph workflow."""

    # --- Input ---
    query: str = ""
    chat_history: List[Tuple[str, str]] = field(default_factory=list)
    session_id: str = ""
    user_language: str = "en"

    # --- Routing ---
    category: AgentCategory = AgentCategory.PROFESSIONAL
    guardrail_score: int = 50
    routing_destination: RoutingDestination = RoutingDestination.RETRIEVE

    # --- Retrieval ---
    documents: List[Document] = field(default_factory=list)
    graded_documents: List[Document] = field(default_factory=list)

    # --- Generation ---
    answer: str = ""
    confidence: float = 0.0

    # --- Control flow ---
    retrieval_attempts: int = 0
    max_retrieval_attempts: int = 2
    rewritten_query: str = ""

    # --- Metadata ---
    agent_type: str = "professional"
    reasoning_steps: List[ReasoningStep] = field(default_factory=list)
    actions: List[Dict[str, Any]] = field(default_factory=list)
    redirect_count: int = 0
    should_end_chat: bool = False

    # --- Request context (for logging) ---
    request_info: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# TypedDict state for LangGraph (shallow-merge per key)
# ---------------------------------------------------------------------------


class WorkflowState(TypedDict, total=False):
    """LangGraph state schema. Each node returns only the keys it modifies.

    LangGraph with TypedDict uses shallow merge (last-writer-wins per key),
    so keys not returned by a node persist from the previous state.
    """

    # Input
    query: str
    chat_history: List[Tuple[str, str]]
    session_id: str
    user_language: str

    # Routing
    category: AgentCategory
    guardrail_score: int
    routing_destination: RoutingDestination

    # Retrieval
    documents: List[Document]
    graded_documents: List[Document]

    # Generation
    answer: str
    confidence: float
    unknown_details: Tuple[str, ...]
    # Chunks that actually entered the generation context (post budget+dedup)
    context_documents: List[Document]
    # Set by generation; retained through repairs even if source arrays change.
    requires_grounding: bool
    # Claim-level grounding verification (verify_grounding node)
    grounding_checked: bool
    verification_method: str
    unsupported_claims: List[str]

    # Control flow
    retrieval_attempts: int
    max_retrieval_attempts: int
    rewritten_query: str
    # The user's question as asked (before condense), kept for validators
    original_query: str
    # English-normalized query used ONLY for retrieval (the KB is mostly
    # English)
    retrieval_query: str

    # Metadata
    agent_type: str
    reasoning_steps: List[ReasoningStep]
    actions: List[Dict[str, Any]]
    redirect_count: int
    should_end_chat: bool

    # Request context
    request_info: Dict[str, Any]
