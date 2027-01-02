"""
Pydantic-settings based configuration for the iBola chatbot.

Loads from environment variables and .env files with type validation.
This is the modern replacement for the flat config.py module.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from config import CALENDAR_BOOKING_URL

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class LLMSettings(BaseSettings):
    """LLM / Gemini configuration."""

    model_config = SettingsConfigDict(env_prefix="LLM_")

    model_name: str = "gemini-3.5-flash-lite"
    default_thinking_level: Literal["minimal", "low", "medium", "high"] = "low"
    generation_thinking_level: Optional[Literal["minimal", "low", "medium", "high"]] = (
        None
    )
    # None selects low for the current Flash-Lite family only. Other
    # models retain their default level unless explicitly configured.
    routing_thinking_level: Optional[Literal["minimal", "low", "medium", "high"]] = None
    generation_thinking_budget: int = 256
    verifier_model_name: str = "gemini-3.5-flash-lite"
    verifier_thinking_level: Literal["minimal", "low", "medium", "high"] = "low"
    generation_temperature: float = 0.7
    max_retrieval_attempts: int = 2
    # Claim-level grounding verifier after generate (fail closed on
    # unsupported profile claims). One extra temperature-0 call per turn.
    grounding_verifier_enabled: bool = True

    def thinking_parameters(self, generation=False):
        if self.model_name.startswith("gemini-2.5"):
            return {
                "thinking_budget": self.generation_thinking_budget if generation else 0
            }
        return {
            "thinking_level": (
                self.generation_thinking_level or self.default_thinking_level
                if generation
                else self.default_thinking_level
            )
        }

    def verifier_parameters(self):
        if self.verifier_model_name.startswith("gemini-2.5-"):
            return {"model": self.verifier_model_name, "thinking_budget": 0}
        return {
            "model": self.verifier_model_name,
            "thinking_level": self.verifier_thinking_level,
        }

    def routing_parameters(self):
        """Keep lightweight routing separate from generation and verification."""
        if self.model_name.startswith("gemini-2.5"):
            return {"thinking_budget": 0}
        level = self.routing_thinking_level
        if level is None:
            level = (
                "low"
                if self.model_name.startswith("gemini-3.5-flash-lite")
                else self.default_thinking_level
            )
        return {"thinking_level": level}


class SearchSettings(BaseSettings):
    """Hybrid search configuration.

    These knobs feed the graph's retrieve and generate nodes directly, so a
    context-budget sweep (rerank-top 3 vs 5 vs 8) is an env change scored by
    scripts/run_eval.py, not a code change.
    """

    model_config = SettingsConfigDict(env_prefix="SEARCH_")

    use_hybrid: bool = True
    use_reranker: bool = True
    rrf_rank_constant: int = 60
    # How many chunks retrieval returns to the grader.
    vector_top_k: int = 8
    vector_fetch_k: int = 24
    bm25_top_k: int = 8
    # How many graded chunks reach the generation context (precision beats
    # volume: adopt the smallest budget that holds eval accuracy).
    generation_context_docs: int = 5
    # Near-duplicate filter applied when assembling the generation context.
    context_dedup_overlap: float = 0.8
    reranker_model: str = "BAAI/bge-reranker-v2-m3"


class HandoffSettings(BaseSettings):
    """Optional first-hand context invitation, local validation first."""

    model_config = SettingsConfigDict(env_prefix="HANDOFF_")
    enabled: bool = False


class ArchiveSettings(BaseSettings):
    """Private session archives, inactive until explicitly configured."""

    model_config = SettingsConfigDict(env_prefix="ARCHIVE_", hide_input_in_errors=True)
    enabled: bool = False
    auth_key: SecretStr | None = None
    session_enabled: bool = False
    identity_key: SecretStr | None = None
    worker_version: str = ""
    timeout_seconds: float = Field(default=1.8, ge=0.1, le=2.0)
    # ``worker`` remains available for rollback. ``gcs`` writes one
    # generation-checked JSON object per conversation directly from Cloud Run.
    storage_backend: Literal["worker", "gcs"] = "worker"
    bucket: str = ""
    prefix: str = "ibola/archives/v3/sessions"
    project_id: str = ""
    credentials_path: str = ""


@lru_cache(maxsize=1)
def get_archive_settings() -> ArchiveSettings:
    return ArchiveSettings()


class CacheSettings(BaseSettings):
    """Cache configuration."""

    model_config = SettingsConfigDict(env_prefix="CACHE_")

    response_ttl: int = 1800  # 30 minutes
    language_ttl: int = 7200  # 2 hours


class TracingSettings(BaseSettings):
    """Langfuse tracing configuration.

    ``enabled`` may be left unset: tracing auto-enables when both keys are
    present (see ``is_active``). ``host`` accepts either LANGFUSE_HOST (SDK
    default) or LANGFUSE_BASE_URL (what the owner set).
    """

    model_config = SettingsConfigDict(env_prefix="LANGFUSE_", populate_by_name=True)

    enabled: Optional[bool] = None
    public_key: Optional[str] = None
    secret_key: Optional[str] = None
    host: str = Field(
        default="https://cloud.langfuse.com",
        validation_alias=AliasChoices("LANGFUSE_HOST", "LANGFUSE_BASE_URL"),
    )

    @property
    def is_active(self) -> bool:
        """Explicit enable/disable wins; only an unset flag auto-detects keys."""
        if self.enabled is not None:
            return self.enabled
        return bool(self.public_key and self.secret_key)


class AppSettings(BaseSettings):
    """Main application settings."""

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    # --- API keys ---
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")

    # Reviewed native-JSON scope excludes LangSmith tracing and remote clients.
    langsmith_tracing: bool = Field(
        default=False, alias="LANGSMITH_TRACING", exclude=True
    )
    langchain_tracing: bool = Field(
        default=False, alias="LANGCHAIN_TRACING", exclude=True
    )
    langchain_tracing_v2: bool = Field(
        default=False, alias="LANGCHAIN_TRACING_V2", exclude=True
    )
    langsmith_api_key: SecretStr | None = Field(
        default=None, alias="LANGSMITH_API_KEY", exclude=True, repr=False
    )
    langchain_api_key: SecretStr | None = Field(
        default=None, alias="LANGCHAIN_API_KEY", exclude=True, repr=False
    )

    # --- GCP ---
    gcp_project_id: str = Field(default="", alias="GCP_PROJECT_ID")
    gcp_sa_credentials_path: str = Field(
        default=str(_PROJECT_ROOT / "_conf" / "ibola_agent_sa.json"),
        alias="GCP_SA_CREDENTIALS_PATH",
    )

    # --- Paths ---
    db_path: str = Field(default=str(_PROJECT_ROOT / "chroma_db"), alias="DB_PATH")
    data_path: str = Field(default=str(_PROJECT_ROOT / "data"), alias="DATA_PATH")

    # --- Integrations ---
    gchat_webhook_url: Optional[str] = Field(default=None, alias="GCHAT_WEBHOOK_URL")
    redirect_log_sheet_id: Optional[str] = Field(
        default=None, alias="REDIRECT_LOG_SHEET_ID"
    )
    google_oauth_credentials_path: Optional[str] = Field(
        default=None, alias="GOOGLE_OAUTH_CREDENTIALS_PATH"
    )

    # --- Server ---
    host: str = Field(
        default="0.0.0.0",  # nosec B104 - required for Docker/Cloud Run
        alias="HOST",
    )
    port: int = Field(default=8000, alias="PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # --- Security ---
    allowed_origin_regex: str = Field(
        default=r"https://(.+\.)?bolablg\.com",
        alias="ALLOWED_ORIGIN_REGEX",
    )

    # --- Languages ---
    supported_languages: List[str] = Field(
        default=["en"],
    )

    # --- Contact ---
    contact_email: str = "hello@bolablg.com"
    calendar_booking_url: str = CALENDAR_BOOKING_URL
    linkedin_url: str = "https://linkedin.com/in/bolablg"

    # --- Sub-settings ---
    llm: LLMSettings = Field(default_factory=LLMSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    handoff: HandoffSettings = Field(default_factory=HandoffSettings)
    tracing: TracingSettings = Field(default_factory=TracingSettings)

    @model_validator(mode="after")
    def validate_serialization_configuration(self):
        from app.services.serialization_policy import validate_serialization_policy

        validate_serialization_policy(
            {
                "LANGSMITH_TRACING": str(self.langsmith_tracing),
                "LANGCHAIN_TRACING": str(self.langchain_tracing),
                "LANGCHAIN_TRACING_V2": str(self.langchain_tracing_v2),
                "LANGSMITH_API_KEY": (
                    self.langsmith_api_key.get_secret_value()
                    if self.langsmith_api_key
                    else ""
                ),
                "LANGCHAIN_API_KEY": (
                    self.langchain_api_key.get_secret_value()
                    if self.langchain_api_key
                    else ""
                ),
            }
        )
        return self

    @field_validator("gemini_api_key")
    @classmethod
    def validate_gemini_key(cls, v: str) -> str:
        if not v:
            raise ValueError(
                "GEMINI_API_KEY is required. Set it in .env or as an environment variable."
            )
        return v


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings singleton."""
    return AppSettings()
