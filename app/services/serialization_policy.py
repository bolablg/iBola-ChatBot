"""Keep unpatched native JSON interfaces outside the configured application."""

import os
from collections.abc import Mapping

TRACING_FLAGS = ("LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2")
TRACING_CREDENTIALS = ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
_DISABLED = {"", "0", "false", "no", "off"}


def validate_serialization_policy(environ: Mapping[str, str] | None = None) -> None:
    """Reject configuration that activates unreviewed LangSmith JSON paths."""
    environ = os.environ if environ is None else environ
    enabled = any(
        environ.get(name, "").strip().lower() not in _DISABLED for name in TRACING_FLAGS
    )
    credentials = any(environ.get(name, "").strip() for name in TRACING_CREDENTIALS)
    if enabled or credentials:
        raise ValueError(
            "LangSmith tracing and credentials require a new serialization "
            "security review before activation."
        )
