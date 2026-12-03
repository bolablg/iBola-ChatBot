"""Operational checkpoints, independent of prompt text and public responses."""

from __future__ import annotations

import time
from contextvars import ContextVar
from functools import wraps

_observer = ContextVar("session_archive_observer", default=None)


def observed_execution(function):
    @wraps(function)
    def wrapped(
        self,
        user_input,
        chat_history=None,
        session_id="",
        user_language="en",
        request_info=None,
    ):
        observer = (request_info or {}).get("archive_observer")
        token = _observer.set(observer)
        try:
            response = function(
                self, user_input, chat_history, session_id, user_language, request_info
            )
            if observer is not None:
                observer.assert_healthy()
                # This private cache snapshot is removed at every HTTP boundary.
                response["_archive_snapshot"] = observer.snapshot()
            return response
        finally:
            _observer.reset(token)

    return wrapped


def observed_search(function):
    @wraps(function)
    def wrapped(self, query, *args, **kwargs):
        return recorded_retrieval(
            type(self).__name__ + "." + function.__name__,
            lambda: function(self, query, *args, **kwargs),
            query,
            {"positional": args, **kwargs},
        )

    return wrapped


def recorded_retrieval(engine, operation, query, options):
    started = time.monotonic()
    observer = _observer.get()
    if observer is not None:
        observer.assert_healthy()
    try:
        documents = operation()
    except Exception as exc:
        if observer is not None:
            observer.checkpoint(
                "search",
                {
                    "query": query,
                    "engine": engine,
                    "options": options,
                    "outcome": "error",
                    "error_type": type(exc).__name__,
                    "documents": [],
                    "duration_ms": (time.monotonic() - started) * 1000,
                },
            )
        raise
    if observer is not None:
        saved = [
            (
                {
                    "page_content": item[0].page_content,
                    "metadata": item[0].metadata,
                    "retrieval_score": item[1],
                }
                if isinstance(item, tuple)
                else item
            )
            for item in documents
        ]
        observer.checkpoint(
            "search",
            {
                "query": query,
                "engine": engine,
                "options": options,
                "outcome": "success",
                "documents": saved,
                "duration_ms": (time.monotonic() - started) * 1000,
            },
        )
    return documents


def observed_node(name, function):
    @wraps(function)
    def wrapped(state):
        started = time.monotonic()
        observer = _observer.get()
        if observer is not None:
            observer.assert_healthy()
        result = function(state)
        observer = _observer.get()
        if observer is not None:
            # Operational state only. Raw prompts, rejected drafts and model
            # chain-of-thought are not part of the diagnostics contract.
            keys = {
                "documents",
                "graded_documents",
                "context_documents",
                "original_query",
                "retrieval_query",
                "rewritten_query",
                "retrieval_attempts",
                "category",
                "confidence",
                "grounding_checked",
                "verification_method",
                "unsupported_claims",
                "workflow_errors",
                "workflow_warnings",
                "reasoning_steps",
                "guardrail_score",
                "routing_destination",
                "unknown_details",
                "requires_grounding",
                "max_retrieval_attempts",
                "agent_type",
                "actions",
                "redirect_count",
                "should_end_chat",
            }
            observer.checkpoint(
                "node",
                {
                    "node": name,
                    "duration_ms": (time.monotonic() - started) * 1000,
                    "state": {
                        key: value for key, value in result.items() if key in keys
                    },
                },
            )
        return result

    return wrapped


def assert_archive_healthy():
    observer = _observer.get()
    if observer is not None:
        observer.assert_healthy()


def observe_model_call(model, response, duration_ms, error_type=None):
    observer = _observer.get()
    if observer is not None:
        usage = getattr(response, "usage_metadata", None)
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump(mode="json")
        observer.checkpoint(
            "node",
            {
                "node": "model_call",
                "model": model,
                "duration_ms": duration_ms,
                "usage_metadata": usage,
                "outcome": "error" if error_type else "success",
                "error_type": error_type,
            },
        )
