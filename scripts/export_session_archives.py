#!/usr/bin/env python3
"""Download private session JSON and produce deterministic analysis datasets."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import SecretStr  # noqa: E402

from app.services.archive_transport import _unique_object  # noqa: E402
from app.services.session_archive import SessionTransport, _key  # noqa: E402


def write_private(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


async def download(destination, *, conversation=None, transport=None):
    transport = transport or SessionTransport(
        _key(SecretStr(os.environ["ARCHIVE_OWNER_KEY"])),
        os.environ["ARCHIVE_WORKER_VERSION"],
    )
    identifiers, cursor = [], ""
    if conversation:
        identifiers = [conversation]
    else:
        while True:
            page = await transport.request(
                "POST",
                "/v2/archive/sessions",
                json.dumps({"after": cursor}).encode(),
                maximum=65536,
            )
            if page.get("outcome") != "ready":
                raise ValueError("archive_listing_unavailable")
            identifiers.extend(
                row["conversation_id"]
                for row in json.loads(page["listing"])
                if row["revision"] == row["materialized_revision"]
                and not row.get("active", False)
            )
            cursor = page.get("next_cursor")
            if not cursor:
                break
    for identifier in identifiers:
        if len(identifier) != 64 or any(
            c not in "0123456789abcdef" for c in identifier
        ):
            raise ValueError("invalid_conversation_identifier")
        result = None
        for _ in range(4):
            result = await transport.download_file(
                identifier, destination / f"{identifier}.json"
            )
            if result:
                break
            await asyncio.sleep(1.2)
        if not result:
            raise ValueError("session_materialization_pending")
    return len(identifiers)


class _JSONStream:
    """Decode one turn at a time, including strings spanning read boundaries."""

    def __init__(self, stream):
        self.stream, self.buffer, self.position, self.eof = stream, "", 0, False
        self.decoder = json.JSONDecoder(object_pairs_hook=_unique_object)

    def more(self):
        part = self.stream.read(65536)
        self.buffer = self.buffer[self.position :] + part
        self.position = 0
        self.eof = not part
        if len(self.buffer) > 512_000_000:
            raise ValueError("turn_exceeds_journal_capacity")

    def peek(self):
        while True:
            while (
                self.position < len(self.buffer)
                and self.buffer[self.position].isspace()
            ):
                self.position += 1
            if self.position < len(self.buffer):
                return self.buffer[self.position]
            if self.eof:
                return ""
            self.more()

    def take(self, character):
        if self.peek() != character:
            raise ValueError("invalid_session_json")
        self.position += 1

    def value(self):
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.position)
                # A number can be split at a read boundary. Obtain its delimiter.
                if end == len(self.buffer) and not self.eof:
                    self.more()
                    continue
                self.position = end
                return value
            except json.JSONDecodeError:
                if self.eof:
                    raise ValueError("invalid_session_json") from None
                self.more()


def session_items(path):
    with path.open(encoding="utf-8") as stream:
        reader, header = _JSONStream(stream), {}
        reader.take("{")
        while True:
            key = reader.value()
            if type(key) is not str or key in header:
                raise ValueError("invalid_session_header")
            reader.take(":")
            if key == "turns":
                if (
                    header.get("schema_version") != 2
                    or type(header.get("conversation_id")) is not str
                    or type(header.get("revision")) is not int
                ):
                    raise ValueError("invalid_session_header")
                yield header, None
                reader.take("[")
                if reader.peek() != "]":
                    while True:
                        turn = reader.value()
                        if type(turn) is not dict:
                            raise ValueError("invalid_session_turn")
                        yield header, turn
                        if reader.peek() == "]":
                            break
                        reader.take(",")
                reader.take("]")
                reader.take("}")
                if reader.peek():
                    raise ValueError("trailing_session_content")
                return
            header[key] = reader.value()
            reader.take(",")


def analyze(source, destination):
    files = sorted(source.glob("*.json"))
    if len(files) > 5000:
        raise ValueError("select_a_smaller_analysis_batch")
    latencies, sources, sessions = [], {}, set()
    counts = {
        "turns": 0,
        "completed": 0,
        "failed": 0,
        "incomplete": 0,
        "grounded": 0,
        "cached": 0,
        "workflow_errors": 0,
        "searches": 0,
        "retrieved_chunks": 0,
        "interrupted_streams": 0,
        "model_calls": 0,
        "model_calls_usage_missing": 0,
        "observed_prompt_tokens": 0,
        "observed_output_tokens": 0,
    }
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = destination / "turns.jsonl.tmp"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            for path in files:
                if path.is_symlink() or path.stat().st_size > 5_000_000_000:
                    raise ValueError("invalid_analysis_file")
                for document, turn in session_items(path):
                    if turn is None:
                        if document["conversation_id"] in sessions:
                            raise ValueError("duplicate_session")
                        sessions.add(document["conversation_id"])
                        continue
                    counts["turns"] += 1
                    status = turn["status"]
                    counts[
                        (
                            "completed"
                            if status == "completed"
                            else "failed" if status == "failed" else "incomplete"
                        )
                    ] += 1
                    response = turn.get("response") or {}
                    counts["grounded"] += response.get("grounding_checked") is True
                    counts["cached"] += response.get("cached") is True
                    counts["workflow_errors"] += len(
                        response.get("workflow_errors", [])
                    )
                    duration = turn.get("delivery", {}).get(
                        "server_observed_elapsed_ms", response.get("total_duration_ms")
                    )
                    if type(duration) in {int, float}:
                        latencies.append(duration)
                    counts["interrupted_streams"] += (
                        turn.get("delivery", {}).get("observation")
                        == "stream_interrupted"
                    )
                    for event in turn["events"]:
                        payload = event["payload"]
                        if event["kind"] == "search":
                            counts["searches"] += 1
                            chunks = payload.get("documents", [])
                            counts["retrieved_chunks"] += len(chunks)
                            for chunk in chunks:
                                name = str(
                                    chunk.get("metadata", {}).get("source", "unknown")
                                )
                                sources[name] = sources.get(name, 0) + 1
                        if (
                            event["kind"] in {"node", "usage"}
                            and payload.get("node") == "model_call"
                        ):
                            counts["model_calls"] += 1
                            usage = payload.get("usage_metadata")
                            counts["model_calls_usage_missing"] += usage is None
                            usage = usage or {}
                            counts["observed_prompt_tokens"] += (
                                usage.get("prompt_token_count") or 0
                            )
                            counts["observed_output_tokens"] += (
                                usage.get("candidates_token_count") or 0
                            )
                    row = {
                        "conversation_id": document["conversation_id"],
                        "session_revision": document["revision"],
                        **turn,
                    }
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary, destination / "turns.jsonl")
    finally:
        temporary.unlink(missing_ok=True)
    summary = {
        "schema_version": 2,
        "sessions": len(sessions),
        **counts,
        "latency_ms_p50": statistics.median(latencies) if latencies else None,
        "latency_ms_p95": (
            sorted(latencies)[min(len(latencies) - 1, int(len(latencies) * 0.95))]
            if latencies
            else None
        ),
        "retrieval_sources": sources,
        "measurement_note": "Grounded is the runtime verifier outcome, not independently judged accuracy. Token totals include observed usage only; missing usage calls are counted separately.",
    }
    write_private(
        destination / "summary.json",
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Private directory containing v2 session JSON files",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--conversation", help="Download only this opaque conversation ID"
    )
    parser.add_argument(
        "--gcp-project",
        help="Load owner credentials and worker version from this project's Secret Manager",
    )
    args = parser.parse_args()
    if args.download:
        if args.gcp_project:
            for variable, name in [
                ("ARCHIVE_OWNER_KEY", "ibola-archive-owner-key"),
                ("ARCHIVE_WORKER_VERSION", "ibola-archive-worker-version"),
            ]:
                result = subprocess.run(
                    [
                        "gcloud",
                        "secrets",
                        "versions",
                        "access",
                        "latest",
                        "--secret=" + name,
                        "--project=" + args.gcp_project,
                        "--billing-project=" + args.gcp_project,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                os.environ[variable] = result.stdout.strip()
        asyncio.run(download(args.input, conversation=args.conversation))
    summary = analyze(args.input, args.output)
    print(
        json.dumps(
            {
                key: summary[key]
                for key in ["sessions", "turns", "completed", "failed", "incomplete"]
            }
        )
    )


if __name__ == "__main__":
    main()
