#!/usr/bin/env python
"""Reconstruct private conversation JSONL from downloaded archive records."""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.chat_archive import (  # noqa: E402
    MAX_TURN_BYTES,
    ArchiveRecordError,
    ArchiveTurn,
    group_archive_turns,
)

MAX_INPUT_BYTES = 16_000_000
MAX_TURNS = 1_000
MAX_ENTRIES = 5_000


def _record_files(source: Path) -> list[Path]:
    """Include downloaded conversation prefixes without unbounded traversal."""
    if not source.is_dir():
        return [source]
    pending = [source]
    files = []
    examined = 0
    while pending:
        directory = pending.pop()
        if directory.is_symlink():
            raise ArchiveRecordError("symlink_input")
        with os.scandir(directory) as entries:
            for entry in entries:
                examined += 1
                if examined > MAX_ENTRIES:
                    raise ArchiveRecordError("too_many_directory_entries")
                if entry.is_symlink():
                    raise ArchiveRecordError("symlink_input")
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False) and entry.name.endswith(
                    ".json"
                ):
                    files.append(Path(entry.path))
                    if len(files) > MAX_TURNS:
                        raise ArchiveRecordError("invalid_input_count")
    return sorted(files)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ArchiveRecordError("duplicate_json_key")
        result[key] = value
    return result


def read_archive_records(source: Path) -> list[ArchiveTurn]:
    """Read only explicit bounded JSON inputs, without following file symlinks."""
    if source.is_symlink():
        raise ArchiveRecordError("symlink_input")
    files = _record_files(source)
    if not files or len(files) > MAX_TURNS:
        raise ArchiveRecordError("invalid_input_count")
    records = []
    total_bytes = 0
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise ArchiveRecordError("invalid_input_file")
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            size = before.st_size
            total_bytes += size
            if (
                not stat.S_ISREG(before.st_mode)
                or size > MAX_INPUT_BYTES
                or total_bytes > MAX_INPUT_BYTES
            ):
                raise ArchiveRecordError("invalid_file_or_input_too_large")
            raw = stream.read(MAX_INPUT_BYTES + 1)
            after = os.fstat(stream.fileno())
        if (
            (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
            or len(raw) != size
            or len(raw) > MAX_INPUT_BYTES
        ):
            raise ArchiveRecordError("input_changed_or_too_large")
        value = json.loads(raw, object_pairs_hook=_unique_object)
        if type(value) is not dict:
            raise ArchiveRecordError("invalid_json_root")
        conversation = None
        is_conversation = "turns" in value
        if is_conversation:
            if (
                set(value) != {"schema_version", "conversation_id", "turns"}
                or type(value["schema_version"]) is not int
                or value["schema_version"] != 1
                or type(value["turns"]) is not list
                or not value["turns"]
            ):
                raise ArchiveRecordError("invalid_conversation_document")
            conversation = value["conversation_id"]
            if type(conversation) is not str or not re.fullmatch(
                r"[a-f0-9]{64}", conversation
            ):
                raise ArchiveRecordError("invalid_conversation_identity")
            rows = value["turns"]
        else:
            rows = [value]
        if len(records) + len(rows) > MAX_TURNS:
            raise ArchiveRecordError("too_many_turns")
        for row in rows:
            data = json.dumps(row, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if len(data) > MAX_TURN_BYTES:
                raise ArchiveRecordError("record_too_large")
            record = ArchiveTurn.model_validate_json(data)
            record.to_bytes()
            if is_conversation and record.conversation_id != conversation:
                raise ArchiveRecordError("conversation_identity_mismatch")
            records.append(record)
    return records


def export_archives(source: Path, destination: Path) -> dict[str, int]:
    """Write a new owner-only file after validation; never replace an export."""
    records = read_archive_records(source)
    conversations = group_archive_turns(records)
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        for conversation in conversations:
            stream.write(
                json.dumps(
                    conversation, ensure_ascii=False, sort_keys=True, allow_nan=False
                )
                + "\n"
            )
    return {
        "conversations": len(conversations),
        "turns": sum(len(c["turns"]) for c in conversations),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = export_archives(args.input, args.output)
    except Exception:
        # Validation exceptions can contain rejected chat content via errors().
        # Never echo those errors or the input bytes to a terminal or log.
        print(
            "Archive export failed; inputs must be valid and output must be new.",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
