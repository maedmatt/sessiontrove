"""Reader for the Pi session format, which Pi, OMP, and OpenClaw share.

A Pi session is a ``.jsonl`` file. Its first record has the type ``session``.
OMP may write one ``title`` record before it. The records after the header
form a tree through ``id`` and ``parentId``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from sessiontrove.harness import JsonObject
from sessiontrove.harnesses._reading import (
    LINE_LIMIT,
    PREVIEW_RECORDS,
    format_preview,
    iter_json_lines,
    list_files,
    parse_json_line,
    real_dir,
    unreadable_line_record,
)
from sessiontrove.records import (
    AssistantRecord,
    CompactionRecord,
    CustomRecord,
    ImagePart,
    ModelChangeRecord,
    Part,
    Record,
    Session,
    TextPart,
    ThinkingLevelRecord,
    ThinkingPart,
    ToolCallPart,
    ToolResultRecord,
    Transcript,
    UnknownPart,
    UnknownRecord,
    UserRecord,
)


def find_sessions(store_dir: Path) -> Iterator[Session]:
    """Yield every Pi-format session inside ``<store_dir>/sessions``."""
    return find_sessions_in_dir(real_dir(store_dir, "sessions"))


def find_sessions_in_dir(directory: Path | None) -> Iterator[Session]:
    """Yield every Pi-format session below ``directory``.

    A file without a session header and the task session of a spawned subagent
    are left out.
    """
    for path in list_files(directory):
        session = _summarize(path)
        if session is not None:
            yield session


def parse_session(path: Path, agent: str) -> Transcript:
    """Return one Pi-format session file as a :class:`Transcript`."""
    header = _Header()
    records: list[Record] = []
    last_id: str | None = None
    with open(path, encoding="utf-8", errors="replace") as handle:
        for number, line, record in iter_json_lines(handle):
            if record is None:
                entry: Record = unreadable_line_record(number, line, last_id)
                records.append(entry)
                last_id = entry.id
                continue
            if _read_header_record(record, header):
                continue
            entry = _convert_record(record, number, last_id)
            records.append(entry)
            last_id = entry.id
    return Transcript(
        agent=agent,
        records=tuple(records),
        session_id=header.session_id,
        title=header.title,
        started=header.started,
        cwd=header.cwd,
        version=header.version,
    )


@dataclass(slots=True)
class _Header:
    """Session-level metadata gathered while reading a Pi-format file."""

    session_id: str | None = None
    title: str | None = None
    started: str | None = None
    cwd: str | None = None
    version: int | str | None = None


def _summarize(path: Path) -> Session | None:
    """Return the session row of one file, or None when it is not a session."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            header, title = _read_header(handle)
            if header is None:
                return None
            preview = _read_preview(handle)
        size = path.stat().st_size
    except OSError:
        return None
    if preview is None:
        return None
    return Session(
        path=path,
        name=path.stem,
        session_id=header.get("id"),
        cwd=header.get("cwd"),
        started=header.get("timestamp"),
        title=title,
        preview=preview,
        size=size,
    )


def _read_header(handle: TextIO) -> tuple[JsonObject | None, str | None]:
    """Return the session header and title, allowing a ``title`` record before it."""
    title = None
    for _ in range(4):
        record = parse_json_line(handle.readline(LINE_LIMIT))
        if record is None:
            return None, None
        if record.get("type") == "title":
            title = record.get("title") or title
            continue
        if record.get("type") == "session":
            return record, record.get("title") or title
        return None, None
    return None, None


def _read_preview(handle: TextIO) -> str | None:
    """Return the first user text, or None for the task session of a subagent."""
    for _ in range(PREVIEW_RECORDS):
        line = handle.readline(LINE_LIMIT)
        if not line:
            break
        record = parse_json_line(line)
        if record is None:
            continue
        if record.get("type") == "session_init":
            return None
        if record.get("type") != "message":
            continue
        message = record.get("message")
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        texts = [
            part["text"]
            for part in _list_parts(message.get("content"))
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        preview = format_preview(" ".join(filter(None, texts)))
        if preview:
            return preview
    return ""


def _read_header_record(record: JsonObject, header: _Header) -> bool:
    """Copy title and session data into ``header`` and return whether to skip it.

    A ``title_change`` record updates the title and is also kept as a record.
    """
    kind = record.get("type")
    if kind == "title":
        header.title = record.get("title") or header.title
        return True
    if kind == "title_change" and record.get("title"):
        header.title = record["title"]
    if kind == "session" and header.session_id is None:
        header.session_id = record.get("id")
        header.started = record.get("timestamp")
        header.cwd = record.get("cwd")
        header.version = record.get("version")
        if record.get("title"):
            header.title = record["title"]
        return True
    return False


def _convert_record(record: JsonObject, number: int, last_id: str | None) -> Record:
    """Return the viewer record for one session record on line ``number``."""
    record_id = str(record.get("id") or f"line-{number}")
    parent_id = record.get("parentId", last_id)
    timestamp = record.get("timestamp")
    kind = record.get("type")
    if kind == "message":
        return _convert_message(record, record_id, parent_id, timestamp)
    if kind == "model_change":
        return ModelChangeRecord(
            id=record_id,
            parent_id=parent_id,
            timestamp=timestamp,
            provider=record.get("provider"),
            model=record.get("modelId") or record.get("model"),
        )
    if kind == "thinking_level_change":
        return ThinkingLevelRecord(
            id=record_id,
            parent_id=parent_id,
            timestamp=timestamp,
            level=record.get("thinkingLevel"),
        )
    if kind == "title_change":
        return CustomRecord(
            id=record_id,
            parent_id=parent_id,
            timestamp=timestamp,
            custom_type="title",
            raw=record.get("title"),
        )
    if kind == "custom_message":
        return CustomRecord(
            id=record_id,
            parent_id=parent_id,
            timestamp=timestamp,
            custom_type=record.get("customType") or "message",
            raw=record.get("content") or record.get("details"),
        )
    if kind == "session_init":
        return CustomRecord(
            id=record_id,
            parent_id=parent_id,
            timestamp=timestamp,
            custom_type="session_init",
            raw={"task": record.get("task"), "tools": record.get("tools")},
        )
    if kind == "compaction":
        return CompactionRecord(
            id=record_id,
            parent_id=parent_id,
            timestamp=timestamp,
            summary=record.get("summary"),
            tokens_before=record.get("tokensBefore"),
        )
    if kind == "custom":
        return CustomRecord(
            id=record_id,
            parent_id=parent_id,
            timestamp=timestamp,
            custom_type=record.get("customType"),
            raw=record.get("data"),
        )
    return UnknownRecord(
        id=record_id, parent_id=parent_id, timestamp=timestamp, raw=record
    )


def _convert_message(
    record: JsonObject,
    record_id: str,
    parent_id: str | None,
    timestamp: str | None,
) -> Record:
    """Return the record for a ``message`` entry."""
    message = record.get("message")
    if not isinstance(message, dict):
        return UnknownRecord(
            id=record_id, parent_id=parent_id, timestamp=timestamp, raw=record
        )
    role = message.get("role")
    parts = tuple(_convert_part(part) for part in _list_parts(message.get("content")))
    if role == "user":
        return UserRecord(
            id=record_id, parent_id=parent_id, timestamp=timestamp, parts=parts
        )
    if role == "assistant":
        usage = message.get("usage")
        return AssistantRecord(
            id=record_id,
            parent_id=parent_id,
            timestamp=timestamp,
            model=message.get("model"),
            stop_reason=message.get("stopReason"),
            usage=usage if isinstance(usage, dict) else None,
            parts=parts,
        )
    if role == "toolResult":
        return ToolResultRecord(
            id=record_id,
            parent_id=parent_id,
            timestamp=timestamp,
            tool_name=message.get("toolName"),
            is_error=bool(message.get("isError")),
            parts=parts,
        )
    return UnknownRecord(
        id=record_id, parent_id=parent_id, timestamp=timestamp, raw=record
    )


def _list_parts(content: Any) -> list[Any]:
    """Return message content as a list of parts. A string becomes one text part."""
    if isinstance(content, list):
        return content
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return []


def _convert_part(part: Any) -> Part:
    """Return the viewer part for one content part of a message."""
    if not isinstance(part, dict):
        return UnknownPart(raw=part)
    kind = part.get("type")
    if kind == "text":
        return TextPart(text=part.get("text"))
    if kind == "thinking":
        return ThinkingPart(text=part.get("thinking"))
    if kind == "toolCall":
        return ToolCallPart(name=part.get("name"), arguments=part.get("arguments"))
    if kind == "image":
        return ImagePart(mime_type=part.get("mimeType"), data=part.get("data"))
    return UnknownPart(raw=part)
