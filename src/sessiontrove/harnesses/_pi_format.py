"""Reader for the Pi session format, which Pi, OMP, and OpenClaw share.

A Pi session is a ``.jsonl`` file. Its first record has the type ``session``.
OMP may write one ``title`` record before it. The records after the header
form a tree through ``id`` and ``parentId``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from sessiontrove.authors import build_user_record, classify_parts
from sessiontrove.harness import JsonObject
from sessiontrove.harnesses._blocks import extract_block_texts, list_content_blocks
from sessiontrove.harnesses._common import (
    build_context_items,
    format_preview,
    format_tool_definitions,
    iter_head_records,
    iter_json_lines,
    iter_sessions,
    list_files,
    non_empty_str,
    pick_latest_timestamp,
    read_last_timestamp,
    real_dir,
    safe_convert,
    unreadable_line_record,
)
from sessiontrove.records import (
    AssistantRecord,
    Author,
    CompactionRecord,
    ContextItem,
    CustomRecord,
    ImagePart,
    ModelChangeRecord,
    Part,
    Record,
    RecordHeader,
    Session,
    SessionContext,
    TextPart,
    ThinkingLevelRecord,
    ThinkingPart,
    ToolCallPart,
    ToolResultRecord,
    Transcript,
    UnknownPart,
    UnknownRecord,
)


def find_sessions(store_dir: Path) -> Iterator[Session]:
    """Yield every Pi-format session inside ``<store_dir>/sessions``."""
    return find_sessions_in_dir(real_dir(store_dir, "sessions"))


def find_sessions_in_dir(directory: Path | None) -> Iterator[Session]:
    """Yield every Pi-format session below ``directory``.

    A file without a session header and the task session of a spawned subagent
    are left out.
    """
    return iter_sessions(list_files(directory), _summarize)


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
                last_id = entry.header.id
                continue
            if _read_header_record(record, header):
                continue
            fallback = RecordHeader(id=f"line-{number}", parent_id=last_id)
            for entry in safe_convert(
                lambda r=record, n=number, p=last_id: _convert_record(r, n, p),
                fallback,
                record,
            ):
                records.append(entry)
                last_id = entry.header.id
    return Transcript(
        agent=agent,
        records=tuple(records),
        session_id=header.session_id,
        title=header.title,
        started=header.started,
        cwd=header.cwd,
    )


def read_context(path: Path) -> SessionContext:
    """Return the system prompts and other texts added by the harness."""
    items: list[ContextItem] = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for _, _, record in iter_json_lines(handle):
            if record is not None:
                timestamp = non_empty_str(record.get("timestamp"))
                items += build_context_items(_read_context_texts(record), timestamp)
    return SessionContext(tuple(items))


def _read_context_texts(record: JsonObject) -> list[tuple[str, str]]:
    """Return ``(name, text)`` for each text that ``record`` adds to the context."""
    kind = record.get("type")
    if kind == "custom_message":
        name = f"custom message: {record.get('customType')}"
        return [(name, text) for text in extract_block_texts(record.get("content"))]
    message = record.get("message")
    if kind != "message" or not isinstance(message, dict):
        return []
    role = message.get("role")
    if role not in ("system", "developer", "custom"):
        return []
    tools = format_tool_definitions(message.get("toolsAdded"))
    sections = message.get("sections")
    named: list[tuple[str, str]] = []
    if role == "system" and isinstance(sections, dict):
        named = [
            (f"system prompt: {name}", text)
            for name, text in sections.items()
            if isinstance(text, str) and text.strip()
        ]
    texts = extract_block_texts(message.get("content"))
    if _covers_content([text for _, text in named], texts):
        return named + tools
    name = "system prompt" if role == "system" else f"{role} message"
    return named + [(name, text) for text in texts] + tools


def _covers_content(sections: Iterable[str], texts: Iterable[str]) -> bool:
    """Return whether ``sections`` hold everything that is in ``texts``."""
    rest = "\n".join(texts)
    for section in sorted(sections, key=len, reverse=True):
        rest = rest.replace(section.strip(), "")
    return not rest.strip()


@dataclass(slots=True)
class _Header:
    """Session-level metadata gathered while reading a Pi-format file."""

    session_id: str | None = None
    title: str | None = None
    started: str | None = None
    cwd: str | None = None


def _summarize(path: Path) -> Session | None:
    """Return the session row of one file, or None when it is not a session."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        header, title = _read_header(handle)
        if header is None:
            return None
        preview_info = _read_preview(handle)
    if preview_info is None:
        return None
    preview, author, sender = preview_info
    started = non_empty_str(header.get("timestamp"))
    return Session(
        path=path,
        name=path.stem,
        session_id=non_empty_str(header.get("id")),
        cwd=non_empty_str(header.get("cwd")),
        started=started,
        # A new fork holds only copied records, which are older than the fork.
        updated=pick_latest_timestamp(started, read_last_timestamp(path)),
        author=author,
        sender=sender,
        title=title,
        preview=preview,
        parent_session=_extract_parent_session(header.get("parentSession")),
    )


def _extract_parent_session(value: Any) -> str | None:
    """Return the parent session id or file stem without any directory path."""
    raw = non_empty_str(value)
    if raw is None:
        return None
    base = raw.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    stem = base.removesuffix(".jsonl") if base.endswith(".jsonl") else base
    return stem or None


def _read_header(handle: TextIO) -> tuple[JsonObject | None, str | None]:
    """Return the session header and title, allowing a ``title`` record before it."""
    title = None
    for record in iter_head_records(handle, 4):
        if record is None:
            return None, None
        if not isinstance(record, dict):
            return {}, title
        if record.get("type") == "title":
            title = non_empty_str(record.get("title")) or title
            continue
        if record.get("type") == "session":
            return record, non_empty_str(record.get("title")) or title
        return None, None
    return None, None


def _read_preview(handle: TextIO) -> tuple[str, Author | None, str | None] | None:
    """Return ``(preview, author, sender)`` from the first non-system user turns."""
    author: Author | None = None
    sender: str | None = None
    preview = ""
    for record in iter_head_records(handle):
        if not isinstance(record, dict):
            continue
        if record.get("type") == "session_init":
            return None
        if record.get("type") != "message":
            continue
        message = record.get("message")
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        parts = tuple(
            _convert_part(part) for part in list_content_blocks(message.get("content"))
        )
        msg_author, msg_sender = classify_parts(parts)
        if msg_author == "system":
            continue
        if author is None:
            author, sender = msg_author, msg_sender
        if not preview:
            texts = [p.text for p in parts if isinstance(p, TextPart) and p.text]
            preview = format_preview(" ".join(texts))
        if author is not None and preview:
            break
    return preview, author, sender


def _read_header_record(record: JsonObject, header: _Header) -> bool:
    """Copy title and session data into ``header`` and return whether to skip it.

    A ``title_change`` record updates the title and is also kept as a record.
    """
    kind = record.get("type")
    if kind == "title":
        header.title = non_empty_str(record.get("title")) or header.title
        return True
    if kind == "title_change" and (new_title := non_empty_str(record.get("title"))):
        header.title = new_title
    if kind == "session" and header.session_id is None:
        header.session_id = non_empty_str(record.get("id"))
        header.started = non_empty_str(record.get("timestamp"))
        header.cwd = non_empty_str(record.get("cwd"))
        if session_title := non_empty_str(record.get("title")):
            header.title = session_title
        return True
    return False


def _convert_record(record: JsonObject, number: int, last_id: str | None) -> Record:
    """Return the viewer record for one session record on line ``number``."""
    header = RecordHeader(
        id=str(record.get("id") or f"line-{number}"),
        parent_id=record.get("parentId", last_id),
        timestamp=record.get("timestamp"),
    )
    kind = record.get("type")
    if kind == "message":
        return _convert_message(record, header)
    if kind == "model_change":
        return ModelChangeRecord(
            header=header,
            provider=record.get("provider"),
            model=record.get("modelId") or record.get("model"),
        )
    if kind == "thinking_level_change":
        return ThinkingLevelRecord(header=header, level=record.get("thinkingLevel"))
    if kind == "title_change":
        return CustomRecord(header=header, custom_type="title", raw=record.get("title"))
    if kind == "custom_message":
        return CustomRecord(
            header=header,
            custom_type=record.get("customType") or "message",
            raw=record.get("content") or record.get("details"),
        )
    if kind == "session_init":
        return CustomRecord(
            header=header,
            custom_type="session_init",
            raw={"task": record.get("task"), "tools": record.get("tools")},
        )
    if kind == "compaction":
        return CompactionRecord(
            header=header,
            summary=record.get("summary"),
            tokens_before=record.get("tokensBefore"),
        )
    if kind == "custom":
        return CustomRecord(
            header=header, custom_type=record.get("customType"), raw=record.get("data")
        )
    return UnknownRecord(header=header, raw=record)


def _convert_message(record: JsonObject, header: RecordHeader) -> Record:
    """Return the record for a ``message`` entry."""
    message = record.get("message")
    if not isinstance(message, dict):
        return UnknownRecord(header=header, raw=record)
    role = message.get("role")
    parts = tuple(
        _convert_part(part) for part in list_content_blocks(message.get("content"))
    )
    if role == "user":
        return build_user_record(header, parts)
    if role == "assistant":
        return AssistantRecord(
            header=header,
            model=message.get("model"),
            cost=_read_cost(message),
            parts=parts,
        )
    if role == "toolResult":
        return ToolResultRecord(
            header=header,
            tool_name=message.get("toolName"),
            is_error=bool(message.get("isError")),
            parts=parts,
        )
    return UnknownRecord(header=header, raw=record)


def _read_cost(message: JsonObject) -> float | None:
    """Return the total cost of an assistant message, or None."""
    usage = message.get("usage")
    cost = usage.get("cost") if isinstance(usage, dict) else None
    total = cost.get("total") if isinstance(cost, dict) else None
    if isinstance(total, (int, float)) and not isinstance(total, bool):
        return total
    return None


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
