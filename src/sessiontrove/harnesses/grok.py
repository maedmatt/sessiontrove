"""Grok harness.

Grok writes sessions in two layouts. The agent host stores transcripts under
``agent-host/projects/<project>/agent-transcripts/<id>/<id>.jsonl`` with
session metadata in ``agent-host/sessions/<id>/meta.json``. Earlier releases
wrote ``sessions/<directory>/<id>/chat_history.jsonl`` alongside
``summary.json``. When a session appears in both stores, the viewer lists the
agent-host transcript once.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sessiontrove.harness import Harness, Host, JsonObject, Source
from sessiontrove.harnesses._common import (
    LINE_LIMIT,
    PREVIEW_RECORDS,
    TEMPORARY_PATTERNS,
    format_preview,
    iter_json_lines,
    list_subdirs,
    parse_json_line,
    read_json_file,
    real_dir,
    unreadable_line_record,
)
from sessiontrove.records import (
    AssistantRecord,
    CustomRecord,
    ImagePart,
    Part,
    Record,
    RecordHeader,
    Session,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultRecord,
    Transcript,
    UnknownPart,
    UnknownRecord,
    UserRecord,
)

# Exclude lock and temporary files plus the rebuildable search index database.
_SESSION_EXCLUDES = (
    *TEMPORARY_PATTERNS,
    "session_search.sqlite",
    "session_search.sqlite-*",
)
_USER_QUERY_RE = re.compile(r"<user_query>(.*?)</user_query>", re.DOTALL)


class Grok(Harness):
    """Sessions, agent-host databases, transcripts, and tool outputs of Grok."""

    name = "grok"

    def sources(self, host: Host) -> Sequence[Source]:
        grok_dir = host.resolve_directory("GROK_HOME", host.home / ".grok")
        return (
            Source(
                path=grok_dir / "sessions",
                target=Path("sessions"),
                exclude_patterns=_SESSION_EXCLUDES,
            ),
            Source(
                path=grok_dir / "agent-host/sessions",
                target=Path("agent-host/sessions"),
                patterns=("*/session.sqlite",),
                kind="sqlite",
            ),
            Source(
                path=grok_dir / "agent-host/sessions",
                target=Path("agent-host/sessions"),
                patterns=("*/meta.json",),
            ),
            Source(
                path=grok_dir / "agent-host/projects",
                target=Path("agent-host/projects"),
                patterns=("*/agent-transcripts/*",),
                exclude_patterns=TEMPORARY_PATTERNS,
            ),
            Source(
                path=grok_dir / "projects",
                target=Path("projects"),
                patterns=("*/agent-tools/*",),
                exclude_patterns=TEMPORARY_PATTERNS,
            ),
        )

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        seen_ids: set[str] = set()
        for session_id, path in _list_agent_host_files(store_dir):
            meta = _read_agent_host_meta(store_dir, session_id)
            session = _summarize(path, session_id, meta)
            if session is None:
                continue
            key_id = session.session_id or session_id
            if key_id not in seen_ids:
                seen_ids.add(key_id)
                yield session
        for session_id, path in _list_legacy_files(store_dir):
            meta = _read_legacy_meta(path.parent / "summary.json")
            session = _summarize(path, session_id, meta)
            if session is None:
                continue
            key_id = session.session_id or session_id
            if key_id not in seen_ids:
                seen_ids.add(key_id)
                yield session

    def parse(self, session: Session) -> Transcript:
        meta = _meta_for_session(session)
        records: list[Record] = []
        tool_names: dict[Any, Any] = {}
        last_id: str | None = None
        with open(session.path, encoding="utf-8", errors="replace") as handle:
            for number, line, record in iter_json_lines(handle):
                if record is None:
                    entry: Record = unreadable_line_record(number, line, last_id)
                else:
                    header = RecordHeader(
                        id=f"line-{number}",
                        parent_id=last_id,
                        timestamp=_as_str(record.get("timestamp")),
                    )
                    entry = _convert_record(record, tool_names, meta.model, header)
                records.append(entry)
                last_id = entry.header.id
        return Transcript(
            agent=self.name,
            records=tuple(records),
            session_id=meta.session_id
            or session.session_id
            or session.path.parent.name,
            title=meta.title or session.title,
            started=meta.started or session.started,
            updated=meta.updated,
            cwd=meta.cwd or session.cwd,
            version=meta.version,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _SessionMeta:
    """Session-level metadata loaded from ``meta.json`` or ``summary.json``."""

    session_id: str | None = None
    title: str | None = None
    started: str | None = None
    updated: str | None = None
    cwd: str | None = None
    model: str | None = None
    version: int | str | None = None


def _list_agent_host_files(store_dir: Path) -> list[tuple[str, Path]]:
    """Return ``(session_id, transcript_path)`` pairs from ``agent-host``."""
    projects = real_dir(store_dir, "agent-host", "projects")
    files: list[tuple[str, Path]] = []
    for project in list_subdirs(projects):
        transcripts = real_dir(project, "agent-transcripts")
        for session_dir in list_subdirs(transcripts):
            path = session_dir / f"{session_dir.name}.jsonl"
            if not path.is_symlink() and path.is_file():
                files.append((session_dir.name, path))
    return files


def _list_legacy_files(store_dir: Path) -> list[tuple[str, Path]]:
    """Return ``(session_id, chat_history_path)`` pairs from ``sessions``."""
    sessions = real_dir(store_dir, "sessions")
    files: list[tuple[str, Path]] = []
    for directory in list_subdirs(sessions):
        for session_dir in list_subdirs(directory):
            path = session_dir / "chat_history.jsonl"
            if not path.is_symlink() and path.is_file():
                files.append((session_dir.name, path))
    return files


def _summarize(path: Path, session_id: str, meta: _SessionMeta) -> Session | None:
    """Return the session row of one transcript file, or None when empty."""
    has_record = False
    preview = ""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for _ in range(PREVIEW_RECORDS):
                line = handle.readline(LINE_LIMIT)
                if not line:
                    break
                record = parse_json_line(line)
                if record is None:
                    continue
                has_record = True
                if not preview:
                    preview = _read_preview(record)
                    if preview:
                        break
        size = path.stat().st_size
    except OSError:
        return None
    if not has_record:
        return None
    return Session(
        path=path,
        name=session_id,
        session_id=meta.session_id or session_id,
        title=meta.title,
        preview=preview,
        started=meta.started,
        cwd=meta.cwd,
        size=size,
    )


def _read_preview(record: JsonObject) -> str:
    """Return the first typed user text from ``record``, or ``""``."""
    if record.get("role") == "user" and isinstance(record.get("message"), dict):
        content = record["message"].get("content")
    elif record.get("type") == "user" and not record.get("synthetic_reason"):
        content = record.get("content")
    else:
        return ""
    for text in _extract_texts(content):
        match = _USER_QUERY_RE.search(text)
        if match:
            preview = format_preview(match.group(1))
            if preview:
                return preview
            continue
        preview = format_preview(text)
        if preview and not preview.startswith("<"):
            return preview
    return ""


def _extract_texts(content: Any) -> list[str]:
    """Return text strings carried by a message ``content`` field."""
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
    return []


def _read_agent_host_meta(store_dir: Path, session_id: str) -> _SessionMeta:
    """Read session metadata from ``agent-host/sessions/<id>/meta.json``."""
    session_dir = real_dir(store_dir, "agent-host", "sessions", session_id)
    if session_dir is None:
        return _SessionMeta()
    data = read_json_file(session_dir / "meta.json")
    if not isinstance(data, dict):
        return _SessionMeta()
    workspaces = data.get("workspacePaths")
    cwd = None
    if isinstance(workspaces, list):
        cwd = next(
            (item for item in workspaces if isinstance(item, str) and item), None
        )
    return _SessionMeta(
        session_id=_as_str(data.get("sessionId")),
        title=_as_str(data.get("title")),
        started=_ms_to_iso(data.get("createdAtMs")),
        updated=_ms_to_iso(data.get("updatedAtMs")),
        cwd=cwd,
        version=_as_version(data.get("schemaVersion")),
    )


def _read_legacy_meta(path: Path) -> _SessionMeta:
    """Read session metadata from a legacy ``summary.json`` file."""
    data = read_json_file(path)
    if not isinstance(data, dict):
        return _SessionMeta()
    info = data.get("info")
    info_dict = info if isinstance(info, dict) else {}
    return _SessionMeta(
        session_id=_as_str(info_dict.get("id")),
        title=_as_str(data.get("session_summary")),
        started=_as_str(data.get("created_at")),
        updated=_as_str(data.get("updated_at")),
        cwd=_as_str(info_dict.get("cwd")),
        model=_as_str(data.get("current_model_id")),
        version=_as_version(data.get("chat_format_version")),
    )


def _meta_for_session(session: Session) -> _SessionMeta:
    """Load sidecar metadata for ``session.path`` when present on disk."""
    path = session.path
    if path.name == "chat_history.jsonl":
        return _read_legacy_meta(path.parent / "summary.json")
    if len(path.parents) > 5 and path.parents[4].name == "agent-host":
        return _read_agent_host_meta(path.parents[5], path.parent.name)
    return _SessionMeta()


def _convert_record(
    record: JsonObject,
    tool_names: dict[Any, Any],
    default_model: str | None,
    header: RecordHeader,
) -> Record:
    """Return the typed record for one Grok transcript line."""
    message = record.get("message")
    if "role" in record and isinstance(message, dict):
        return _convert_message(
            record.get("role"), message, tool_names, default_model, header, record
        )
    kind = record.get("type")
    if kind == "system":
        return CustomRecord(
            header=header, custom_type="system", raw=record.get("content")
        )
    if kind == "user" and record.get("synthetic_reason"):
        return CustomRecord(
            header=header,
            custom_type=str(record["synthetic_reason"]),
            raw=record.get("content"),
        )
    if kind in ("user", "assistant"):
        return _convert_message(kind, record, tool_names, default_model, header, record)
    if kind in ("tool", "tool_result"):
        return _convert_tool_result_record(record, tool_names, header)
    return UnknownRecord(header=header, raw=record)


def _convert_message(
    role: Any,
    message: JsonObject,
    tool_names: dict[Any, Any],
    default_model: str | None,
    header: RecordHeader,
    raw_record: JsonObject,
) -> Record:
    """Return a user, assistant, or tool result record for a message object."""
    blocks = _content_blocks(message.get("content"))
    if role == "assistant":
        parts = _assistant_parts(message, blocks, tool_names)
        usage = message.get("usage")
        return AssistantRecord(
            header=header,
            parts=tuple(parts),
            model=_as_str(message.get("model")) or default_model,
            stop_reason=_as_str(message.get("stop_reason")),
            usage=usage if isinstance(usage, dict) else None,
        )
    if role == "user":
        return _convert_user_blocks(blocks, tool_names, header)
    return UnknownRecord(header=header, raw=raw_record)


def _assistant_parts(
    message: JsonObject, blocks: list[Any], tool_names: dict[Any, Any]
) -> list[Part]:
    """Build parts for an assistant message and record tool call names by id."""
    parts: list[Part] = []
    reasoning = message.get("thinking") or message.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        parts.append(ThinkingPart(text=reasoning))
    for block in blocks:
        if isinstance(block, dict) and block.get("type") in ("tool_use", "tool_call"):
            tool_names[block.get("id")] = block.get("name")
        parts.append(_convert_part(block))
    calls = message.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            parts.append(_convert_tool_call(call, tool_names))
    return parts


def _convert_user_blocks(
    blocks: list[Any], tool_names: dict[Any, Any], header: RecordHeader
) -> Record:
    """Return a user record or a tool result record for user content blocks."""
    results = [
        block
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    if not results:
        return UserRecord(
            header=header, parts=tuple(_convert_part(block) for block in blocks)
        )
    parts: list[Part] = []
    for block in blocks:
        if block in results:
            parts.extend(_convert_result(block))
        else:
            parts.append(_convert_part(block))
    return ToolResultRecord(
        header=header,
        tool_name=tool_names.get(results[0].get("tool_use_id")),
        is_error=any(block.get("is_error") for block in results),
        parts=tuple(parts),
    )


def _convert_tool_result_record(
    record: JsonObject, tool_names: dict[Any, Any], header: RecordHeader
) -> ToolResultRecord:
    """Return a tool result record for a top-level tool output entry."""
    call_id = record.get("tool_call_id") or record.get("tool_use_id")
    tool_name = (
        _as_str(record.get("tool_name"))
        or _as_str(record.get("name"))
        or tool_names.get(call_id)
    )
    return ToolResultRecord(
        header=header,
        tool_name=tool_name,
        is_error=bool(record.get("is_error") or record.get("error")),
        parts=tuple(_convert_result(record)),
    )


def _convert_tool_call(call: Any, tool_names: dict[Any, Any]) -> Part:
    """Return a tool call part for an entry in an OpenAI-style ``tool_calls`` list."""
    if not isinstance(call, dict):
        return UnknownPart(raw=call)
    function = call.get("function")
    if isinstance(function, dict):
        name = _as_str(function.get("name"))
        arguments = function.get("arguments")
    else:
        name = _as_str(call.get("name"))
        arguments = call.get("arguments") or call.get("input")
    if call.get("id") and name:
        tool_names[call["id"]] = name
    return ToolCallPart(name=name, arguments=arguments)


def _convert_result(block: JsonObject) -> list[Part]:
    """Return the viewer parts for the content of a tool result."""
    content = block.get("content")
    if isinstance(content, str):
        return [TextPart(text=content)]
    if isinstance(content, list):
        return [_convert_part(inner) for inner in content]
    return []


def _convert_part(block: Any) -> Part:
    """Return the viewer part for one content block of a message."""
    if not isinstance(block, dict):
        return UnknownPart(raw=block)
    kind = block.get("type")
    if kind == "text":
        return TextPart(text=block.get("text"))
    if kind in ("thinking", "reasoning"):
        text = block.get("thinking") if "thinking" in block else block.get("text")
        return ThinkingPart(text=text)
    if kind == "tool_use":
        return ToolCallPart(name=block.get("name"), arguments=block.get("input"))
    if kind == "tool_call":
        return ToolCallPart(name=block.get("name"), arguments=block.get("arguments"))
    if kind == "image":
        source = block.get("source")
        if isinstance(source, dict) and source.get("type") == "base64":
            return ImagePart(
                mime_type=source.get("media_type"), data=source.get("data")
            )
    return UnknownPart(raw=block)


def _content_blocks(content: Any) -> list[Any]:
    """Normalize a string or list ``content`` field into a list of blocks."""
    if isinstance(content, list):
        return content
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return []


def _ms_to_iso(value: Any) -> str | None:
    """Convert an epoch millisecond timestamp to an ISO 8601 UTC string."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        return datetime.fromtimestamp(value / 1000, UTC).isoformat()
    except OverflowError, OSError, ValueError:
        return None


def _as_str(value: Any) -> str | None:
    """Return ``value`` when it is a non-empty string, else None."""
    return value if isinstance(value, str) and value else None


def _as_version(value: Any) -> int | str | None:
    """Return ``value`` when it is an int or non-empty string, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return value if isinstance(value, str) and value else None


HARNESS = Grok()
