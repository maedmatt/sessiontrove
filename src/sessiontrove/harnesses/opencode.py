"""OpenCode harness.

OpenCode stores its current sessions in ``opencode.db`` (tables ``session``,
``message``, and ``part`` with JSON in ``data``) and kept older sessions as
JSON files under ``storage``. Both live under ``$XDG_DATA_HOME/opencode``
(default ``~/.local/share/opencode``). ``opencode.db`` also contains
``account`` and ``credential`` tables.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sessiontrove.harness import Harness, Host, JsonObject, Source
from sessiontrove.harnesses._common import (
    PREVIEW_RECORDS,
    format_preview,
    list_files,
    list_subdirs,
    parse_json_line,
    read_json_file,
    real_dir,
)
from sessiontrove.records import (
    AssistantRecord,
    AttachmentPart,
    CompactionRecord,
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

# Bookkeeping part types for step boundaries and workspace snapshots.
_SKIPPED_PART_TYPES = frozenset({"step-start", "step-finish", "patch", "snapshot"})

type _RawPart = tuple[str, Any]
type _RawMessage = tuple[str, int | float | None, Any, list[_RawPart]]


class OpenCode(Harness):
    """SQLite database and legacy JSON storage of OpenCode."""

    name = "opencode"

    def sources(self, host: Host) -> Sequence[Source]:
        data_home = host.resolve_directory("XDG_DATA_HOME", host.home / ".local/share")
        data_dir = data_home / "opencode"
        return (
            Source(
                path=data_dir / "opencode.db",
                target=Path("opencode.db"),
                kind="sqlite",
            ),
            Source(
                path=data_dir / "storage",
                target=Path("storage"),
                patterns=("*.json",),
            ),
        )

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        db_sessions, seen_ids = _find_database_sessions(store_dir / "opencode.db")
        yield from db_sessions
        storage_dir = real_dir(store_dir, "storage")
        if storage_dir is None:
            return
        for path in _list_storage_files(storage_dir):
            session = _summarize_storage(path, storage_dir, seen_ids)
            if session is not None:
                yield session

    def parse(self, session: Session) -> Transcript:
        if session.path.is_symlink() or not session.path.is_file():
            raise OSError(f"cannot read {session.path}")
        if session.key:
            return _parse_database_session(self.name, session.path, session.key)
        return _parse_storage_session(self.name, session.path)


def _open_database(path: Path) -> sqlite3.Connection:
    """Open ``path`` read-only without creating ``-wal`` or ``-shm`` files."""
    uri = f"{Path(os.path.abspath(path)).as_uri()}?mode=ro&immutable=1"
    return sqlite3.connect(uri, uri=True)


def _find_database_sessions(db_path: Path) -> tuple[list[Session], set[str]]:
    """Return top-level sessions from ``opencode.db`` and every session id seen."""
    if db_path.is_symlink() or not db_path.is_file():
        return [], set()
    try:
        with closing(_open_database(db_path)) as connection:
            rows = connection.execute(
                "SELECT id, parent_id, directory, title, time_created FROM session"
            ).fetchall()
            previews = _read_database_previews(connection)
            sizes = _read_database_sizes(connection)
    except OSError, sqlite3.Error:
        return [], set()

    seen_ids: set[str] = set()
    sessions: list[Session] = []
    for session_id, parent_id, directory, title, time_created in rows:
        if not isinstance(session_id, str) or not session_id:
            continue
        seen_ids.add(session_id)
        if parent_id:
            continue
        sessions.append(
            Session(
                path=db_path,
                key=session_id,
                name=session_id,
                session_id=session_id,
                title=title or None,
                preview=previews.get(session_id, ""),
                started=_to_timestamp_ms(time_created),
                cwd=directory or None,
                size=sizes.get(session_id),
            )
        )
    return sessions, seen_ids


def _read_database_previews(connection: sqlite3.Connection) -> dict[str, str]:
    """Return the first typed user text of each session in ``opencode.db``."""
    rows = connection.execute(
        "SELECT p.session_id, p.data "
        "FROM part p JOIN message m ON m.id = p.message_id "
        "WHERE json_valid(m.data) AND json_extract(m.data, '$.role') = 'user' "
        "AND json_valid(p.data) AND json_extract(p.data, '$.type') = 'text' "
        "ORDER BY m.time_created, m.id, p.time_created, p.id"
    ).fetchall()
    previews: dict[str, str] = {}
    for session_id, raw_part in rows:
        if not isinstance(session_id, str) or session_id in previews:
            continue
        preview = _extract_preview(parse_json_line(raw_part) if raw_part else None)
        if preview:
            previews[session_id] = preview
    return previews


def _read_database_sizes(connection: sqlite3.Connection) -> dict[str, int]:
    """Return the stored JSON byte count of messages and parts per session."""
    rows = connection.execute(
        "SELECT session_id, SUM(LENGTH(CAST(data AS BLOB))) FROM ("
        "SELECT session_id, data FROM message "
        "UNION ALL SELECT session_id, data FROM part"
        ") GROUP BY session_id"
    ).fetchall()
    return {
        session_id: int(total)
        for session_id, total in rows
        if isinstance(session_id, str) and isinstance(total, (int, float))
    }


def _list_storage_files(storage_dir: Path) -> list[Path]:
    """Return legacy session JSON files below ``storage/session/<project>/``."""
    sessions_dir = real_dir(storage_dir, "session")
    files: list[Path] = []
    for project in list_subdirs(sessions_dir):
        files.extend(list_files(project, suffixes=(".json",), recursive=False))
    return files


def _summarize_storage(
    path: Path, storage_dir: Path, seen_ids: set[str]
) -> Session | None:
    """Return the session row of one legacy JSON file, or None to skip it."""
    record = read_json_file(path)
    if not isinstance(record, dict):
        return None
    session_id = record.get("id")
    if not isinstance(session_id, str) or not session_id or session_id in seen_ids:
        return None
    seen_ids.add(session_id)
    if record.get("parentID"):
        return None
    try:
        size = path.stat().st_size
    except OSError:
        return None
    time_info = record.get("time")
    created = time_info.get("created") if isinstance(time_info, dict) else None
    return Session(
        path=path,
        name=session_id,
        session_id=session_id,
        title=record.get("title") or None,
        preview=_read_storage_preview(storage_dir, session_id),
        started=_to_timestamp_ms(created),
        cwd=record.get("directory") or None,
        size=size,
    )


def _read_storage_preview(storage_dir: Path, session_id: str) -> str:
    """Return the first typed user text from legacy ``storage`` files, or ``""``."""
    message_dir = real_dir(storage_dir, "message", session_id)
    for message_path in list_files(message_dir, suffixes=(".json",), recursive=False)[
        :PREVIEW_RECORDS
    ]:
        message = read_json_file(message_path)
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        message_id = message.get("id")
        if not isinstance(message_id, str):
            continue
        part_dir = real_dir(storage_dir, "part", message_id)
        for part_path in list_files(part_dir, suffixes=(".json",), recursive=False):
            preview = _extract_preview(read_json_file(part_path))
            if preview:
                return preview
    return ""


def _extract_preview(part: Any) -> str:
    """Return formatted preview text from a non-synthetic text part, or ``""``."""
    if not isinstance(part, dict) or part.get("type") != "text":
        return ""
    if part.get("synthetic") is True:
        return ""
    text = part.get("text")
    return format_preview(text) if isinstance(text, str) else ""


def _parse_database_session(agent: str, db_path: Path, session_id: str) -> Transcript:
    """Parse one session, its messages, and its parts from ``opencode.db``."""
    try:
        with closing(_open_database(db_path)) as connection:
            row = connection.execute(
                "SELECT id, directory, title, version, time_created, time_updated "
                "FROM session WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise OSError(f"session {session_id} not found in {db_path}")
            message_rows = connection.execute(
                "SELECT id, time_created, data FROM message "
                "WHERE session_id = ? ORDER BY time_created, id",
                (session_id,),
            ).fetchall()
            part_rows = connection.execute(
                "SELECT id, message_id, data FROM part "
                "WHERE session_id = ? ORDER BY time_created, id",
                (session_id,),
            ).fetchall()
    except sqlite3.Error as error:
        raise OSError(f"cannot read {db_path}: {error}") from error

    parts_by_message: dict[str, list[_RawPart]] = {}
    for part_id, message_id, raw_part in part_rows:
        parts_by_message.setdefault(str(message_id), []).append(
            (str(part_id), _decode_json(raw_part))
        )
    messages: list[_RawMessage] = [
        (
            str(msg_id),
            created,
            _decode_json(raw_msg),
            parts_by_message.get(str(msg_id), []),
        )
        for msg_id, created, raw_msg in message_rows
    ]
    row_id, directory, title, version, time_created, time_updated = row
    return Transcript(
        agent=agent,
        records=_convert_messages(messages),
        session_id=str(row_id),
        title=title or None,
        started=_to_timestamp_ms(time_created),
        updated=_to_timestamp_ms(time_updated),
        cwd=directory or None,
        version=version or None,
    )


def _parse_storage_session(agent: str, path: Path) -> Transcript:
    """Parse one legacy session and its messages and parts from ``storage``."""
    record = read_json_file(path)
    if not isinstance(record, dict) or not isinstance(record.get("id"), str):
        raise OSError(f"cannot read session {path}")
    session_id = record["id"]
    storage_dir = path.parent.parent.parent
    message_dir = real_dir(storage_dir, "message", session_id)
    raw_messages: list[tuple[int | float, str, JsonObject]] = []
    for message_path in list_files(message_dir, suffixes=(".json",), recursive=False):
        message = read_json_file(message_path)
        if not isinstance(message, dict):
            continue
        msg_id = str(message.get("id") or message_path.stem)
        raw_messages.append((_read_created_ms(message, None) or 0, msg_id, message))
    raw_messages.sort(key=lambda item: (item[0], item[1]))
    messages: list[_RawMessage] = [
        (msg_id, created or None, message, _load_storage_parts(storage_dir, msg_id))
        for created, msg_id, message in raw_messages
    ]
    time_info = record.get("time")
    created_ms = time_info.get("created") if isinstance(time_info, dict) else None
    updated_ms = time_info.get("updated") if isinstance(time_info, dict) else None
    return Transcript(
        agent=agent,
        records=_convert_messages(messages),
        session_id=session_id,
        title=record.get("title") or None,
        started=_to_timestamp_ms(created_ms),
        updated=_to_timestamp_ms(updated_ms),
        cwd=record.get("directory") or None,
        version=record.get("version") or None,
    )


def _load_storage_parts(storage_dir: Path, message_id: str) -> list[_RawPart]:
    """Return ``(part_id, part_data)`` pairs for one legacy message."""
    part_dir = real_dir(storage_dir, "part", message_id)
    found: list[_RawPart] = []
    for part_path in list_files(part_dir, suffixes=(".json",), recursive=False):
        part = read_json_file(part_path)
        if part is None:
            continue
        part_id = (
            str(part["id"])
            if isinstance(part, dict) and part.get("id")
            else part_path.stem
        )
        found.append((part_id, part))
    return found


def _convert_messages(messages: Sequence[_RawMessage]) -> tuple[Record, ...]:
    """Convert raw OpenCode messages into a linearly chained record tuple."""
    records: list[Record] = []
    last_id: str | None = None
    for msg_id, created_ms, message, parts in messages:
        for entry in _convert_message(msg_id, created_ms, message, parts):
            chained = replace(entry, header=replace(entry.header, parent_id=last_id))
            records.append(chained)
            last_id = chained.header.id
    return tuple(records)


def _convert_message(
    msg_id: str,
    created_ms: int | float | None,
    message: Any,
    parts: list[_RawPart],
) -> list[Record]:
    """Return the viewer records for one OpenCode message and its parts."""
    timestamp = _to_timestamp_ms(_read_created_ms(message, created_ms))
    header = RecordHeader(id=msg_id, timestamp=timestamp)
    if not isinstance(message, dict):
        return [UnknownRecord(header=header, raw=message)]
    role = message.get("role")
    if role not in ("user", "assistant"):
        return [UnknownRecord(header=header, raw=message)]
    converted_parts, follow_ups = _collect_parts(
        parts, timestamp, allow_tools=(role == "assistant")
    )
    if role == "user":
        records: list[Record] = (
            [UserRecord(header=header, parts=converted_parts)]
            if converted_parts or not follow_ups
            else []
        )
        return records + follow_ups
    return _build_assistant_records(
        msg_id, message, converted_parts, follow_ups, header
    )


def _build_assistant_records(
    msg_id: str,
    message: JsonObject,
    parts: tuple[Part, ...],
    follow_ups: list[Record],
    header: RecordHeader,
) -> list[Record]:
    """Assemble an assistant record with any error and tool-result records."""
    error = message.get("error")
    records: list[Record] = []
    if parts or error is None:
        records.append(
            AssistantRecord(
                header=header,
                parts=parts,
                model=message.get("modelID"),
                stop_reason=message.get("finish"),
                usage=_read_usage(message),
            )
        )
    if error is not None:
        error_name = error.get("name") if isinstance(error, dict) else None
        records.append(
            CustomRecord(
                header=RecordHeader(id=f"{msg_id}:error", timestamp=header.timestamp),
                custom_type=str(error_name or "error"),
                raw=error,
            )
        )
    return records + follow_ups


def _collect_parts(
    parts: list[_RawPart], fallback_timestamp: str | None, *, allow_tools: bool
) -> tuple[tuple[Part, ...], list[Record]]:
    """Convert raw parts into message parts and follow-up records."""
    converted: list[Part] = []
    follow_ups: list[Record] = []
    for part_id, part in parts:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in _SKIPPED_PART_TYPES:
            continue
        if kind == "tool" and allow_tools and isinstance(part, dict):
            call, result = _convert_tool_part(part_id, part, fallback_timestamp)
            converted.append(call)
            if result is not None:
                follow_ups.append(result)
            continue
        if kind == "compaction" and isinstance(part, dict):
            summary = part.get("summary") or part.get("text")
            follow_ups.append(
                CompactionRecord(
                    header=RecordHeader(
                        id=f"{part_id}:compaction", timestamp=fallback_timestamp
                    ),
                    summary=summary if isinstance(summary, str) else None,
                )
            )
            continue
        converted.append(_convert_part(part))
    return tuple(converted), follow_ups


def _convert_tool_part(
    part_id: str, part: JsonObject, fallback_timestamp: str | None
) -> tuple[Part, ToolResultRecord | None]:
    """Return a tool call part and an optional tool result record."""
    state = part.get("state")
    if not isinstance(state, dict):
        return UnknownPart(raw=part), None
    tool_name = part.get("tool")
    call = ToolCallPart(
        name=tool_name if isinstance(tool_name, str) else None,
        arguments=state.get("input"),
    )
    status = state.get("status")
    if status not in ("completed", "error"):
        return call, None
    time_info = state.get("time")
    end_ms = (
        (time_info.get("end") or time_info.get("start"))
        if isinstance(time_info, dict)
        else None
    )
    result_header = RecordHeader(
        id=f"{part_id}:result",
        timestamp=_to_timestamp_ms(end_ms) or fallback_timestamp,
    )
    if status == "error":
        error_text = state.get("error")
        text = error_text if isinstance(error_text, str) else str(error_text)
        return call, ToolResultRecord(
            header=result_header,
            tool_name=call.name,
            is_error=True,
            parts=(TextPart(text=text),),
        )
    return call, ToolResultRecord(
        header=result_header,
        tool_name=call.name,
        is_error=False,
        parts=_convert_tool_output(state),
    )


def _convert_tool_output(state: JsonObject) -> tuple[Part, ...]:
    """Return text and attachment parts for a completed OpenCode tool state."""
    parts: list[Part] = []
    output = state.get("output")
    if isinstance(output, str):
        parts.append(TextPart(text=output))
    elif output is not None:
        parts.append(TextPart(text=json.dumps(output, indent=2)))
    attachments = state.get("attachments")
    if isinstance(attachments, list):
        parts.extend(_convert_file_part(item) for item in attachments)
    return tuple(parts)


def _convert_part(part: Any) -> Part:
    """Return the viewer part for one OpenCode message part."""
    if not isinstance(part, dict):
        return UnknownPart(raw=part)
    kind = part.get("type")
    if kind == "text":
        return TextPart(text=part.get("text"))
    if kind == "reasoning":
        return ThinkingPart(text=part.get("text"))
    if kind == "file":
        return _convert_file_part(part)
    return UnknownPart(raw=part)


def _convert_file_part(part: Any) -> Part:
    """Return an image or attachment part for an OpenCode file or tool attachment."""
    if not isinstance(part, dict):
        return UnknownPart(raw=part)
    url = part.get("url")
    mime = part.get("mime")
    filename = part.get("filename")
    if isinstance(url, str) and url.startswith("data:") and ";base64," in url:
        prefix, data = url.split(";base64,", 1)
        resolved_mime = mime if isinstance(mime, str) else prefix.removeprefix("data:")
        if resolved_mime.startswith("image/"):
            return ImagePart(
                mime_type=resolved_mime,
                data=data,
                name=filename if isinstance(filename, str) else None,
            )
    return AttachmentPart(
        name=filename if isinstance(filename, str) else None,
        mime_type=mime if isinstance(mime, str) else None,
    )


def _read_usage(message: JsonObject) -> dict[str, Any] | None:
    """Return the usage dict of an assistant message, including cost when set."""
    tokens = message.get("tokens")
    usage: dict[str, Any] = dict(tokens) if isinstance(tokens, dict) else {}
    cost = message.get("cost")
    if isinstance(cost, (int, float)):
        usage["cost"] = {"total": cost}
    return usage or None


def _read_created_ms(message: Any, fallback: int | float | None) -> int | float | None:
    """Return the creation time in milliseconds from a message dict or fallback."""
    if isinstance(message, dict):
        time_info = message.get("time")
        if isinstance(time_info, dict) and isinstance(
            time_info.get("created"), (int, float)
        ):
            return time_info["created"]
    return fallback


def _decode_json(raw: Any) -> Any:
    """Return parsed JSON for a string column, or the raw value on failure."""
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _to_timestamp_ms(value: Any) -> str | None:
    """Return an ISO 8601 UTC timestamp for a Unix time in milliseconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(value / 1000, UTC).isoformat()
        except OverflowError, OSError, ValueError:
            return None
    return value if isinstance(value, str) else None


HARNESS = OpenCode()
