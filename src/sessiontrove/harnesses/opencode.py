"""OpenCode harness.

OpenCode stores its sessions in ``opencode.db`` (tables ``session``,
``message``, and ``part`` with JSON in ``data``) under
``$XDG_DATA_HOME/opencode`` (default ``~/.local/share/opencode``).
``sources()`` also archives legacy JSON files under ``storage``.
``opencode.db`` also contains ``account`` and ``credential`` tables.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from sessiontrove.authors import build_user_record, classify_text
from sessiontrove.harness import Harness, Host, JsonObject, Source
from sessiontrove.harnesses._common import (
    chain_records,
    format_preview,
    iter_sessions,
    non_empty_str,
    open_sqlite_readonly,
    safe_convert,
    timestamp_from_epoch,
)
from sessiontrove.records import (
    AssistantRecord,
    AttachmentPart,
    Author,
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
)

# Bookkeeping part types for step boundaries and workspace snapshots.
_SKIPPED_PART_TYPES = frozenset({"step-start", "step-finish", "patch", "snapshot"})

type _RawPart = tuple[str, Any]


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
                is_file=True,
                kind="sqlite",
            ),
            Source(
                path=data_dir / "storage",
                target=Path("storage"),
                patterns=("*.json",),
            ),
        )

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        db_path = store_dir / "opencode.db"
        if db_path.is_symlink() or not db_path.is_file():
            return iter(())
        try:
            with open_sqlite_readonly(db_path) as connection:
                columns = _select_columns(
                    connection,
                    "session",
                    "id",
                    ("parent_id", "directory", "title", "time_created", "time_updated"),
                )
                rows = connection.execute(f"SELECT {columns} FROM session").fetchall()
                previews = _read_previews(connection)
        except sqlite3.Error as error:
            raise OSError(f"cannot read {db_path}: {error}") from error
        return iter_sessions(rows, lambda row: _summarize_row(db_path, row, previews))

    def parse(self, session: Session) -> Transcript:
        if not session.key or not session.path.is_file():
            raise OSError(f"cannot read {session.path}")
        try:
            with open_sqlite_readonly(session.path) as connection:
                columns = _select_columns(
                    connection,
                    "session",
                    "id",
                    ("directory", "title", "time_created"),
                )
                row = connection.execute(
                    f"SELECT {columns} FROM session WHERE id = ?",
                    (session.key,),
                ).fetchone()
                if row is None:
                    raise OSError(f"session {session.key} not found in {session.path}")
                message_rows = connection.execute(
                    "SELECT id, time_created, data FROM message "
                    "WHERE session_id = ? ORDER BY time_created, id",
                    (session.key,),
                ).fetchall()
                part_rows = connection.execute(
                    "SELECT id, message_id, data FROM part "
                    "WHERE session_id = ? ORDER BY time_created, id",
                    (session.key,),
                ).fetchall()
        except sqlite3.Error as error:
            raise OSError(f"cannot read {session.path}: {error}") from error

        parts_by_message: dict[str, list[_RawPart]] = {}
        for part_id, message_id, raw_part in part_rows:
            parts_by_message.setdefault(str(message_id), []).append(
                (str(part_id), _decode_json(raw_part))
            )
        records: list[Record] = []
        for msg_id, created_ms, raw_msg in message_rows:
            msg_key = str(msg_id)
            decoded = _decode_json(raw_msg)
            fallback = RecordHeader(
                id=msg_key,
                timestamp=timestamp_from_epoch(created_ms, milliseconds=True),
            )
            records.extend(
                safe_convert(
                    lambda k=msg_key, c=created_ms, d=decoded: _convert_message(
                        k, c, d, parts_by_message.get(k, [])
                    ),
                    fallback,
                    decoded,
                )
            )
        row_id, directory, title, time_created = row
        return Transcript(
            agent=self.name,
            records=chain_records(records),
            session_id=str(row_id),
            title=non_empty_str(title),
            started=timestamp_from_epoch(time_created, milliseconds=True),
            cwd=non_empty_str(directory),
        )


def _select_columns(
    connection: sqlite3.Connection,
    table: str,
    required: str,
    optional: Sequence[str],
) -> str:
    """Return a SELECT column list using NULL for optional columns absent in table."""
    existing = {
        str(row[1])
        for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        if len(row) > 1
    }
    if not existing:
        return ", ".join((required, *optional))
    return ", ".join(
        (required, *(column if column in existing else "NULL" for column in optional))
    )


def _summarize_row(
    db_path: Path,
    row: tuple[Any, ...],
    previews: dict[str, tuple[str, Author | None, str | None]],
) -> Session | None:
    """Return the session row for one ``session`` table record, or None."""
    session_id, parent_id, directory, title, time_created, time_updated = row
    if not isinstance(session_id, str) or not session_id or parent_id:
        return None
    preview, author, sender = previews.get(session_id, ("", None, None))
    return Session(
        path=db_path,
        key=session_id,
        name=session_id,
        session_id=session_id,
        title=non_empty_str(title),
        preview=preview,
        started=timestamp_from_epoch(time_created, milliseconds=True),
        updated=timestamp_from_epoch(time_updated, milliseconds=True),
        author=author,
        sender=sender,
        cwd=non_empty_str(directory),
    )


def _read_previews(
    connection: sqlite3.Connection,
) -> dict[str, tuple[str, Author | None, str | None]]:
    """Return ``(preview, author, sender)`` from each session's user messages."""
    rows = connection.execute(
        "SELECT m.session_id, m.id, p.data "
        "FROM message m LEFT JOIN part p ON p.message_id = m.id "
        "WHERE json_valid(m.data) AND json_extract(m.data, '$.role') = 'user' "
        "ORDER BY m.time_created, m.id, p.time_created, p.id"
    ).fetchall()
    messages_by_session: dict[str, dict[str, list[str]]] = {}
    for session_id, msg_id, raw_part in rows:
        if not isinstance(session_id, str) or not session_id:
            continue
        texts = messages_by_session.setdefault(session_id, {}).setdefault(
            str(msg_id), []
        )
        part = _decode_json(raw_part) if raw_part else None
        if (
            isinstance(part, dict)
            and part.get("type") == "text"
            and part.get("synthetic") is not True
            and isinstance(part.get("text"), str)
        ):
            texts.append(part["text"])
    return {
        sid: _starter_and_preview(msg_map.values())
        for sid, msg_map in messages_by_session.items()
    }


def _starter_and_preview(
    message_texts: Any,
) -> tuple[str, Author | None, str | None]:
    """Derive starter ``(author, sender)`` separately from ``preview`` text."""
    author: Author | None = None
    sender: str | None = None
    preview = ""
    for texts in message_texts:
        non_empty = [text for text in texts if text]
        msg_author, msg_sender = classify_text("\n".join(non_empty))
        if msg_author == "system":
            continue
        if author is None:
            author, sender = msg_author, msg_sender
        if not preview:
            candidate = format_preview(" ".join(non_empty))
            if candidate:
                preview = candidate
        if author is not None and preview:
            break
    return preview, author, sender


def _convert_message(
    msg_id: str,
    created_ms: int | float | None,
    message: Any,
    parts: list[_RawPart],
) -> list[Record]:
    """Return the viewer records for one OpenCode message and its parts."""
    header = RecordHeader(
        id=msg_id, timestamp=timestamp_from_epoch(created_ms, milliseconds=True)
    )
    if not isinstance(message, dict):
        return [UnknownRecord(header=header, raw=message)]
    role = message.get("role")
    if role == "user":
        converted: list[Part] = []
        non_synthetic: list[Part] = []
        for _, part in parts:
            if isinstance(part, dict) and part.get("type") in _SKIPPED_PART_TYPES:
                continue
            item = _convert_part(part)
            converted.append(item)
            if not (isinstance(part, dict) and part.get("synthetic") is True):
                non_synthetic.append(item)
        return [
            build_user_record(
                header,
                tuple(converted),
                classification_parts=non_synthetic,
            )
        ]
    if role == "assistant":
        return _convert_assistant(msg_id, message, parts, header)
    return [UnknownRecord(header=header, raw=message)]


def _convert_assistant(
    msg_id: str,
    message: JsonObject,
    raw_parts: list[_RawPart],
    header: RecordHeader,
) -> list[Record]:
    """Convert an assistant message, its tools, and any error into records."""
    parts: list[Part] = []
    tool_results: list[Record] = []
    for part_id, part in raw_parts:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in _SKIPPED_PART_TYPES:
            continue
        if kind == "tool" and isinstance(part, dict):
            call, result = _convert_tool_part(part_id, part, header.timestamp)
            parts.append(call)
            if result is not None:
                tool_results.append(result)
        else:
            parts.append(_convert_part(part))

    error = message.get("error")
    records: list[Record] = []
    if parts or error is None:
        raw_cost = message.get("cost")
        cost = (
            raw_cost
            if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool)
            else None
        )
        records.append(
            AssistantRecord(
                header=header,
                parts=tuple(parts),
                model=non_empty_str(message.get("modelID")),
                cost=cost,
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
    return records + tool_results


def _convert_tool_part(
    part_id: str, part: JsonObject, fallback_timestamp: str | None
) -> tuple[Part, ToolResultRecord | None]:
    """Return a tool call part and an optional tool result record."""
    state = part.get("state")
    if not isinstance(state, dict):
        return UnknownPart(raw=part), None
    call = ToolCallPart(
        name=non_empty_str(part.get("tool")), arguments=state.get("input")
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
        timestamp=timestamp_from_epoch(end_ms, milliseconds=True) or fallback_timestamp,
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
        resolved_mime = non_empty_str(mime) or prefix.removeprefix("data:")
        if resolved_mime.startswith("image/"):
            return ImagePart(
                mime_type=resolved_mime, data=data, name=non_empty_str(filename)
            )
    return AttachmentPart(name=non_empty_str(filename), mime_type=non_empty_str(mime))


def _decode_json(raw: Any) -> Any:
    """Return parsed JSON for a string column, or the raw value on failure."""
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


HARNESS = OpenCode()
