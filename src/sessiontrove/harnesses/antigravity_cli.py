"""Antigravity CLI harness.

Antigravity CLI writes each conversation transcript to
``brain/<id>/.system_generated/logs/transcript_full.jsonl``, or
``transcript.jsonl`` when the full transcript is absent. Because
``.system_generated`` is hidden, this module addresses the log path directly
instead of using the shared directory walk. ``conversation_summaries.db`` holds
titles, workspace URIs, and subagent links, and is opened read-only and
immutable once per listing.
"""

from __future__ import annotations

import json
import sqlite3
from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from sessiontrove.harness import Harness, Host, JsonObject, Source
from sessiontrove.harnesses._common import (
    LINE_LIMIT,
    PREVIEW_RECORDS,
    format_preview,
    iter_json_lines,
    list_subdirs,
    parse_json_line,
    real_dir,
    unreadable_line_record,
)
from sessiontrove.records import (
    AssistantRecord,
    AttachmentPart,
    CompactionRecord,
    CustomRecord,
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

_SUMMARY_COLUMNS = (
    "conversation_id",
    "title",
    "preview",
    "workspace_uris",
    "parent_conversation_id",
    "nesting_depth",
    "non_top_level",
    "spawner_conversation_id",
)
_USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens")


class AntigravityCli(Harness):
    """Conversations, transcripts, and the prompt history of the Antigravity CLI.

    The CLI keeps each conversation as one SQLite database under
    ``conversations`` and writes the transcript, the step outputs, and the
    uploaded files of that conversation under ``brain/<conversation id>``.
    ``implicit`` holds background context that the user did not start, and is
    left out on purpose.
    """

    name = "antigravity-cli"

    def sources(self, host: Host) -> Sequence[Source]:
        cli_dir = host.home / ".gemini/antigravity-cli"
        return (
            Source(
                path=cli_dir / "conversations",
                target=Path("conversations"),
                patterns=("*.db",),
                kind="sqlite",
            ),
            Source(
                path=cli_dir / "conversations",
                target=Path("conversations"),
                # Older versions stored a conversation as a protobuf file.
                patterns=("*.pb",),
            ),
            Source(
                path=cli_dir / "conversation_summaries.db",
                target=Path("conversation_summaries.db"),
                kind="sqlite",
            ),
            Source(
                path=cli_dir / "brain",
                target=Path("brain"),
                # scratch holds the working files of the agent, not the session.
                exclude_patterns=("*/scratch/*",),
            ),
            Source(
                path=cli_dir / "annotations",
                target=Path("annotations"),
                patterns=("*.pbtxt",),
            ),
            Source(path=cli_dir / "history.jsonl", target=Path("history.jsonl")),
        )

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        summaries = _read_summaries(store_dir / "conversation_summaries.db")
        for conversation_id, path in _list_session_files(store_dir):
            summary = summaries.get(conversation_id)
            if summary is not None and summary.is_subagent:
                continue
            session = _summarize(path, conversation_id, summary)
            if session is not None:
                yield session

    def parse(self, session: Session) -> Transcript:
        conversation_id = _conversation_id(session)
        summary = _summary_for_session(session, conversation_id)
        records: list[Record] = []
        pending_tools: deque[str | None] = deque()
        started: str | None = None
        last_id: str | None = None
        with open(session.path, encoding="utf-8", errors="replace") as handle:
            for number, line, record in iter_json_lines(handle):
                if record is None:
                    entry: Record = unreadable_line_record(number, line, last_id)
                else:
                    timestamp = _as_str(record.get("created_at"))
                    started = started or timestamp
                    header = RecordHeader(
                        id=f"line-{number}", parent_id=last_id, timestamp=timestamp
                    )
                    entry = _convert_record(record, pending_tools, header)
                records.append(entry)
                last_id = entry.header.id
        return Transcript(
            agent=self.name,
            records=tuple(records),
            session_id=conversation_id,
            title=session.title or (summary.title if summary else None),
            started=started or session.started,
            cwd=session.cwd or (summary.cwd if summary else None),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _Summary:
    """Metadata row read from ``conversation_summaries.db``."""

    title: str | None = None
    preview: str = ""
    cwd: str | None = None
    is_subagent: bool = False


def _list_session_files(store_dir: Path) -> list[tuple[str, Path]]:
    """Return ``(conversation_id, transcript_path)`` pairs below ``brain``."""
    brain = real_dir(store_dir, "brain")
    files: list[tuple[str, Path]] = []
    for conversation_dir in list_subdirs(brain):
        path = _find_transcript(conversation_dir)
        if path is not None:
            files.append((conversation_dir.name, path))
    return files


def _find_transcript(conversation_dir: Path) -> Path | None:
    """Return ``transcript_full.jsonl`` or ``transcript.jsonl`` inside ``logs``."""
    system_dir = conversation_dir / ".system_generated"
    if system_dir.is_symlink() or not system_dir.is_dir():
        return None
    logs_dir = system_dir / "logs"
    if logs_dir.is_symlink() or not logs_dir.is_dir():
        return None
    for filename in ("transcript_full.jsonl", "transcript.jsonl"):
        candidate = logs_dir / filename
        if not candidate.is_symlink() and candidate.is_file():
            return candidate
    return None


def _summarize(
    path: Path, conversation_id: str, summary: _Summary | None
) -> Session | None:
    """Return the session row of one transcript file, or None when empty."""
    has_record = False
    started: str | None = None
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
                started = started or _as_str(record.get("created_at"))
                if not preview and record.get("type") == "USER_INPUT":
                    preview = _read_preview(record)
                if started and preview:
                    break
        size = path.stat().st_size
    except OSError:
        return None
    if not has_record:
        return None
    if not preview and summary and summary.preview:
        preview = format_preview(summary.preview)
    return Session(
        path=path,
        name=conversation_id,
        session_id=conversation_id,
        title=summary.title if summary else None,
        preview=preview,
        started=started,
        cwd=summary.cwd if summary else None,
        size=size,
    )


def _read_preview(record: JsonObject) -> str:
    """Return the preview text of a ``USER_INPUT`` record, or ``""``."""
    content = record.get("content")
    return format_preview(content) if isinstance(content, str) else ""


def _read_summaries(
    db_path: Path, *, conversation_id: str | None = None
) -> dict[str, _Summary]:
    """Read summary metadata from ``conversation_summaries.db`` in one query."""
    if db_path.is_symlink() or not db_path.is_file():
        return {}
    uri = f"{db_path.as_uri()}?mode=ro&immutable=1"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(conversation_summaries)"
                ).fetchall()
            }
            if "conversation_id" not in columns:
                return {}
            selected = [col for col in _SUMMARY_COLUMNS if col in columns]
            query = f"SELECT {', '.join(selected)} FROM conversation_summaries"
            params: tuple[str, ...] = ()
            if conversation_id is not None:
                query += " WHERE conversation_id = ?"
                params = (conversation_id,)
            rows = connection.execute(query, params).fetchall()
    except sqlite3.Error, OSError:
        return {}
    return _index_summaries(selected, rows)


def _index_summaries(
    columns: list[str], rows: list[tuple[Any, ...]]
) -> dict[str, _Summary]:
    """Build a mapping from conversation id to :class:`_Summary`."""
    summaries: dict[str, _Summary] = {}
    for row in rows:
        data = dict(zip(columns, row, strict=True))
        cid = _as_str(data.get("conversation_id"))
        if cid is None:
            continue
        nesting = data.get("nesting_depth")
        is_subagent = (
            bool(data.get("non_top_level"))
            or (isinstance(nesting, int) and nesting > 0)
            or bool(data.get("parent_conversation_id"))
            or bool(data.get("spawner_conversation_id"))
        )
        summaries[cid] = _Summary(
            title=_as_str(data.get("title")),
            preview=str(data.get("preview") or ""),
            cwd=_first_workspace(data.get("workspace_uris")),
            is_subagent=is_subagent,
        )
    return summaries


def _first_workspace(value: Any) -> str | None:
    """Return the first filesystem path decoded from ``workspace_uris``."""
    if not isinstance(value, str) or not value:
        return None
    try:
        uris = json.loads(value)
    except json.JSONDecodeError:
        return None
    if not isinstance(uris, list):
        return None
    for item in uris:
        if not isinstance(item, str) or not item:
            continue
        if item.startswith("file://"):
            path = unquote(urlsplit(item).path)
            if path:
                return path
        else:
            return item
    return None


def _conversation_id(session: Session) -> str:
    """Return the conversation id of ``session``."""
    if session.session_id:
        return session.session_id
    parents = session.path.parents
    if len(parents) > 2 and parents[1].name == ".system_generated":
        return parents[2].name
    return session.path.stem


def _summary_for_session(session: Session, conversation_id: str) -> _Summary | None:
    """Load the summary row of ``session`` when title or cwd is not set."""
    if session.title is not None and session.cwd is not None:
        return None
    parents = session.path.parents
    if len(parents) > 4 and parents[3].name == "brain":
        db_path = parents[4] / "conversation_summaries.db"
        return _read_summaries(db_path, conversation_id=conversation_id).get(
            conversation_id
        )
    return None


def _convert_record(
    record: JsonObject, pending_tools: deque[str | None], header: RecordHeader
) -> Record:
    """Return the typed record for one Antigravity CLI transcript line."""
    kind = record.get("type")
    if kind == "USER_INPUT":
        pending_tools.clear()
        return UserRecord(
            header=header,
            parts=tuple(
                _text_and_media_parts(record.get("content"), record.get("media"))
            ),
        )
    if kind == "PLANNER_RESPONSE":
        return _convert_planner(record, pending_tools, header)
    if kind == "GENERIC":
        return _convert_generic(record, pending_tools, header)
    if kind == "CHECKPOINT":
        pending_tools.clear()
        return CompactionRecord(
            header=header,
            summary=_as_str(record.get("content")),
            tokens_before=_checkpoint_tokens(record),
        )
    if kind == "SYSTEM_MESSAGE":
        return CustomRecord(
            header=header, custom_type="system_message", raw=record.get("content")
        )
    if kind == "ERROR_MESSAGE":
        raw: Any = record.get("error")
        if "error_code" in record:
            raw = {"error": raw, "error_code": record.get("error_code")}
        return CustomRecord(header=header, custom_type="error", raw=raw)
    return UnknownRecord(header=header, raw=record)


def _convert_planner(
    record: JsonObject, pending_tools: deque[str | None], header: RecordHeader
) -> AssistantRecord:
    """Convert a ``PLANNER_RESPONSE`` record into an :class:`AssistantRecord`."""
    pending_tools.clear()
    parts: list[Part] = []
    thinking = record.get("thinking")
    if isinstance(thinking, str) and thinking:
        parts.append(ThinkingPart(text=thinking))
    content = record.get("content")
    if isinstance(content, str) and content:
        parts.append(TextPart(text=content))
    calls = record.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            parts.append(_convert_tool_call(call, pending_tools))
    error = record.get("error")
    if isinstance(error, str) and error:
        parts.append(TextPart(text=f"Error: {error}"))
    status = _as_str(record.get("status"))
    stop_reason = status if status and status != "DONE" else None
    return AssistantRecord(
        header=header,
        parts=tuple(parts),
        model=_as_str(record.get("model")),
        stop_reason=stop_reason,
        usage=_build_usage(record),
    )


def _convert_generic(
    record: JsonObject, pending_tools: deque[str | None], header: RecordHeader
) -> ToolResultRecord:
    """Convert a ``GENERIC`` tool output record into a :class:`ToolResultRecord`."""
    tool_name = pending_tools.popleft() if pending_tools else None
    content = record.get("content")
    parts = _text_and_media_parts(content, record.get("media"))
    error = record.get("error")
    if isinstance(error, str) and error and error != content:
        parts.append(TextPart(text=error))
    exit_code = record.get("exit_code")
    has_bad_exit = (
        isinstance(exit_code, int)
        and not isinstance(exit_code, bool)
        and exit_code != 0
    )
    is_error = bool(error) or record.get("status") == "ERROR" or has_bad_exit
    return ToolResultRecord(
        header=header,
        parts=tuple(parts),
        tool_name=tool_name,
        is_error=is_error,
    )


def _convert_tool_call(call: Any, pending_tools: deque[str | None]) -> Part:
    """Convert one ``PLANNER_RESPONSE`` tool call and queue its name."""
    if not isinstance(call, dict):
        return UnknownPart(raw=call)
    name = _as_str(call.get("name"))
    pending_tools.append(name)
    return ToolCallPart(name=name, arguments=call.get("args"))


def _text_and_media_parts(content: Any, media: Any) -> list[Part]:
    """Return text and attachment parts for ``content`` and ``media`` fields."""
    parts: list[Part] = []
    if isinstance(content, str) and content:
        parts.append(TextPart(text=content))
    if isinstance(media, list):
        for item in media:
            parts.append(_convert_media(item))
    return parts


def _convert_media(item: Any) -> Part:
    """Convert one ``media`` entry into an :class:`AttachmentPart`."""
    if not isinstance(item, dict):
        return UnknownPart(raw=item)
    uri = _as_str(item.get("uri"))
    name = Path(unquote(urlsplit(uri).path)).name if uri else None
    return AttachmentPart(
        name=name or uri,
        mime_type=_as_str(item.get("mime_type")),
    )


def _build_usage(record: JsonObject) -> dict[str, int] | None:
    """Return token counts from ``record``, or None when none are present."""
    usage = {
        key: record[key]
        for key in _USAGE_KEYS
        if isinstance(record.get(key), int) and not isinstance(record.get(key), bool)
    }
    return usage or None


def _checkpoint_tokens(record: JsonObject) -> int | None:
    """Return total prompt tokens before compaction for a ``CHECKPOINT`` record."""
    total = 0
    found = False
    for key in ("input_tokens", "cache_read_tokens"):
        value = record.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            total += value
            found = True
    return total if found else None


def _as_str(value: Any) -> str | None:
    """Return ``value`` when it is a non-empty string, else None."""
    return value if isinstance(value, str) and value else None


HARNESS = AntigravityCli()
