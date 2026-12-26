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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sessiontrove.authors import build_user_record, classify_text
from sessiontrove.harness import Harness, Host, JsonObject, Source
from sessiontrove.harnesses._common import (
    TEMPORARY_PATTERNS,
    chain_records,
    file_uri_to_path,
    format_preview,
    iter_head_records,
    iter_json_lines,
    iter_sessions,
    list_subdirs,
    non_empty_str,
    open_sqlite_readonly,
    real_dir,
    safe_convert,
    unreadable_line_record,
    unwrap_prompt,
)
from sessiontrove.records import (
    AssistantRecord,
    AttachmentPart,
    Author,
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
)

_SUMMARY_QUERY = (
    "SELECT conversation_id, title, preview, workspace_uris, "
    "parent_conversation_id, nesting_depth, non_top_level, spawner_conversation_id "
    "FROM conversation_summaries"
)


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
                is_file=True,
                kind="sqlite",
            ),
            Source(
                path=cli_dir / "brain",
                target=Path("brain"),
                # scratch holds the working files of the agent, not the session.
                exclude_patterns=("*/scratch/*", *TEMPORARY_PATTERNS),
            ),
            Source(
                path=cli_dir / "annotations",
                target=Path("annotations"),
                patterns=("*.pbtxt",),
            ),
            Source(
                path=cli_dir / "history.jsonl",
                target=Path("history.jsonl"),
                is_file=True,
            ),
        )

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        summaries = _read_summaries(store_dir / "conversation_summaries.db")
        return iter_sessions(
            _list_session_files(store_dir),
            lambda item: _summarize(item[1], item[0], summaries.get(item[0])),
        )

    def parse(self, session: Session) -> Transcript:
        conversation_id = _conversation_id(session)
        summary = _summary_for_session(session, conversation_id)
        records: list[Record] = []
        pending_tools: deque[str | None] = deque()
        started: str | None = None
        with open(session.path, encoding="utf-8", errors="replace") as handle:
            for number, line, record in iter_json_lines(handle):
                if record is None:
                    records.append(unreadable_line_record(number, line))
                else:
                    timestamp = non_empty_str(record.get("created_at"))
                    started = started or timestamp
                    header = RecordHeader(id=f"line-{number}", timestamp=timestamp)
                    records.extend(
                        safe_convert(
                            lambda r=record, h=header: _convert_record(
                                r, pending_tools, h
                            ),
                            header,
                            record,
                        )
                    )
        return Transcript(
            agent=self.name,
            records=chain_records(records),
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
    if summary is not None and summary.is_subagent:
        return None
    head = _read_head_summary(path)
    if head is None:
        return None
    started, preview, author, sender = head
    if not preview and summary is not None and summary.preview:
        preview, summary_author, summary_sender = _preview_from_summary(summary.preview)
        if author is None:
            author, sender = summary_author, summary_sender
    return Session(
        path=path,
        name=conversation_id,
        session_id=conversation_id,
        title=summary.title if summary else None,
        preview=preview,
        started=started,
        author=author,
        sender=sender,
        cwd=summary.cwd if summary else None,
    )


def _read_head_summary(
    path: Path,
) -> tuple[str | None, str, Author | None, str | None] | None:
    """Return ``(started, preview, author, sender)`` from head records, or None."""
    has_record = False
    started: str | None = None
    preview = ""
    author: Author | None = None
    sender: str | None = None
    with open(path, encoding="utf-8", errors="replace") as handle:
        for record in iter_head_records(handle):
            if record is None:
                continue
            has_record = True
            if not isinstance(record, dict):
                continue
            started = started or non_empty_str(record.get("created_at"))
            if (author is None or not preview) and record.get("type") == "USER_INPUT":
                author, sender, preview = _update_user_start(
                    non_empty_str(record.get("content")) or "", author, sender, preview
                )
            if started and preview and author is not None:
                break
    return (started, preview, author, sender) if has_record else None


def _update_user_start(
    content: str,
    author: Author | None,
    sender: str | None,
    preview: str,
) -> tuple[Author | None, str | None, str]:
    """Update starter ``(author, sender)`` and ``preview`` from one USER_INPUT."""
    msg_author, msg_sender = classify_text(content)
    if msg_author == "system":
        return author, sender, preview
    if author is None:
        author, sender = msg_author, msg_sender
    if not preview:
        preview = format_preview(unwrap_prompt(content, "USER_REQUEST"))
    return author, sender, preview


def _preview_from_summary(text: str) -> tuple[str, Author | None, str | None]:
    """Return preview and optional non-system author from a DB summary preview."""
    msg_author, msg_sender = classify_text(text)
    preview = format_preview(unwrap_prompt(text, "USER_REQUEST"))
    if msg_author != "system" and preview:
        return preview, msg_author, msg_sender
    return format_preview(text), None, None


def _read_summaries(
    db_path: Path, *, conversation_id: str | None = None
) -> dict[str, _Summary]:
    """Read summary metadata from ``conversation_summaries.db`` in one query."""
    if db_path.is_symlink() or not db_path.is_file():
        return {}
    query = _SUMMARY_QUERY
    params: tuple[str, ...] = ()
    if conversation_id is not None:
        query += " WHERE conversation_id = ?"
        params = (conversation_id,)
    try:
        with open_sqlite_readonly(db_path) as connection:
            rows = connection.execute(query, params).fetchall()
    except sqlite3.Error, OSError:
        return {}
    summaries: dict[str, _Summary] = {}
    for (
        raw_cid,
        title,
        preview,
        workspace_uris,
        parent_id,
        nesting,
        non_top_level,
        spawner_id,
    ) in rows:
        cid = non_empty_str(raw_cid)
        if cid is None:
            continue
        is_subagent = (
            bool(non_top_level)
            or (isinstance(nesting, int) and nesting > 0)
            or bool(parent_id)
            or bool(spawner_id)
        )
        summaries[cid] = _Summary(
            title=non_empty_str(title),
            preview=str(preview or ""),
            cwd=_first_workspace(workspace_uris),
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
        path = file_uri_to_path(item)
        if path is not None:
            return path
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
        return build_user_record(
            header,
            tuple(_text_and_media_parts(record.get("content"), record.get("media"))),
        )
    if kind == "PLANNER_RESPONSE":
        return _convert_planner(record, pending_tools, header)
    if kind == "GENERIC":
        return _convert_generic(record, pending_tools, header)
    if kind == "CHECKPOINT":
        pending_tools.clear()
        return CompactionRecord(
            header=header,
            summary=non_empty_str(record.get("content")),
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
    return AssistantRecord(
        header=header,
        parts=tuple(parts),
        model=non_empty_str(record.get("model")),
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
    name = non_empty_str(call.get("name"))
    pending_tools.append(name)
    return ToolCallPart(name=name, arguments=call.get("args"))


def _text_and_media_parts(content: Any, media: Any) -> list[Part]:
    """Return text and attachment parts for ``content`` and ``media`` fields."""
    parts: list[Part] = []
    if isinstance(content, str) and content:
        parts.append(TextPart(text=content))
    if isinstance(media, list):
        for item in media:
            if not isinstance(item, dict):
                parts.append(UnknownPart(raw=item))
                continue
            path = file_uri_to_path(item.get("uri"))
            name = Path(path).name if path else None
            parts.append(
                AttachmentPart(
                    name=name or path, mime_type=non_empty_str(item.get("mime_type"))
                )
            )
    return parts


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


HARNESS = AntigravityCli()
