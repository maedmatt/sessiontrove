"""Claude Code harness.

Claude Code writes one transcript per session to
``projects/<project>/<session>.jsonl``. The records form a tree through
``uuid`` and ``parentUuid``. The viewer skips records that hold application
state, except ``attachment`` records whose ``attachment.type`` is
``queued_command``, which hold user, peer, or task messages that arrived while
Claude Code was busy. A record whose parent was skipped is attached to the
nearest parent that is shown.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from sessiontrove.authors import build_user_record, classify_text
from sessiontrove.harness import Harness, Host, JsonObject, Source
from sessiontrove.harnesses._blocks import (
    convert_content_block,
    convert_user_blocks,
    extract_block_texts,
    list_content_blocks,
    record_tool_names,
)
from sessiontrove.harnesses._common import (
    TEMPORARY_PATTERNS,
    follow_redirects,
    format_preview,
    iter_head_records,
    iter_json_lines,
    iter_sessions,
    list_files,
    list_subdirs,
    non_empty_str,
    real_dir,
    safe_convert,
    unreadable_line_record,
)
from sessiontrove.records import (
    AssistantRecord,
    Author,
    CompactionRecord,
    CustomRecord,
    Record,
    RecordHeader,
    Session,
    Transcript,
    UnknownRecord,
    UserRecord,
)

_SUMMARY_LINES = 300

# Record types that hold application state and are not part of the conversation.
_STATE_RECORD_TYPES = frozenset(
    {
        "mode",
        "permission-mode",
        "file-history-snapshot",
        "file-history-delta",
        "attachment",
        "last-prompt",
        "queue-operation",
        "atis-latch",
        "agent-name",
        "agent-color",
        "ai-title",
        "custom-title",
        "summary",
    }
)


@dataclass(slots=True)
class _QueuedEntry:
    """Tracking data for an emitted ``queued_command`` record used to deduplicate."""

    record_id: str
    parent_id: str | None
    source_uuid: str | None
    norm_text: str


@dataclass(slots=True)
class _ParseState:
    """Mutable tree-linking and deduplication state for one transcript parse."""

    records: list[Record] = field(default_factory=list)
    redirects: dict[str, str | None] = field(default_factory=dict)
    tool_names: dict[Any, Any] = field(default_factory=dict)
    last_id: str | None = None
    user_ids: set[str] = field(default_factory=set)
    user_parent_texts: set[tuple[str | None, str]] = field(default_factory=set)
    seen_source_uuids: set[str] = field(default_factory=set)
    queued_entries: list[_QueuedEntry] = field(default_factory=list)


class ClaudeCode(Harness):
    """Project transcripts and the prompt history of Claude Code."""

    name = "claude-code"

    def sources(self, host: Host) -> Sequence[Source]:
        config_dir = host.resolve_directory("CLAUDE_CONFIG_DIR", host.home / ".claude")
        return (
            Source(
                path=config_dir / "projects",
                target=Path("projects"),
                # Claude Code stores a long tool output as a file under
                # tool-results and keeps only a reference in the transcript.
                patterns=("*.jsonl", "agent-*.meta.json", "*/tool-results/*"),
                exclude_patterns=TEMPORARY_PATTERNS,
            ),
            Source(
                path=config_dir / "history.jsonl",
                target=Path("history.jsonl"),
                is_file=True,
            ),
        )

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        return iter_sessions(_list_session_files(store_dir), _summarize)

    def parse(self, session: Session) -> Transcript:
        session_id = started = cwd = title = None
        state = _ParseState()
        with open(session.path, encoding="utf-8", errors="replace") as handle:
            for number, line, record in iter_json_lines(handle):
                if record is None:
                    entry = unreadable_line_record(number, line, state.last_id)
                    state.records.append(entry)
                    state.last_id = entry.header.id
                    continue
                title = _read_title(record) or title
                if (
                    session_id is None
                    and record.get("sessionId")
                    and record.get("uuid")
                ):
                    session_id = non_empty_str(record.get("sessionId"))
                    started = non_empty_str(record.get("timestamp"))
                    cwd = non_empty_str(record.get("cwd"))
                _append_record(record, number, state)
        return Transcript(
            agent=self.name,
            records=tuple(state.records),
            session_id=session_id,
            title=title,
            started=started,
            cwd=cwd,
        )


def _list_session_files(store_dir: Path) -> list[Path]:
    """Return the transcript files directly inside each project directory."""
    projects = real_dir(store_dir, "projects")
    files: list[Path] = []
    for project in list_subdirs(projects):
        files.extend(list_files(project, recursive=False))
    return files


def _summarize(path: Path) -> Session | None:
    """Return the session row of one file, or None when it is not a transcript."""
    session_id = cwd = started = title = None
    preview = ""
    author: Author | None = None
    sender: str | None = None
    has_transcript_record = False
    with open(path, encoding="utf-8", errors="replace") as handle:
        for record in iter_head_records(handle, _SUMMARY_LINES):
            if preview and title:
                break
            if record is None:
                continue
            if not isinstance(record, dict):
                has_transcript_record = True
                continue
            title = _read_title(record) or title
            if not record.get("sessionId") or not record.get("uuid"):
                continue
            has_transcript_record = True
            session_id = session_id or non_empty_str(record.get("sessionId"))
            cwd = cwd or non_empty_str(record.get("cwd"))
            started = started or non_empty_str(record.get("timestamp"))
            if not preview:
                preview, author, sender = _update_preview(
                    record, preview, author, sender
                )
    if not has_transcript_record:
        return None
    return Session(
        path=path,
        name=path.stem,
        session_id=session_id,
        cwd=cwd,
        started=started,
        author=author,
        sender=sender,
        title=title,
        preview=preview,
    )


def _update_preview(
    record: JsonObject,
    preview: str,
    author: Author | None,
    sender: str | None,
) -> tuple[str, Author | None, str | None]:
    """Update ``(preview, author, sender)`` from ``record`` when non-system."""
    if _is_skipped(record):
        return preview, author, sender
    found = _read_preview_and_author(record)
    if found is None:
        return preview, author, sender
    msg_preview, msg_author, msg_sender = found
    if author is None:
        author, sender = msg_author, msg_sender
    if msg_preview:
        preview = msg_preview
    return preview, author, sender


def _read_preview_and_author(
    record: JsonObject,
) -> tuple[str, Author, str | None] | None:
    """Return ``(preview, author, sender)`` for a non-system user message, else None."""
    if record.get("type") == "user":
        message = record.get("message")
        if not isinstance(message, dict):
            return None
        texts = extract_block_texts(message.get("content"))
        origin_kind, origin_sender = _read_origin(record.get("origin"))
    elif _is_queued_command(record):
        attachment = record["attachment"]
        texts = extract_block_texts(attachment.get("prompt"))
        origin_kind, origin_sender = _read_queued_origin(record, attachment)
    else:
        return None
    joined = "\n".join(texts)
    if not joined.strip():
        return None
    author, sender = classify_text(
        joined, origin_kind=origin_kind, origin_sender=origin_sender
    )
    if author == "system":
        return None
    for text in texts:
        preview = format_preview(text)
        if preview and not preview.startswith("<"):
            return preview, author, sender
    return "", author, sender


def _read_title(record: JsonObject) -> str | None:
    """Return the session title that a title or summary record carries."""
    kind = record.get("type")
    if kind == "custom-title":
        return non_empty_str(record.get("customTitle"))
    if kind == "ai-title":
        return non_empty_str(record.get("aiTitle"))
    if kind == "summary":
        return non_empty_str(record.get("summary"))
    return None


def _append_record(record: JsonObject, number: int, state: _ParseState) -> None:
    """Convert one parsed record, update ``state``, and deduplicate queued messages."""
    parent = follow_redirects(record.get("parentUuid"), state.redirects)
    if _is_skipped(record):
        if record.get("uuid"):
            state.redirects[str(record["uuid"])] = parent
        return
    if _is_queued_command(record):
        _append_queued_command(record, number, parent, state)
        return
    header = RecordHeader(
        id=str(record.get("uuid") or f"line-{number}"),
        parent_id=parent if "parentUuid" in record else state.last_id,
        timestamp=non_empty_str(record.get("timestamp")),
    )
    parent_id = header.parent_id
    if record.get("type") == "user":
        _deduplicate_against_user(record, parent_id, state)
        parent_id = follow_redirects(parent_id, state.redirects)
    for entry in safe_convert(
        lambda: _convert_record(record, state.tool_names, header), header, record
    ):
        linked = replace(entry, header=replace(entry.header, parent_id=parent_id))
        state.records.append(linked)
        parent_id = linked.header.id
        state.last_id = parent_id
    if parent_id != header.id and record.get("uuid"):
        state.redirects[str(record["uuid"])] = parent_id


def _append_queued_command(
    record: JsonObject, number: int, parent: str | None, state: _ParseState
) -> None:
    """Emit a ``queued_command`` attachment as a :class:`UserRecord` once."""
    attachment = record["attachment"]
    source_uuid = non_empty_str(attachment.get("source_uuid"))
    blocks = list_content_blocks(attachment.get("prompt"))
    norm_text = _normalize_blocks_text(blocks)
    parent_id = parent if "parentUuid" in record else state.last_id
    is_duplicate = (
        (source_uuid is not None and source_uuid in state.user_ids)
        or (source_uuid is not None and source_uuid in state.seen_source_uuids)
        or (bool(norm_text) and (parent_id, norm_text) in state.user_parent_texts)
    )
    if is_duplicate:
        if record.get("uuid"):
            state.redirects[str(record["uuid"])] = parent
        return
    timestamp = non_empty_str(attachment.get("timestamp")) or non_empty_str(
        record.get("timestamp")
    )
    header = RecordHeader(
        id=str(record.get("uuid") or f"line-{number}"),
        parent_id=parent_id,
        timestamp=timestamp,
    )
    origin_kind, origin_sender = _read_queued_origin(record, attachment)
    parts = tuple(convert_content_block(block) for block in blocks)
    entry: UserRecord = build_user_record(
        header, parts, origin_kind=origin_kind, origin_sender=origin_sender
    )
    state.records.append(entry)
    state.last_id = entry.header.id
    if source_uuid is not None:
        state.seen_source_uuids.add(source_uuid)
    state.queued_entries.append(
        _QueuedEntry(
            record_id=entry.header.id,
            parent_id=entry.header.parent_id,
            source_uuid=source_uuid,
            norm_text=norm_text,
        )
    )


def _deduplicate_against_user(
    record: JsonObject, parent_id: str | None, state: _ParseState
) -> None:
    """Record user identifiers and drop any earlier duplicate ``queued_command``."""
    ids = {
        value
        for value in (
            non_empty_str(record.get("uuid")),
            non_empty_str(record.get("promptId")),
        )
        if value is not None
    }
    state.user_ids.update(ids)
    message = record.get("message")
    blocks = (
        list_content_blocks(message.get("content")) if isinstance(message, dict) else []
    )
    norm_text = _normalize_blocks_text(blocks)
    if norm_text:
        state.user_parent_texts.add((parent_id, norm_text))
    if not state.queued_entries:
        return
    remaining: list[_QueuedEntry] = []
    for queued in state.queued_entries:
        matches_id = queued.source_uuid is not None and queued.source_uuid in ids
        matches_same = bool(norm_text) and (
            queued.norm_text == norm_text and queued.parent_id == parent_id
        )
        if matches_id or matches_same:
            _drop_queued_record(queued, state)
        else:
            remaining.append(queued)
    state.queued_entries = remaining


def _drop_queued_record(queued: _QueuedEntry, state: _ParseState) -> None:
    """Remove an earlier duplicate queued record and re-link its children."""
    state.redirects[queued.record_id] = queued.parent_id
    rebuilt: list[Record] = []
    for existing in state.records:
        if existing.header.id == queued.record_id:
            continue
        if existing.header.parent_id == queued.record_id:
            existing = replace(
                existing, header=replace(existing.header, parent_id=queued.parent_id)
            )
        rebuilt.append(existing)
    state.records = rebuilt


def _normalize_blocks_text(blocks: Sequence[Any]) -> str:
    """Return normalized whitespace-collapsed text across text blocks."""
    texts = [
        block["text"]
        for block in blocks
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    ]
    return " ".join(" ".join(texts).split())


def _is_queued_command(record: JsonObject) -> bool:
    """Return whether ``record`` is a ``queued_command`` attachment."""
    if record.get("type") != "attachment":
        return False
    attachment = record.get("attachment")
    return isinstance(attachment, dict) and attachment.get("type") == "queued_command"


def _is_skipped(record: JsonObject) -> bool:
    """Return whether the viewer leaves the record out of the conversation."""
    if record.get("isSidechain") is True or record.get("isMeta") is True:
        return True
    if _is_queued_command(record):
        return False
    kind = record.get("type")
    if isinstance(kind, str) and kind in _STATE_RECORD_TYPES:
        return True
    return kind == "system" and record.get("subtype") == "turn_duration"


def _read_origin(origin: Any) -> tuple[str | None, str | None]:
    """Return ``(origin_kind, origin_sender)`` from a Claude Code ``origin`` dict."""
    if not isinstance(origin, dict):
        return None, None
    kind = non_empty_str(origin.get("kind"))
    sender = non_empty_str(origin.get("name")) or non_empty_str(origin.get("from"))
    return kind, sender


def _read_queued_origin(
    record: JsonObject, attachment: JsonObject
) -> tuple[str | None, str | None]:
    """Return ``(origin_kind, origin_sender)`` for a ``queued_command`` attachment."""
    origin_kind, origin_sender = _read_origin(
        attachment.get("origin") or record.get("origin")
    )
    if origin_kind is None and attachment.get("commandMode") == "task-notification":
        origin_kind = "task-notification"
    return origin_kind, origin_sender


def _convert_record(
    record: JsonObject, tool_names: dict[Any, Any], header: RecordHeader
) -> list[Record]:
    """Return the typed records for one transcript line."""
    kind = record.get("type")
    if kind in ("user", "assistant"):
        return _convert_message(record, tool_names, header)
    if kind == "system":
        if record.get("subtype") == "compact_boundary":
            compact = record.get("compactMetadata")
            tokens = compact.get("preTokens") if isinstance(compact, dict) else None
            return [
                CompactionRecord(
                    header=header, summary=record.get("content"), tokens_before=tokens
                )
            ]
        return [
            CustomRecord(
                header=header,
                custom_type=record.get("subtype") or "system",
                raw=record.get("content"),
            )
        ]
    return [UnknownRecord(header=header, raw=record)]


def _convert_message(
    record: JsonObject, tool_names: dict[Any, Any], header: RecordHeader
) -> list[Record]:
    """Return user, assistant, or tool result records for a message record."""
    message = record.get("message")
    if not isinstance(message, dict):
        return [UnknownRecord(header=header, raw=record)]
    blocks = list_content_blocks(message.get("content"))
    if record.get("type") == "assistant":
        record_tool_names(blocks, tool_names)
        return [
            AssistantRecord(
                header=header,
                model=message.get("model"),
                parts=tuple(convert_content_block(block) for block in blocks),
            )
        ]
    origin_kind, origin_sender = _read_origin(record.get("origin"))
    return convert_user_blocks(
        blocks,
        tool_names,
        header,
        origin_kind=origin_kind,
        origin_sender=origin_sender,
    )


HARNESS = ClaudeCode()
