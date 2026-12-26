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
    build_context_items,
    follow_redirects,
    format_json,
    format_preview,
    format_tool_definitions,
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
    ContextItem,
    CustomRecord,
    Part,
    Record,
    RecordHeader,
    Session,
    SessionContext,
    TextPart,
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


# Attachments that hold bookkeeping of Claude Code and no text for the model.
_OTHER_ATTACHMENTS = frozenset(
    {
        "command_permissions",
        "credential_org",
        "deferred_tools_record",
        "thinking_drop",
    }
)
_ATTACHMENT_TEXT_KEYS = ("text", "content", "addedBlocks", "addedLines")

type _Origin = tuple[str | None, str | None]


@dataclass(slots=True)
class _QueuedEntry:
    """Tracking data for an emitted ``queued_command`` record used to deduplicate."""

    record_id: str
    parent_id: str | None
    ids: frozenset[str]
    origin: _Origin


@dataclass(slots=True)
class _UserEntry:
    """Tracking data for a kept ``user`` record so later duplicates preserve origin."""

    record_ids: tuple[str, ...]
    origin: _Origin


@dataclass(slots=True)
class _ParseState:
    """Mutable tree-linking and deduplication state for one transcript parse."""

    records: list[Record] = field(default_factory=list)
    redirects: dict[str, str | None] = field(default_factory=dict)
    tool_names: dict[Any, Any] = field(default_factory=dict)
    last_id: str | None = None
    users_by_id: dict[str, _UserEntry] = field(default_factory=dict)
    queued_by_id: dict[str, _QueuedEntry] = field(default_factory=dict)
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

    def context(self, session: Session) -> SessionContext:
        items: list[ContextItem] = []
        with open(session.path, encoding="utf-8", errors="replace") as handle:
            for _, _, record in iter_json_lines(handle):
                if record is not None:
                    timestamp = non_empty_str(record.get("timestamp"))
                    items += build_context_items(_read_context_texts(record), timestamp)
        return SessionContext(tuple(items))


def _read_context_texts(record: JsonObject) -> list[tuple[str, str]]:
    """Return ``(name, text)`` for each text that ``record`` adds to the context."""
    attachment = record.get("attachment")
    if _is_queued_command(record) and isinstance(attachment, dict):
        return _read_queued_texts(record, attachment)
    if record.get("type") == "attachment" and isinstance(attachment, dict):
        return _read_attachment_texts(attachment)
    message = record.get("message")
    if record.get("isMeta") is True and isinstance(message, dict):
        texts = extract_block_texts(message.get("content"))
        return [("message added by Claude Code", text) for text in texts]
    return []


def _read_queued_texts(
    record: JsonObject, attachment: JsonObject
) -> list[tuple[str, str]]:
    """Return the texts of a queued message, unless a person or agent wrote it."""
    texts = extract_block_texts(attachment.get("prompt"))
    kind, sender = _read_queued_origin(record, attachment)
    author, _ = classify_text("\n".join(texts), origin_kind=kind, origin_sender=sender)
    return [("notification", text) for text in texts] if author == "system" else []


def _read_attachment_texts(attachment: JsonObject) -> list[tuple[str, str]]:
    """Return ``(name, text)`` for each text in one attachment record."""
    kind = str(attachment.get("type"))
    if kind in _OTHER_ATTACHMENTS:
        return []
    if kind == "prompt_snapshot":
        prompt = ("system prompt", _join_text(attachment.get("systemPrompt")))
        return [prompt, *format_tool_definitions(attachment.get("tools"))]
    files = [attachment] if kind == "nested_memory" else attachment.get("files")
    if kind in ("instructions", "nested_memory") and isinstance(files, list):
        return [
            (f"instructions: {file.get('path')}", _join_text(file.get("content")))
            for file in files
            if isinstance(file, dict)
        ]
    name = kind.replace("_", " ")
    for key in _ATTACHMENT_TEXT_KEYS:
        if text := _join_text(attachment.get(key)):
            return [(name, text)]
    details = {key: value for key, value in attachment.items() if key != "type"}
    return [(name, format_json(details))]


def _join_text(value: Any) -> str:
    """Return the text of a string, a list of texts or blocks, or an object."""
    if isinstance(value, dict):
        value = value.get("content")
    if isinstance(value, list):
        blocks = [
            block.get("text") if isinstance(block, dict) else block for block in value
        ]
        return "\n\n".join(text for text in blocks if isinstance(text, str))
    return value if isinstance(value, str) else ""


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
    has_transcript_record = False
    state = _ParseState()
    with open(path, encoding="utf-8", errors="replace") as handle:
        for number, record in enumerate(
            iter_head_records(handle, _SUMMARY_LINES), start=1
        ):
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
            if record.get("type") == "user" or _is_queued_command(record):
                _append_record(record, number, state)
    if not has_transcript_record:
        return None
    author, sender, preview = _starter_and_preview(state.records)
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


def _starter_and_preview(
    records: Sequence[Record],
) -> tuple[Author | None, str | None, str]:
    """Return ``(author, sender, preview)`` from kept non-system user records."""
    author: Author | None = None
    sender: str | None = None
    preview = ""
    for entry in records:
        if not isinstance(entry, UserRecord) or entry.author == "system":
            continue
        if author is None:
            author, sender = entry.author, entry.sender
        if not preview:
            preview = _preview_from_parts(entry.parts)
        if author is not None and preview:
            break
    return author, sender, preview


def _preview_from_parts(parts: Sequence[Part]) -> str:
    """Return the first non-tag text preview from ``parts``, or ``""``."""
    for part in parts:
        if isinstance(part, TextPart) and part.text:
            candidate = format_preview(part.text)
            if candidate and not candidate.startswith("<"):
                return candidate
    return ""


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
    merged_origin: _Origin | None = None
    user_ids: frozenset[str] = frozenset()
    if record.get("type") == "user":
        user_ids = _user_explicit_ids(record)
        merged_origin = _deduplicate_against_user(record, user_ids, state)
        parent_id = follow_redirects(parent_id, state.redirects)
    emitted_ids: list[str] = []
    for entry in safe_convert(
        lambda: _convert_record(record, state.tool_names, header, merged_origin),
        header,
        record,
    ):
        linked = replace(entry, header=replace(entry.header, parent_id=parent_id))
        state.records.append(linked)
        emitted_ids.append(linked.header.id)
        parent_id = linked.header.id
        state.last_id = parent_id
    if record.get("type") == "user" and user_ids:
        origin = merged_origin or _read_origin(record.get("origin"))
        user_entry = _UserEntry(record_ids=tuple(emitted_ids), origin=origin)
        for uid in user_ids:
            state.users_by_id[uid] = user_entry
    if parent_id != header.id and record.get("uuid"):
        state.redirects[str(record["uuid"])] = parent_id


def _append_queued_command(
    record: JsonObject, number: int, parent: str | None, state: _ParseState
) -> None:
    """Emit a ``queued_command`` attachment once, merging origin on id match."""
    attachment = record["attachment"]
    queued_ids = _queued_explicit_ids(record, attachment)
    origin = _read_queued_origin(record, attachment)
    if _merge_duplicate_queued(queued_ids, origin, state):
        if record.get("uuid"):
            state.redirects[str(record["uuid"])] = parent
        return
    blocks = list_content_blocks(attachment.get("prompt"))
    parent_id = parent if "parentUuid" in record else state.last_id
    timestamp = non_empty_str(attachment.get("timestamp")) or non_empty_str(
        record.get("timestamp")
    )
    header = RecordHeader(
        id=str(record.get("uuid") or f"line-{number}"),
        parent_id=parent_id,
        timestamp=timestamp,
    )
    parts = tuple(convert_content_block(block) for block in blocks)
    entry: UserRecord = build_user_record(
        header, parts, origin_kind=origin[0], origin_sender=origin[1]
    )
    state.records.append(entry)
    state.last_id = entry.header.id
    queued = _QueuedEntry(
        record_id=entry.header.id,
        parent_id=entry.header.parent_id,
        ids=queued_ids,
        origin=origin,
    )
    state.queued_entries.append(queued)
    for qid in queued_ids:
        state.queued_by_id[qid] = queued


def _merge_duplicate_queued(
    queued_ids: frozenset[str], origin: _Origin, state: _ParseState
) -> bool:
    """Merge ``origin`` into an existing matching record and return whether matched."""
    for qid in queued_ids:
        if (existing_user := state.users_by_id.get(qid)) is not None:
            merged = _merge_origin(existing_user.origin, origin)
            if merged != existing_user.origin:
                existing_user.origin = merged
                _reclassify_user_records(existing_user.record_ids, merged, state)
            return True
        if (existing_queued := state.queued_by_id.get(qid)) is not None:
            merged = _merge_origin(existing_queued.origin, origin)
            if merged != existing_queued.origin:
                existing_queued.origin = merged
                _reclassify_user_records((existing_queued.record_id,), merged, state)
            return True
    return False


def _reclassify_user_records(
    record_ids: Sequence[str], origin: _Origin, state: _ParseState
) -> None:
    """Re-classify kept :class:`UserRecord` instances in ``state`` with ``origin``."""
    target_ids = frozenset(record_ids)
    for index, existing in enumerate(state.records):
        if isinstance(existing, UserRecord) and existing.header.id in target_ids:
            state.records[index] = build_user_record(
                existing.header,
                existing.parts,
                origin_kind=origin[0],
                origin_sender=origin[1],
            )


def _deduplicate_against_user(
    record: JsonObject, ids: frozenset[str], state: _ParseState
) -> _Origin:
    """Drop earlier queued duplicates matching ``ids`` and return the merged origin."""
    origin = _read_origin(record.get("origin"))
    if not ids or not state.queued_entries:
        return origin
    remaining: list[_QueuedEntry] = []
    for queued in state.queued_entries:
        if queued.ids & ids:
            origin = _merge_origin(origin, queued.origin)
            _drop_queued_record(queued, state)
        else:
            remaining.append(queued)
    state.queued_entries = remaining
    return origin


def _drop_queued_record(queued: _QueuedEntry, state: _ParseState) -> None:
    """Remove an earlier duplicate queued record and re-link its children."""
    for qid in queued.ids:
        state.queued_by_id.pop(qid, None)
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


def _user_explicit_ids(record: JsonObject) -> frozenset[str]:
    """Return explicit deduplication identifiers on a ``user`` record."""
    return frozenset(
        value
        for value in (
            non_empty_str(record.get("uuid")),
            non_empty_str(record.get("promptId")),
        )
        if value is not None
    )


def _queued_explicit_ids(record: JsonObject, attachment: JsonObject) -> frozenset[str]:
    """Return explicit deduplication identifiers on a ``queued_command`` record."""
    return frozenset(
        value
        for value in (
            non_empty_str(attachment.get("source_uuid")),
            non_empty_str(attachment.get("promptId")),
            non_empty_str(record.get("promptId")),
        )
        if value is not None
    )


def _merge_origin(kept: _Origin, dropped: _Origin) -> _Origin:
    """Preserve a known origin when two records with the same id merge."""
    kept_kind, kept_sender = kept
    dropped_kind, dropped_sender = dropped
    if kept_kind is None:
        return dropped_kind, dropped_sender
    if kept_kind == dropped_kind:
        return kept_kind, kept_sender or dropped_sender
    return kept_kind, kept_sender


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
    record: JsonObject,
    tool_names: dict[Any, Any],
    header: RecordHeader,
    origin_override: _Origin | None = None,
) -> list[Record]:
    """Return the typed records for one transcript line."""
    kind = record.get("type")
    if kind in ("user", "assistant"):
        return _convert_message(record, tool_names, header, origin_override)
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
    record: JsonObject,
    tool_names: dict[Any, Any],
    header: RecordHeader,
    origin_override: _Origin | None = None,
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
    origin_kind, origin_sender = (
        origin_override
        if origin_override is not None
        else _read_origin(record.get("origin"))
    )
    return convert_user_blocks(
        blocks,
        tool_names,
        header,
        origin_kind=origin_kind,
        origin_sender=origin_sender,
    )


HARNESS = ClaudeCode()
