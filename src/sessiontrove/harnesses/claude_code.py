"""Claude Code harness.

Claude Code writes one transcript per session to
``projects/<project>/<session>.jsonl``. The records form a tree through
``uuid`` and ``parentUuid``. The viewer skips records that hold application
state. A record whose parent was skipped is attached to the nearest parent that
is shown.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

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
    CompactionRecord,
    CustomRecord,
    Record,
    RecordHeader,
    Session,
    Transcript,
    UnknownRecord,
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
        records: list[Record] = []
        redirects: dict[str, str | None] = {}
        tool_names: dict[Any, Any] = {}
        last_id: str | None = None
        with open(session.path, encoding="utf-8", errors="replace") as handle:
            for number, line, record in iter_json_lines(handle):
                if record is None:
                    entry = unreadable_line_record(number, line, last_id)
                    records.append(entry)
                    last_id = entry.header.id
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
                last_id = _append_record(
                    record, number, last_id, redirects, tool_names, records
                )
        return Transcript(
            agent=self.name,
            records=tuple(records),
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
            if not preview and record.get("type") == "user":
                preview = _read_preview(record)
    if not has_transcript_record:
        return None
    return Session(
        path=path,
        name=path.stem,
        session_id=session_id,
        cwd=cwd,
        started=started,
        title=title,
        preview=preview,
    )


def _read_preview(record: JsonObject) -> str:
    """Return the first text of a user record that the user typed, or ``""``."""
    message = record.get("message")
    if not isinstance(message, dict):
        return ""
    for text in extract_block_texts(message.get("content")):
        preview = format_preview(text)
        if preview and not preview.startswith(("<", "Caveat:")):
            return preview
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


def _append_record(
    record: JsonObject,
    number: int,
    last_id: str | None,
    redirects: dict[str, str | None],
    tool_names: dict[Any, Any],
    records: list[Record],
) -> str | None:
    """Convert one parsed record, update ``redirects`` and ``records``, return tip."""
    parent = follow_redirects(record.get("parentUuid"), redirects)
    if _is_skipped(record):
        if record.get("uuid"):
            redirects[str(record["uuid"])] = parent
        return last_id
    header = RecordHeader(
        id=str(record.get("uuid") or f"line-{number}"),
        parent_id=parent if "parentUuid" in record else last_id,
        timestamp=non_empty_str(record.get("timestamp")),
    )
    parent_id = header.parent_id
    for entry in safe_convert(
        lambda: _convert_record(record, tool_names, header), header, record
    ):
        linked = replace(entry, header=replace(entry.header, parent_id=parent_id))
        records.append(linked)
        parent_id = linked.header.id
        last_id = parent_id
    if parent_id != header.id and record.get("uuid"):
        redirects[str(record["uuid"])] = parent_id
    return last_id


def _is_skipped(record: JsonObject) -> bool:
    """Return whether the viewer leaves the record out of the conversation."""
    kind = record.get("type")
    if isinstance(kind, str) and kind in _STATE_RECORD_TYPES:
        return True
    if record.get("isSidechain") is True or record.get("isMeta") is True:
        return True
    return kind == "system" and record.get("subtype") == "turn_duration"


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
    return convert_user_blocks(blocks, tool_names, header)


HARNESS = ClaudeCode()
