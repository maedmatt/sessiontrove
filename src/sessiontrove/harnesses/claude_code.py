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
    list_content_blocks,
    record_tool_names,
)
from sessiontrove.harnesses._common import (
    follow_redirects,
    format_preview,
    iter_json_lines,
    list_files,
    list_subdirs,
    parse_json_line,
    real_dir,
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
_STATE_RECORD_TYPES = {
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
            ),
            Source(path=config_dir / "history.jsonl", target=Path("history.jsonl")),
        )

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        for path in _list_session_files(store_dir):
            session = _summarize(path)
            if session is not None:
                yield session

    def parse(self, session: Session) -> Transcript:
        transcript = _Transcript()
        with open(session.path, encoding="utf-8", errors="replace") as handle:
            for number, line, record in iter_json_lines(handle):
                transcript.add_line(number, line, record)
        return Transcript(
            agent=self.name,
            records=tuple(transcript.records),
            session_id=transcript.session_id,
            title=transcript.title,
            started=transcript.started,
            cwd=transcript.cwd,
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
    cwd = started = title = None
    preview = ""
    has_transcript_record = False
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for number, line in enumerate(handle, start=1):
                if number > _SUMMARY_LINES or (preview and title):
                    break
                record = parse_json_line(line)
                if record is None:
                    continue
                title = _read_title(record) or title
                if not record.get("sessionId") or not record.get("uuid"):
                    continue
                has_transcript_record = True
                cwd = cwd or record.get("cwd")
                started = started or record.get("timestamp")
                if not preview and record.get("type") == "user":
                    preview = _read_preview(record)
    except OSError:
        return None
    if not has_transcript_record:
        return None
    return Session(
        path=path,
        name=path.stem,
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
    content = message.get("content")
    texts: list[str] = [content] if isinstance(content, str) else []
    if isinstance(content, list):
        texts = [
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
    for text in texts:
        preview = format_preview(text)
        if preview and not preview.startswith(("<", "Caveat:")):
            return preview
    return ""


def _read_title(record: JsonObject) -> str | None:
    """Return the session title that a title or summary record carries."""
    kind = record.get("type")
    if kind == "custom-title":
        return record.get("customTitle")
    if kind == "ai-title":
        return record.get("aiTitle")
    if kind == "summary":
        return record.get("summary")
    return None


class _Transcript:
    """The viewer records of one transcript, built one line at a time."""

    def __init__(self) -> None:
        self.session_id: str | None = None
        self.started: str | None = None
        self.cwd: str | None = None
        self.title: str | None = None
        self.records: list[Record] = []
        self._redirects: dict[str, str | None] = {}
        self._tool_names: dict[Any, Any] = {}
        self._last_id: str | None = None

    # Methods.

    def add_line(self, number: int, line: str, record: JsonObject | None) -> None:
        """Add the record on line ``number`` of the transcript file."""
        if record is None:
            self._append(unreadable_line_record(number, line, self._last_id))
            return
        self.title = _read_title(record) or self.title
        if self.session_id is None and record.get("sessionId") and record.get("uuid"):
            self.session_id = record.get("sessionId")
            self.started = record.get("timestamp")
            self.cwd = record.get("cwd")
        parent = follow_redirects(record.get("parentUuid"), self._redirects)
        if _is_skipped(record):
            if record.get("uuid"):
                self._redirects[str(record["uuid"])] = parent
            return
        header = RecordHeader(
            id=str(record.get("uuid") or f"line-{number}"),
            parent_id=parent if "parentUuid" in record else self._last_id,
            timestamp=record.get("timestamp"),
        )
        parent_id = header.parent_id
        for entry in _convert_record(record, self._tool_names, header):
            linked = replace(entry, header=replace(entry.header, parent_id=parent_id))
            self._append(linked)
            parent_id = linked.header.id
        if parent_id != header.id and record.get("uuid"):
            self._redirects[str(record["uuid"])] = parent_id

    # Private methods.

    def _append(self, entry: Record) -> None:
        self.records.append(entry)
        self._last_id = entry.header.id


def _is_skipped(record: JsonObject) -> bool:
    """Return whether the viewer leaves the record out of the conversation."""
    if record.get("type") in _STATE_RECORD_TYPES:
        return True
    if record.get("isSidechain") is True or record.get("isMeta") is True:
        return True
    return record.get("type") == "system" and record.get("subtype") == "turn_duration"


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
