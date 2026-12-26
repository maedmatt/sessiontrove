"""Claude Code harness.

Claude Code writes one transcript per session to
``projects/<project>/<session>.jsonl``. The records form a tree through
``uuid`` and ``parentUuid``. The viewer skips records that hold application
state. A record whose parent was skipped is attached to the nearest parent that
is shown.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from sessiontrove.harness import (
    Harness,
    Host,
    JsonObject,
    Source,
    list_machine_dirs,
)
from sessiontrove.harnesses._jsonl import parse_json_line
from sessiontrove.records import (
    AssistantRecord,
    CompactionRecord,
    CustomRecord,
    ImagePart,
    Part,
    Record,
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

_SUMMARY_LINES = 300
_PREVIEW_CHARS = 160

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

    def find(self, root: Path) -> list[Session]:
        root = Path(os.path.abspath(root))
        found: list[Session] = []
        for machine, base in list_machine_dirs(root):
            projects = base / "claude-code" / "projects"
            if (base / "claude-code").is_symlink() or projects.is_symlink():
                continue
            if not projects.is_dir():
                continue
            for path in _list_session_files(projects):
                session = _summarize(path)
                if session is None:
                    continue
                found.append(
                    replace(
                        session,
                        agent=self.name,
                        machine=machine,
                        id=path.relative_to(root).as_posix(),
                    )
                )
        return found

    def parse(self, session: Session) -> Transcript:
        transcript = _Transcript()
        with open(session.path, encoding="utf-8", errors="replace") as handle:
            for number, line in enumerate(handle, start=1):
                line = line.strip()
                if line:
                    transcript.add_line(number, line)
        return Transcript(
            agent=self.name,
            records=tuple(transcript.records),
            session_id=transcript.session_id,
            title=transcript.title,
            started=transcript.started,
            cwd=transcript.cwd,
            version=transcript.version,
        )


class _Transcript:
    """The viewer records of one transcript, built one line at a time."""

    def __init__(self) -> None:
        self.session_id: str | None = None
        self.started: str | None = None
        self.cwd: str | None = None
        self.version: str | None = None
        self.title: str | None = None
        self.records: list[Record] = []
        self._redirects: dict[Any, Any] = {}
        self._tool_names: dict[Any, Any] = {}
        self._last_id: str | None = None

    # Methods.

    def add_line(self, number: int, line: str) -> None:
        """Add the record on line ``number`` of the transcript file."""
        record = parse_json_line(line)
        if record is None:
            self._append(
                UnknownRecord(
                    id=f"line-{number}",
                    parent_id=self._last_id,
                    timestamp=None,
                    raw=line,
                )
            )
            return
        self.title = _read_title(record) or self.title
        if self.session_id is None and record.get("sessionId") and record.get("uuid"):
            self.session_id = record.get("sessionId")
            self.started = record.get("timestamp")
            self.cwd = record.get("cwd")
            self.version = record.get("version")
        parent = record.get("parentUuid")
        while parent in self._redirects:
            parent = self._redirects[parent]
        if _is_skipped(record):
            if record.get("uuid"):
                self._redirects[record["uuid"]] = parent
            return
        record_id = str(record.get("uuid") or f"line-{number}")
        parent_id = parent if "parentUuid" in record else self._last_id
        timestamp = record.get("timestamp")
        entry = _convert_record(
            record, self._tool_names, record_id, parent_id, timestamp
        )
        self._append(entry)

    # Private methods.

    def _append(self, entry: Record) -> None:
        self.records.append(entry)
        self._last_id = entry.id


def _list_session_files(projects: Path) -> list[Path]:
    """Return the transcript files directly inside each project directory."""
    files: list[Path] = []
    for project in sorted(projects.iterdir()):
        if project.is_symlink() or not project.is_dir():
            continue
        for path in sorted(project.iterdir()):
            if (
                path.name.endswith(".jsonl")
                and not path.is_symlink()
                and path.is_file()
            ):
                files.append(path)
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
        size = path.stat().st_size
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
        size=size,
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
        text = " ".join(text.split())
        if text and not text.startswith("<") and not text.startswith("Caveat:"):
            return text[:_PREVIEW_CHARS]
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


def _is_skipped(record: JsonObject) -> bool:
    """Return whether the viewer leaves the record out of the conversation."""
    if record.get("type") in _STATE_RECORD_TYPES:
        return True
    if record.get("isSidechain") is True or record.get("isMeta") is True:
        return True
    return record.get("type") == "system" and record.get("subtype") == "turn_duration"


def _convert_record(
    record: JsonObject,
    tool_names: dict[Any, Any],
    record_id: str,
    parent_id: str | None,
    timestamp: str | None,
) -> Record:
    """Return the typed record for one transcript line.

    Args:
      record: Transcript record.
      tool_names: Tool name by tool call id. Assistant records add to it, and
        tool results read from it.
    """
    kind = record.get("type")
    if kind in ("user", "assistant"):
        return _convert_message(record, tool_names, record_id, parent_id, timestamp)
    if kind == "system":
        if record.get("subtype") == "compact_boundary":
            compact = record.get("compactMetadata")
            tokens = compact.get("preTokens") if isinstance(compact, dict) else None
            return CompactionRecord(
                id=record_id,
                parent_id=parent_id,
                timestamp=timestamp,
                summary=record.get("content"),
                tokens_before=tokens,
            )
        return CustomRecord(
            id=record_id,
            parent_id=parent_id,
            timestamp=timestamp,
            custom_type=record.get("subtype") or "system",
            raw=record.get("content"),
        )
    return UnknownRecord(
        id=record_id, parent_id=parent_id, timestamp=timestamp, raw=record
    )


def _convert_message(
    record: JsonObject,
    tool_names: dict[Any, Any],
    record_id: str,
    parent_id: str | None,
    timestamp: str | None,
) -> Record:
    """Return a user, assistant, or tool result record for a message record."""
    message = record.get("message")
    if not isinstance(message, dict):
        return UnknownRecord(
            id=record_id, parent_id=parent_id, timestamp=timestamp, raw=record
        )
    content = message.get("content")
    blocks = content if isinstance(content, list) else []
    if isinstance(content, str):
        blocks = [{"type": "text", "text": content}]
    if record.get("type") == "assistant":
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                tool_names[block.get("id")] = block.get("name")
        usage = message.get("usage")
        return AssistantRecord(
            id=record_id,
            parent_id=parent_id,
            timestamp=timestamp,
            model=message.get("model"),
            stop_reason=message.get("stop_reason"),
            usage=usage if isinstance(usage, dict) else None,
            parts=tuple(_convert_part(block) for block in blocks),
        )
    results = [
        block
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    if not results:
        return UserRecord(
            id=record_id,
            parent_id=parent_id,
            timestamp=timestamp,
            parts=tuple(_convert_part(block) for block in blocks),
        )
    parts: list[Part] = []
    for block in blocks:
        if block in results:
            parts += _convert_result(block)
        else:
            parts.append(_convert_part(block))
    return ToolResultRecord(
        id=record_id,
        parent_id=parent_id,
        timestamp=timestamp,
        tool_name=tool_names.get(results[0].get("tool_use_id")),
        is_error=any(block.get("is_error") for block in results),
        parts=tuple(parts),
    )


def _convert_result(block: JsonObject) -> list[Part]:
    """Return the viewer parts for the content of one ``tool_result`` block."""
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
    if kind == "thinking":
        return ThinkingPart(text=block.get("thinking"))
    if kind == "tool_use":
        return ToolCallPart(name=block.get("name"), arguments=block.get("input"))
    if kind == "image":
        source = block.get("source")
        if isinstance(source, dict) and source.get("type") == "base64":
            return ImagePart(
                mime_type=source.get("media_type"), data=source.get("data")
            )
    return UnknownPart(raw=block)


HARNESS = ClaudeCode()
