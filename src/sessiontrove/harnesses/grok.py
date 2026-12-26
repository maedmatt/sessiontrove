"""Grok harness.

Grok writes sessions in two layouts. The agent host stores transcripts under
``agent-host/projects/<project>/agent-transcripts/<id>/<id>.jsonl`` with
session metadata in ``agent-host/sessions/<id>/meta.json``. Earlier releases
wrote ``sessions/<directory>/<id>/chat_history.jsonl`` alongside
``summary.json``. When a session appears in both stores, the viewer lists the
agent-host transcript once.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sessiontrove.authors import classify_text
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
    chain_records,
    format_preview,
    iter_head_records,
    iter_json_lines,
    iter_sessions,
    list_subdirs,
    non_empty_str,
    read_json_file,
    real_dir,
    safe_convert,
    timestamp_from_epoch,
    unreadable_line_record,
    unwrap_prompt,
)
from sessiontrove.records import (
    AssistantRecord,
    Author,
    CustomRecord,
    Record,
    RecordHeader,
    Session,
    Transcript,
    UnknownRecord,
)

# Exclude lock and temporary files plus the rebuildable search index database.
_SESSION_EXCLUDES = (
    *TEMPORARY_PATTERNS,
    "session_search.sqlite",
    "session_search.sqlite-*",
)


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
        for session in iter_sessions(
            _list_session_files(store_dir),
            lambda item: _summarize(item[1], item[0], _read_meta(item[1], store_dir)),
        ):
            key_id = session.session_id or session.name or ""
            if key_id not in seen_ids:
                seen_ids.add(key_id)
                yield session

    def parse(self, session: Session) -> Transcript:
        meta = _read_meta(session.path)
        records: list[Record] = []
        tool_names: dict[Any, Any] = {}
        with open(session.path, encoding="utf-8", errors="replace") as handle:
            for number, line, record in iter_json_lines(handle):
                if record is None:
                    records.append(unreadable_line_record(number, line))
                else:
                    header = RecordHeader(
                        id=f"line-{number}",
                        timestamp=non_empty_str(record.get("timestamp")),
                    )
                    records.extend(
                        safe_convert(
                            lambda r=record, h=header: _convert_record(
                                r, tool_names, meta.model, h
                            ),
                            header,
                            record,
                        )
                    )
        return Transcript(
            agent=self.name,
            records=chain_records(records),
            session_id=meta.session_id
            or session.session_id
            or session.path.parent.name,
            title=meta.title or session.title,
            started=meta.started or session.started,
            cwd=meta.cwd or session.cwd,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _SessionMeta:
    """Session-level metadata loaded from ``meta.json`` or ``summary.json``."""

    session_id: str | None = None
    title: str | None = None
    started: str | None = None
    cwd: str | None = None
    model: str | None = None


def _list_session_files(store_dir: Path) -> list[tuple[str, Path]]:
    """Return ``(session_id, transcript_path)`` pairs, agent-host first."""
    files: list[tuple[str, Path]] = []
    for project in list_subdirs(real_dir(store_dir, "agent-host", "projects")):
        for session_dir in list_subdirs(real_dir(project, "agent-transcripts")):
            path = session_dir / f"{session_dir.name}.jsonl"
            if not path.is_symlink() and path.is_file():
                files.append((session_dir.name, path))
    for directory in list_subdirs(real_dir(store_dir, "sessions")):
        for session_dir in list_subdirs(directory):
            path = session_dir / "chat_history.jsonl"
            if not path.is_symlink() and path.is_file():
                files.append((session_dir.name, path))
    return files


def _summarize(path: Path, session_id: str, meta: _SessionMeta) -> Session | None:
    """Return the session row of one transcript file, or None when empty."""
    has_record = False
    preview = ""
    author: Author | None = None
    sender: str | None = None
    started = meta.started
    with open(path, encoding="utf-8", errors="replace") as handle:
        for record in iter_head_records(handle):
            if record is None:
                continue
            has_record = True
            if not isinstance(record, dict):
                continue
            started = started or non_empty_str(record.get("timestamp"))
            if author is None or not preview:
                found = _read_user_start(record)
                if found is not None:
                    msg_preview, msg_author, msg_sender = found
                    if author is None:
                        author, sender = msg_author, msg_sender
                    if not preview and msg_preview:
                        preview = msg_preview
            if preview and author is not None and started:
                break
    if not has_record:
        return None
    return Session(
        path=path,
        name=session_id,
        session_id=meta.session_id or session_id,
        title=meta.title,
        preview=preview,
        started=started,
        author=author,
        sender=sender,
        cwd=meta.cwd,
    )


def _read_user_start(record: JsonObject) -> tuple[str, Author, str | None] | None:
    """Return ``(preview, author, sender)`` from a non-system user record, else None."""
    if record.get("role") == "user" and isinstance(record.get("message"), dict):
        content = record["message"].get("content")
    elif record.get("type") == "user" and not record.get("synthetic_reason"):
        content = record.get("content")
    else:
        return None
    blocks = list_content_blocks(content)
    non_results = [
        block
        for block in blocks
        if not (isinstance(block, dict) and block.get("type") == "tool_result")
    ]
    if blocks and not non_results:
        return None
    texts = extract_block_texts(non_results)
    author, sender = classify_text("\n".join(filter(None, texts)))
    if author == "system":
        return None
    preview = next(
        (
            candidate
            for text in texts
            if (candidate := format_preview(unwrap_prompt(text, "user_query")))
        ),
        "",
    )
    return preview, author, sender


def _read_meta(path: Path, store_dir: Path | None = None) -> _SessionMeta:
    """Load sidecar metadata for a Grok transcript file."""
    if path.name == "chat_history.jsonl":
        data = read_json_file(path.parent / "summary.json")
        if not isinstance(data, dict):
            return _SessionMeta()
        info = data.get("info")
        info_dict = info if isinstance(info, dict) else {}
        return _SessionMeta(
            session_id=non_empty_str(info_dict.get("id")),
            title=non_empty_str(data.get("session_summary")),
            started=non_empty_str(data.get("created_at")),
            cwd=non_empty_str(info_dict.get("cwd")),
            model=non_empty_str(data.get("current_model_id")),
        )
    if store_dir is None:
        if len(path.parents) <= 5 or path.parents[4].name != "agent-host":
            return _SessionMeta()
        store_dir = path.parents[5]
    session_dir = real_dir(store_dir, "agent-host", "sessions", path.parent.name)
    data = read_json_file(session_dir / "meta.json") if session_dir else None
    if not isinstance(data, dict):
        return _SessionMeta()
    workspaces = data.get("workspacePaths")
    cwd = (
        next((item for item in workspaces if isinstance(item, str) and item), None)
        if isinstance(workspaces, list)
        else None
    )
    return _SessionMeta(
        session_id=non_empty_str(data.get("sessionId")),
        title=non_empty_str(data.get("title")),
        started=timestamp_from_epoch(data.get("createdAtMs"), milliseconds=True),
        cwd=cwd,
    )


def _convert_record(
    record: JsonObject,
    tool_names: dict[Any, Any],
    default_model: str | None,
    header: RecordHeader,
) -> list[Record]:
    """Return the typed records for one Grok transcript line."""
    message = record.get("message")
    if "role" in record and isinstance(message, dict):
        return _convert_message(
            record.get("role"), message, tool_names, default_model, header, record
        )
    kind = record.get("type")
    if kind == "system":
        return [
            CustomRecord(header=header, custom_type="system", raw=record.get("content"))
        ]
    if kind == "user" and record.get("synthetic_reason"):
        return [
            CustomRecord(
                header=header,
                custom_type=str(record["synthetic_reason"]),
                raw=record.get("content"),
            )
        ]
    if kind in ("user", "assistant"):
        return _convert_message(kind, record, tool_names, default_model, header, record)
    return [UnknownRecord(header=header, raw=record)]


def _convert_message(
    role: Any,
    message: JsonObject,
    tool_names: dict[Any, Any],
    default_model: str | None,
    header: RecordHeader,
    raw_record: JsonObject,
) -> list[Record]:
    """Return user, assistant, or tool result records for a message object."""
    blocks = list_content_blocks(message.get("content"))
    if role == "assistant":
        record_tool_names(blocks, tool_names)
        return [
            AssistantRecord(
                header=header,
                parts=tuple(convert_content_block(block) for block in blocks),
                model=non_empty_str(message.get("model")) or default_model,
            )
        ]
    if role == "user":
        return convert_user_blocks(blocks, tool_names, header)
    return [UnknownRecord(header=header, raw=raw_record)]


HARNESS = Grok()
