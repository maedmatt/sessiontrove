"""Amp harness.

Amp stores each local thread as a JSON file at ``threads/T-<uuid>.json`` with
metadata at the top level and an ordered ``messages`` list of Anthropic-style
user and assistant turns. Tool calls live in assistant ``tool_use`` blocks and
their outputs live in subsequent user ``tool_result`` blocks paired by
``toolUseID``.

On Linux, Amp stores data under ``$XDG_DATA_HOME/amp`` (default
``~/.local/share/amp``). On macOS and Windows it ignores ``XDG_DATA_HOME`` and
always uses ``~/.local/share/amp``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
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
    chain_records,
    file_uri_to_path,
    format_preview,
    list_files,
    non_empty_str,
    read_json_file,
    real_dir,
    timestamp_from_ms,
)
from sessiontrove.records import (
    AssistantRecord,
    Part,
    Record,
    RecordHeader,
    Session,
    TextPart,
    ToolResultRecord,
    Transcript,
    UnknownPart,
    UnknownRecord,
)


class Amp(Harness):
    """Thread JSON files and prompt history of Amp."""

    name = "amp"

    def sources(self, host: Host) -> Sequence[Source]:
        default_data = host.home / ".local/share"
        if host.platform in ("darwin", "win32"):
            data_home = default_data
        else:
            data_home = host.resolve_directory("XDG_DATA_HOME", default_data)
        data_dir = data_home / "amp"
        return (
            Source(
                path=data_dir / "threads",
                target=Path("threads"),
                patterns=("*.json",),
            ),
            Source(path=data_dir / "history.jsonl", target=Path("history.jsonl")),
        )

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        for path in _list_session_files(store_dir):
            session = _summarize(path)
            if session is not None:
                yield session

    def parse(self, session: Session) -> Transcript:
        if session.path.is_symlink() or not session.path.is_file():
            raise OSError(f"cannot read {session.path}")
        thread = read_json_file(session.path)
        if not isinstance(thread, dict) or not isinstance(thread.get("messages"), list):
            raise OSError(f"cannot read thread {session.path}")

        tool_names: dict[Any, Any] = {}
        records: list[Record] = []
        for index, message in enumerate(thread["messages"]):
            records.extend(_convert_message(message, index, tool_names))

        return Transcript(
            agent=self.name,
            records=chain_records(records),
            session_id=non_empty_str(thread.get("id")) or session.path.stem,
            title=non_empty_str(thread.get("title")),
            started=_read_started(thread),
            cwd=_read_cwd(thread),
        )


def _list_session_files(store_dir: Path) -> list[Path]:
    """Return thread JSON files directly inside ``threads/``."""
    return list_files(
        real_dir(store_dir, "threads"), suffixes=(".json",), recursive=False
    )


def _summarize(path: Path) -> Session | None:
    """Return the session row of one Amp thread file, or None to skip it."""
    thread = read_json_file(path)
    if not isinstance(thread, dict):
        return None
    messages = thread.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    return Session(
        path=path,
        name=path.stem,
        session_id=non_empty_str(thread.get("id")) or path.stem,
        title=non_empty_str(thread.get("title")),
        preview=_read_preview(messages),
        started=_read_started(thread),
        cwd=_read_cwd(thread),
    )


def _read_preview(messages: list[Any]) -> str:
    """Return the first text that the user typed, or ``""``."""
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        for block in list_content_blocks(message.get("content")):
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                preview = format_preview(text) if isinstance(text, str) else ""
                if preview:
                    return preview
    return ""


def _read_started(thread: JsonObject) -> str | None:
    """Return the ISO 8601 thread start time from ``created`` or first prompt."""
    started = timestamp_from_ms(thread.get("created"))
    if started is not None:
        return started
    messages = thread.get("messages")
    if not isinstance(messages, list):
        return None
    for message in messages:
        if not isinstance(message, dict):
            continue
        timestamp = _read_user_timestamp(message)
        if timestamp is not None:
            return timestamp
    return None


def _read_cwd(thread: JsonObject) -> str | None:
    """Return the workspace path from ``env.initial.trees[0].uri``."""
    env = thread.get("env")
    initial = env.get("initial") if isinstance(env, dict) else None
    trees = initial.get("trees") if isinstance(initial, dict) else None
    if not isinstance(trees, list) or not trees or not isinstance(trees[0], dict):
        return None
    return file_uri_to_path(trees[0].get("uri"))


def _convert_message(
    message: Any,
    index: int,
    tool_names: dict[Any, Any],
) -> list[Record]:
    """Return the viewer records for one entry in ``messages``."""
    fallback_id = f"msg-{index}"
    if not isinstance(message, dict):
        return [UnknownRecord(header=RecordHeader(id=fallback_id), raw=message)]
    raw_id = message.get("messageId")
    record_id = str(raw_id) if raw_id is not None else fallback_id
    role = message.get("role")
    if role == "user":
        header = RecordHeader(id=record_id, timestamp=_read_user_timestamp(message))
        blocks = list_content_blocks(message.get("content"))
        return convert_user_blocks(
            blocks, tool_names, header, convert_tool_result=_convert_tool_result
        )
    if role == "assistant":
        return [_convert_assistant(message, tool_names, record_id)]
    return [UnknownRecord(header=RecordHeader(id=record_id), raw=message)]


def _convert_assistant(
    message: JsonObject,
    tool_names: dict[Any, Any],
    record_id: str,
) -> AssistantRecord:
    """Return an assistant record with model, timestamp, and parts."""
    blocks = list_content_blocks(message.get("content"))
    record_tool_names(blocks, tool_names)
    usage = message.get("usage")
    model = non_empty_str(usage.get("model")) if isinstance(usage, dict) else None
    timestamp = (
        timestamp_from_ms(usage.get("timestamp")) if isinstance(usage, dict) else None
    )
    return AssistantRecord(
        header=RecordHeader(id=record_id, timestamp=timestamp),
        parts=tuple(convert_content_block(block) for block in blocks),
        model=model,
    )


def _convert_tool_result(
    block: JsonObject, tool_names: Mapping[Any, Any], header: RecordHeader
) -> ToolResultRecord:
    """Return a tool-result record for an Amp ``tool_result`` content block."""
    tool_name = non_empty_str(tool_names.get(block.get("toolUseID")))
    run = block.get("run")
    if not isinstance(run, dict):
        return ToolResultRecord(
            header=header,
            tool_name=tool_name,
            is_error=False,
            parts=(UnknownPart(raw=block),),
        )
    parts, is_error = _convert_run_result(run)
    return ToolResultRecord(
        header=header, tool_name=tool_name, is_error=is_error, parts=parts
    )


def _convert_run_result(run: JsonObject) -> tuple[tuple[Part, ...], bool]:
    """Return ``(parts, is_error)`` for an Amp ``tool_result.run`` payload."""
    status = run.get("status")
    if status == "done":
        result = run.get("result")
        if result is None:
            return (), False
        text = result if isinstance(result, str) else json.dumps(result, indent=2)
        return (TextPart(text=text),), False
    if status == "error":
        return (TextPart(text=_format_run_error(run.get("error"))),), True
    if status in ("cancelled", "rejected-by-user"):
        reason = run.get("reason")
        fallback = "cancelled" if status == "cancelled" else "rejected by user"
        text = reason if isinstance(reason, str) and reason else fallback
        return (TextPart(text=text),), True
    return (TextPart(text=json.dumps(run, indent=2)),), False


def _format_run_error(error: Any) -> str:
    """Return human-readable text for a failed tool run's ``error`` field."""
    if isinstance(error, str):
        return error
    if isinstance(error, dict):
        message = error.get("message")
        return message if isinstance(message, str) else json.dumps(error, indent=2)
    return "Tool call failed"


def _read_user_timestamp(message: JsonObject) -> str | None:
    """Return the ISO 8601 timestamp from ``meta.sentAt``, or None."""
    meta = message.get("meta")
    sent_at = meta.get("sentAt") if isinstance(meta, dict) else None
    return timestamp_from_ms(sent_at)


HARNESS = Amp()
