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
from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from sessiontrove.harness import Harness, Host, JsonObject, Source
from sessiontrove.harnesses._common import (
    format_preview,
    list_files,
    read_json_file,
    real_dir,
)
from sessiontrove.records import (
    AssistantRecord,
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
    UserRecord,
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

        ledger = _index_usage_ledger(thread)
        tool_names: dict[Any, Any] = {}
        records: list[Record] = []
        last_id: str | None = None
        for index, message in enumerate(thread["messages"]):
            for entry in _convert_message(message, index, tool_names, ledger):
                chained = replace(
                    entry, header=replace(entry.header, parent_id=last_id)
                )
                records.append(chained)
                last_id = chained.header.id

        thread_id = thread.get("id")
        title = thread.get("title")
        return Transcript(
            agent=self.name,
            records=tuple(records),
            session_id=thread_id if isinstance(thread_id, str) else session.path.stem,
            title=title if isinstance(title, str) and title else None,
            started=_read_started(thread),
            cwd=_read_cwd(thread),
            version=_read_version(thread),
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
    try:
        size = path.stat().st_size
    except OSError:
        return None
    thread_id = thread.get("id")
    title = thread.get("title")
    return Session(
        path=path,
        name=path.stem,
        session_id=thread_id if isinstance(thread_id, str) else path.stem,
        title=title if isinstance(title, str) and title else None,
        preview=_read_preview(messages),
        started=_read_started(thread),
        cwd=_read_cwd(thread),
        size=size,
    )


def _read_preview(messages: list[Any]) -> str:
    """Return the first text that the user typed, or ``""``."""
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        for block in _list_blocks(message.get("content")):
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                preview = format_preview(text) if isinstance(text, str) else ""
                if preview:
                    return preview
    return ""


def _read_started(thread: JsonObject) -> str | None:
    """Return the ISO 8601 thread start time from ``created`` or first prompt."""
    started = _to_timestamp_ms(thread.get("created"))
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
    uri = trees[0].get("uri")
    if not isinstance(uri, str) or not uri:
        return None
    if uri.startswith("file://"):
        parsed = urlsplit(uri)
        return unquote(parsed.path) or None
    return uri


def _read_version(thread: JsonObject) -> str | None:
    """Return the Amp client version from ``env.initial.platform``."""
    env = thread.get("env")
    initial = env.get("initial") if isinstance(env, dict) else None
    platform = initial.get("platform") if isinstance(initial, dict) else None
    version = platform.get("clientVersion") if isinstance(platform, dict) else None
    return version if isinstance(version, str) and version else None


def _index_usage_ledger(thread: JsonObject) -> dict[Any, JsonObject]:
    """Return ``usageLedger.events`` indexed by ``toMessageId``."""
    ledger = thread.get("usageLedger")
    events = ledger.get("events") if isinstance(ledger, dict) else None
    if not isinstance(events, list):
        return {}
    indexed: dict[Any, JsonObject] = {}
    for event in events:
        if isinstance(event, dict) and event.get("toMessageId") is not None:
            indexed[event["toMessageId"]] = event
    return indexed


def _convert_message(
    message: Any,
    index: int,
    tool_names: dict[Any, Any],
    ledger: dict[Any, JsonObject],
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
        return _convert_user(message, tool_names, header)
    if role == "assistant":
        event = ledger.get(raw_id) if raw_id is not None else None
        return [_convert_assistant(message, tool_names, event, record_id)]
    return [UnknownRecord(header=RecordHeader(id=record_id), raw=message)]


def _convert_user(
    message: JsonObject, tool_names: dict[Any, Any], header: RecordHeader
) -> list[Record]:
    """Return user or tool-result records for one user message."""
    blocks = _list_blocks(message.get("content"))
    results = [
        block
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    if not results:
        parts = tuple(_convert_part(block) for block in blocks)
        return [UserRecord(header=header, parts=parts)]

    records: list[Record] = []
    other_parts: list[Part] = []
    for block in blocks:
        if block in results:
            result_id = (
                header.id if len(results) == 1 else f"{header.id}-{len(records)}"
            )
            result_header = replace(header, id=result_id)
            records.append(_convert_tool_result(block, tool_names, result_header))
        else:
            other_parts.append(_convert_part(block))
    if other_parts:
        records.append(
            UserRecord(
                header=replace(header, id=f"{header.id}-text"),
                parts=tuple(other_parts),
            )
        )
    return records


def _convert_assistant(
    message: JsonObject,
    tool_names: dict[Any, Any],
    ledger_event: JsonObject | None,
    record_id: str,
) -> AssistantRecord:
    """Return an assistant record with model, stop reason, usage, and parts."""
    blocks = _list_blocks(message.get("content"))
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "tool_use":
            tool_names[block.get("id")] = block.get("name")
    usage = message.get("usage")
    usage_dict = usage if isinstance(usage, dict) else None
    model, timestamp, resolved_usage = _read_assistant_usage(usage_dict, ledger_event)
    return AssistantRecord(
        header=RecordHeader(id=record_id, timestamp=timestamp),
        parts=tuple(_convert_part(block) for block in blocks),
        model=model,
        stop_reason=_read_stop_reason(message),
        usage=resolved_usage,
    )


def _convert_tool_result(
    block: JsonObject, tool_names: dict[Any, Any], header: RecordHeader
) -> ToolResultRecord:
    """Return a tool-result record for an Amp ``tool_result`` content block."""
    call_id = block.get("toolUseID") or block.get("tool_use_id")
    tool_name = tool_names.get(call_id)
    run = block.get("run")
    if isinstance(run, dict):
        parts, is_error = _convert_run_result(run)
        return ToolResultRecord(
            header=header,
            tool_name=tool_name if isinstance(tool_name, str) else None,
            is_error=is_error,
            parts=parts,
        )
    return ToolResultRecord(
        header=header,
        tool_name=tool_name if isinstance(tool_name, str) else None,
        is_error=bool(block.get("is_error")),
        parts=_convert_result_content(block.get("content")),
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


def _convert_result_content(content: Any) -> tuple[Part, ...]:
    """Return parts for an Anthropic-style ``tool_result.content`` field."""
    if isinstance(content, str):
        return (TextPart(text=content),)
    if isinstance(content, list):
        return tuple(_convert_part(inner) for inner in content)
    return ()


def _convert_part(block: Any) -> Part:
    """Return the viewer part for one content block of an Amp message."""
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
        if isinstance(source, dict):
            mime = source.get("mediaType") or source.get("media_type")
            return ImagePart(
                mime_type=mime if isinstance(mime, str) else None,
                data=source.get("data")
                if isinstance(source.get("data"), str)
                else None,
            )
    return UnknownPart(raw=block)


def _list_blocks(content: Any) -> list[Any]:
    """Return message content as a list of blocks. A string becomes one text block."""
    if isinstance(content, list):
        return content
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return []


def _read_user_timestamp(message: JsonObject) -> str | None:
    """Return the ISO 8601 timestamp from ``meta.sentAt``, or None."""
    meta = message.get("meta")
    sent_at = meta.get("sentAt") if isinstance(meta, dict) else None
    return _to_timestamp_ms(sent_at)


def _read_assistant_usage(
    usage: JsonObject | None, ledger_event: JsonObject | None
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Return ``(model, timestamp, usage)`` from message usage or ledger."""
    model = None
    timestamp = None
    if usage is not None:
        raw_model = usage.get("model")
        model = raw_model if isinstance(raw_model, str) else None
        timestamp = _to_timestamp_ms(usage.get("timestamp"))
    if ledger_event is not None:
        if model is None and isinstance(ledger_event.get("model"), str):
            model = ledger_event["model"]
        if timestamp is None:
            timestamp = _to_timestamp_ms(ledger_event.get("timestamp"))
    resolved = usage
    if resolved is None and ledger_event is not None:
        tokens = ledger_event.get("tokens")
        resolved = dict(tokens) if isinstance(tokens, dict) else None
    return model, timestamp, resolved


def _read_stop_reason(message: JsonObject) -> str | None:
    """Return the stop reason from Amp's ``state`` object or direct fields."""
    state = message.get("state")
    if isinstance(state, dict):
        kind = state.get("type")
        if kind == "complete":
            reason = state.get("stopReason")
            return reason if isinstance(reason, str) else None
        if kind == "cancelled":
            return "cancelled"
        return None
    direct = message.get("stop_reason") or message.get("stopReason")
    return direct if isinstance(direct, str) else None


def _to_timestamp_ms(value: Any) -> str | None:
    """Return an ISO 8601 UTC timestamp for a Unix time in milliseconds or string."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(value / 1000, UTC).isoformat()
        except OverflowError, OSError, ValueError:
            return None
    return value if isinstance(value, str) else None


HARNESS = Amp()
