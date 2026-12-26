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
    chain_records,
    file_uri_to_path,
    format_preview,
    iter_sessions,
    list_files,
    non_empty_str,
    read_json_file,
    real_dir,
    safe_convert,
    timestamp_from_epoch,
)
from sessiontrove.records import (
    AssistantRecord,
    Author,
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
            Source(
                path=data_dir / "history.jsonl",
                target=Path("history.jsonl"),
                is_file=True,
            ),
        )

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        threads = real_dir(store_dir, "threads")
        return iter_sessions(
            list_files(threads, suffixes=(".json",), recursive=False), _summarize
        )

    def parse(self, session: Session) -> Transcript:
        thread = read_json_file(session.path)
        if not isinstance(thread, dict) or not isinstance(thread.get("messages"), list):
            raise OSError(f"cannot read thread {session.path}")

        tool_names: dict[Any, Any] = {}
        records: list[Record] = []
        for index, message in enumerate(thread["messages"]):
            fallback = RecordHeader(id=f"msg-{index}")
            records.extend(
                safe_convert(
                    lambda m=message, i=index: _convert_message(m, i, tool_names),
                    fallback,
                    message,
                )
            )

        return Transcript(
            agent=self.name,
            records=chain_records(records),
            session_id=non_empty_str(thread.get("id")) or session.path.stem,
            title=non_empty_str(thread.get("title")),
            started=timestamp_from_epoch(thread.get("created"), milliseconds=True),
            cwd=_read_cwd(thread),
        )


def _summarize(path: Path) -> Session | None:
    """Return the session row of one Amp thread file, or None to skip it."""
    thread = read_json_file(path)
    if not isinstance(thread, dict):
        return None
    messages = thread.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    preview, author, sender = _read_preview(messages)
    return Session(
        path=path,
        name=path.stem,
        session_id=non_empty_str(thread.get("id")) or path.stem,
        title=non_empty_str(thread.get("title")),
        preview=preview,
        started=timestamp_from_epoch(thread.get("created"), milliseconds=True),
        author=author,
        sender=sender,
        cwd=_read_cwd(thread),
    )


def _read_preview(messages: list[Any]) -> tuple[str, Author | None, str | None]:
    """Return ``(preview, author, sender)`` from the first non-system user turns."""
    author: Author | None = None
    sender: str | None = None
    preview = ""
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        blocks = list_content_blocks(message.get("content"))
        non_results = [
            block
            for block in blocks
            if not (isinstance(block, dict) and block.get("type") == "tool_result")
        ]
        if blocks and not non_results:
            continue
        texts = extract_block_texts(non_results)
        msg_author, msg_sender = classify_text("\n".join(filter(None, texts)))
        if msg_author == "system":
            continue
        if author is None:
            author, sender = msg_author, msg_sender
        if not preview:
            preview = next(
                (p for text in texts if (p := format_preview(text))),
                "",
            )
        if author is not None and preview:
            break
    return preview, author, sender


def _read_cwd(thread: JsonObject) -> str | None:
    """Return the workspace path from ``env.initial.trees[0].uri``."""
    env = thread.get("env")
    initial = env.get("initial") if isinstance(env, dict) else None
    trees = initial.get("trees") if isinstance(initial, dict) else None
    if not isinstance(trees, list) or not trees or not isinstance(trees[0], dict):
        return None
    return file_uri_to_path(trees[0].get("uri"))


def _convert_message(
    message: Any, index: int, tool_names: dict[Any, Any]
) -> list[Record]:
    """Return the viewer records for one entry in ``messages``."""
    fallback_id = f"msg-{index}"
    if not isinstance(message, dict):
        return [UnknownRecord(header=RecordHeader(id=fallback_id), raw=message)]
    raw_id = message.get("messageId")
    record_id = str(raw_id) if raw_id is not None else fallback_id
    role = message.get("role")
    blocks = list_content_blocks(message.get("content"))
    if role == "user":
        meta = message.get("meta")
        sent_at = meta.get("sentAt") if isinstance(meta, dict) else None
        header = RecordHeader(
            id=record_id, timestamp=timestamp_from_epoch(sent_at, milliseconds=True)
        )
        return convert_user_blocks(
            blocks, tool_names, header, convert_tool_result=_convert_tool_result
        )
    if role == "assistant":
        record_tool_names(blocks, tool_names)
        usage = message.get("usage")
        model = non_empty_str(usage.get("model")) if isinstance(usage, dict) else None
        timestamp = (
            timestamp_from_epoch(usage.get("timestamp"), milliseconds=True)
            if isinstance(usage, dict)
            else None
        )
        return [
            AssistantRecord(
                header=RecordHeader(id=record_id, timestamp=timestamp),
                parts=tuple(convert_content_block(block) for block in blocks),
                model=model,
            )
        ]
    return [UnknownRecord(header=RecordHeader(id=record_id), raw=message)]


def _convert_tool_result(
    block: JsonObject, tool_names: Mapping[Any, Any], header: RecordHeader
) -> ToolResultRecord:
    """Return a tool-result record for an Amp ``tool_result`` content block."""
    call_id = non_empty_str(block.get("toolUseID"))
    tool_name = non_empty_str(tool_names.get(call_id)) if call_id is not None else None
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
        error = run.get("error")
        if isinstance(error, str):
            text = error
        elif isinstance(error, dict):
            text = non_empty_str(error.get("message")) or json.dumps(error, indent=2)
        else:
            text = "Tool call failed"
        return (TextPart(text=text),), True
    if status in ("cancelled", "rejected-by-user"):
        fallback = "cancelled" if status == "cancelled" else "rejected by user"
        return (TextPart(text=non_empty_str(run.get("reason")) or fallback),), True
    return (TextPart(text=json.dumps(run, indent=2)),), False


HARNESS = Amp()
