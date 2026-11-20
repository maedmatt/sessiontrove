"""Codex harness.

A Codex rollout is a ``.jsonl`` file of envelopes with the keys ``timestamp``,
``type``, and ``payload``, in the order they happened. Codex compresses a
finished rollout to a ``.jsonl.zst`` file, and the viewer reads both forms.
Codex writes many things twice: a ``response_item`` envelope repeats an
``event_msg`` envelope. The viewer takes message text from ``event_msg`` and
takes reasoning and tool calls from ``response_item``.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO

from sessiontrove.harness import (
    Harness,
    Host,
    JsonObject,
    SessionRef,
    Source,
    list_machine_dirs,
)
from sessiontrove.harnesses._jsonl import list_jsonl_files, parse_json_line

# The standard library reads zstd from Python 3.14 on. Older versions use the
# backport of that module, which has the same interface.
if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd

# Codex compresses a finished rollout with zstd and keeps the name of the
# uncompressed file as a prefix.
_ROLLOUT_PATTERNS = ("*.jsonl", "*.jsonl.zst")
_ROLLOUT_SUFFIXES = (".jsonl", ".jsonl.zst")

_LINE_LIMIT = 65536
_PREVIEW_RECORDS = 50
_PREVIEW_CHARS = 160

_ROLLOUT_DIRS = (Path("sessions"), Path("archived_sessions"))
_SKIPPED_EVENTS = {
    "token_count",
    "task_started",
    "task_complete",
    "agent_reasoning",
    "agent_reasoning_delta",
    "agent_reasoning_section_break",
    "context_compacted",
    "thread_settings_applied",
    "sub_agent_activity",
    "web_search_end",
    "patch_apply_end",
    "mcp_tool_call_end",
    "image_generation_end",
}
_SKIPPED_ITEMS = {"message", "ghost_snapshot"}
_SKIPPED_RECORDS = {
    "world_state",
    "inter_agent_communication_metadata",
    "token_usage_record",
}


class Codex(Harness):
    """Rollouts, the prompt history, and the thread names of Codex."""

    name = "codex"

    def sources(self, host: Host) -> Sequence[Source]:
        codex_dir = host.resolve_directory("CODEX_HOME", host.home / ".codex")
        return (
            Source(
                path=codex_dir / "sessions",
                target=Path("sessions"),
                patterns=_ROLLOUT_PATTERNS,
            ),
            Source(
                path=codex_dir / "archived_sessions",
                target=Path("archived_sessions"),
                patterns=_ROLLOUT_PATTERNS,
            ),
            Source(path=codex_dir / "history.jsonl", target=Path("history.jsonl")),
            Source(
                path=codex_dir / "session_index.jsonl",
                target=Path("session_index.jsonl"),
            ),
        )

    def find(self, root: Path) -> list[tuple[JsonObject, SessionRef]]:
        root = Path(os.path.abspath(root))
        found: list[tuple[JsonObject, SessionRef]] = []
        for machine, base in list_machine_dirs(root):
            codex_dir = base / "codex"
            if codex_dir.is_symlink():
                continue
            titles = _read_titles(codex_dir / "session_index.jsonl")
            for path in _list_rollout_files(codex_dir):
                summary = _summarize(path)
                if summary is None:
                    continue
                summary["title"] = titles.get(summary["session_id"])
                summary["agent"] = self.name
                summary["machine"] = machine
                summary["id"] = path.relative_to(root).as_posix()
                found.append((summary, SessionRef(path)))
        return found

    def parse(self, session: SessionRef) -> JsonObject:
        meta: JsonObject = {}
        records: list[JsonObject] = []
        tool_names: dict[Any, Any] = {}
        context: JsonObject = {"model": None, "effort": None}
        last_id: str | None = None
        with _open_rollout(session.path) as handle:
            for number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                record = parse_json_line(line)
                entries: list[JsonObject]
                if record is None:
                    entries = [{"kind": "unknown", "raw": line}]
                elif record.get("type") == "session_meta" and not meta:
                    payload = record.get("payload") or {}
                    meta = {
                        "session_id": payload.get("id"),
                        "started": payload.get("timestamp") or record.get("timestamp"),
                        "cwd": payload.get("cwd"),
                    }
                    continue
                else:
                    entries = _convert_envelope(record, tool_names, context)
                for offset, entry in enumerate(entries):
                    suffix = "" if len(entries) == 1 else f"-{offset}"
                    entry["id"] = f"line-{number}{suffix}"
                    entry["parentId"] = last_id
                    entry.setdefault(
                        "timestamp", record.get("timestamp") if record else None
                    )
                    records.append(entry)
                    last_id = entry["id"]
        return {"agent": self.name, "meta": meta, "records": records}


def _list_rollout_files(codex_dir: Path) -> list[Path]:
    """Return the rollout files of the current and archived sessions.

    Codex compresses a finished rollout, and the archive keeps the plain file
    that it copied before. Of such a pair, only the file that was modified last
    is returned, and the compressed one when both have the same time.
    """
    newest: dict[Path, Path] = {}
    for rollout_dir in _ROLLOUT_DIRS:
        directory = codex_dir / rollout_dir
        if not directory.is_dir() or directory.is_symlink():
            continue
        for path in list_jsonl_files(directory, suffixes=_ROLLOUT_SUFFIXES):
            plain = path.with_name(path.name.removesuffix(".zst"))
            other = newest.get(plain)
            if other is None or _read_mtime_ns(path) >= _read_mtime_ns(other):
                newest[plain] = path
    return list(newest.values())


def _read_mtime_ns(path: Path) -> int:
    """Return the modification time of ``path``, or 0 when it cannot be read."""
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


@contextmanager
def _open_rollout(path: Path) -> Generator[TextIO, None, None]:
    """Open a plain or compressed rollout as text, one decompressed line at a time.

    Raises:
      OSError: The file cannot be read, or its compressed data is damaged.
    """
    try:
        if path.name.endswith(".zst"):
            with zstd.open(path, "rt", encoding="utf-8", errors="replace") as handle:
                yield handle
        else:
            with open(path, encoding="utf-8", errors="replace") as handle:
                yield handle
    except (EOFError, zstd.ZstdError) as error:
        raise OSError(f"cannot decompress {path}: {error}") from error


def _summarize(path: Path) -> JsonObject | None:
    """Return the session list row of one rollout, or None when it is not a chat."""
    try:
        with _open_rollout(path) as handle:
            header = parse_json_line(handle.readline(_LINE_LIMIT))
            if header is None or header.get("type") != "session_meta":
                return None
            payload = header.get("payload") or {}
            # A dict as source marks a spawned subagent or an automatic review.
            if isinstance(payload.get("source"), dict):
                return None
            preview = _read_preview(handle)
        size = path.stat().st_size
    except OSError:
        return None
    return {
        "name": path.name.removesuffix(".zst").removesuffix(".jsonl"),
        "session_id": payload.get("id"),
        "cwd": payload.get("cwd"),
        "started": payload.get("timestamp") or header.get("timestamp"),
        "preview": preview,
        "size": size,
    }


def _read_titles(path: Path) -> dict[str, str]:
    """Return the thread name of each session id in ``session_index.jsonl``."""
    titles: dict[str, str] = {}
    if path.is_symlink() or not path.is_file():
        return titles
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                record = parse_json_line(line)
                if record and record.get("id") and record.get("thread_name"):
                    titles[record["id"]] = record["thread_name"]
    except OSError:
        pass
    return titles


def _read_preview(handle: TextIO) -> str:
    """Return the first user message that the user typed, or ``""``."""
    for _ in range(_PREVIEW_RECORDS):
        line = handle.readline(_LINE_LIMIT)
        if not line:
            break
        record = parse_json_line(line)
        if record is None or record.get("type") != "event_msg":
            continue
        payload = record.get("payload")
        text = " ".join(_read_user_text(payload).split())
        if text and not text.startswith("<"):
            return text[:_PREVIEW_CHARS]
    return ""


def _read_user_text(payload: Any) -> str:
    """Return the text of a user message event in either format, or ``""``."""
    if not isinstance(payload, dict):
        return ""
    if payload.get("type") == "user_message":
        return str(payload.get("message") or "")
    item = payload.get("item")
    if payload.get("type") != "item_completed" or not isinstance(item, dict):
        return ""
    if item.get("type") != "UserMessage":
        return ""
    parts = [_convert_message_part(part) for part in item.get("content") or []]
    return " ".join(str(part.get("text") or "") for part in parts)


def _convert_envelope(
    record: JsonObject, tool_names: dict[Any, Any], context: JsonObject
) -> list[JsonObject]:
    """Return the viewer records for one envelope, which may be none.

    Args:
      record: Envelope read from the rollout.
      tool_names: Tool name by call id. Tool calls add to it, and tool outputs
        read from it.
      context: Current ``model`` and ``effort``. A ``turn_context`` envelope
        updates it.
    """
    kind = record.get("type")
    payload = record.get("payload")
    payload = payload if isinstance(payload, dict) else {}
    if kind == "event_msg":
        return _convert_event(payload, context)
    if kind == "response_item":
        return _convert_item(payload, tool_names, context)
    if kind == "turn_context":
        return _convert_turn_context(payload, context)
    if kind == "compacted":
        return [{"kind": "compaction", "summary": payload.get("message")}]
    if kind in _SKIPPED_RECORDS:
        return []
    return [{"kind": "unknown", "raw": record}]


def _convert_event(payload: JsonObject, context: JsonObject) -> list[JsonObject]:
    """Return the viewer records for the payload of an ``event_msg`` envelope."""
    kind = payload.get("type")
    if kind == "user_message":
        text = payload.get("message")
        return [{"kind": "user", "parts": [{"type": "text", "text": text}]}]
    if kind == "agent_message":
        return [
            {
                "kind": "assistant",
                "model": context["model"],
                "parts": [{"type": "text", "text": payload.get("message")}],
            }
        ]
    if kind == "item_completed":
        return _convert_completed_item(payload.get("item"), context)
    if kind in _SKIPPED_EVENTS:
        return []
    return [{"kind": "custom", "customType": kind, "raw": payload}]


def _convert_completed_item(item: Any, context: JsonObject) -> list[JsonObject]:
    """Return the viewer records for the item of an ``item_completed`` event.

    Codex versions since October 2025 write user and agent messages as items
    and no longer write ``user_message`` and ``agent_message`` events. Every
    other item repeats a ``response_item`` envelope and is skipped.
    """
    if not isinstance(item, dict):
        return []
    parts = [_convert_message_part(part) for part in item.get("content") or []]
    if item.get("type") == "UserMessage":
        return [{"kind": "user", "parts": parts}]
    if item.get("type") == "AgentMessage":
        return [{"kind": "assistant", "model": context["model"], "parts": parts}]
    return []


def _convert_message_part(part: Any) -> JsonObject:
    """Return the viewer part for one content part of a message item."""
    if isinstance(part, dict) and part.get("type") in ("text", "Text"):
        return {"type": "text", "text": part.get("text")}
    return {"type": "unknown", "raw": part}


def _convert_item(
    payload: JsonObject, tool_names: dict[Any, Any], context: JsonObject
) -> list[JsonObject]:
    """Return the viewer records for the payload of a ``response_item`` envelope."""
    kind = payload.get("type")
    model = context["model"]
    if kind == "reasoning":
        summary = payload.get("summary")
        parts = [
            {"type": "thinking", "text": part.get("text")}
            for part in (summary if isinstance(summary, list) else [])
            if isinstance(part, dict) and part.get("text")
        ]
        return [{"kind": "assistant", "model": model, "parts": parts}] if parts else []
    if kind in ("function_call", "custom_tool_call"):
        tool_names[payload.get("call_id")] = payload.get("name")
        call = {
            "type": "tool_call",
            "name": payload.get("name"),
            "arguments": payload.get("arguments") or payload.get("input"),
        }
        return [{"kind": "assistant", "model": model, "parts": [call]}]
    if kind in ("function_call_output", "custom_tool_call_output"):
        text, is_error = _unwrap_output(payload.get("output"))
        return [
            {
                "kind": "tool_result",
                "toolName": tool_names.get(payload.get("call_id")),
                "isError": is_error,
                "parts": [{"type": "text", "text": text}],
            }
        ]
    if kind == "web_search_call":
        call = {
            "type": "tool_call",
            "name": "web_search",
            "arguments": payload.get("action"),
        }
        return [{"kind": "assistant", "model": model, "parts": [call]}]
    if kind == "tool_search_call":
        tool_names[payload.get("call_id")] = "tool_search"
        call = {
            "type": "tool_call",
            "name": "tool_search",
            "arguments": payload.get("arguments"),
        }
        return [{"kind": "assistant", "model": model, "parts": [call]}]
    if kind == "tool_search_output":
        text = json.dumps(payload.get("tools"), indent=2)
        return [
            {
                "kind": "tool_result",
                "toolName": tool_names.get(payload.get("call_id")),
                "isError": False,
                "parts": [{"type": "text", "text": text}],
            }
        ]
    if kind == "agent_message":
        return [{"kind": "custom", "customType": "inter-agent message", "raw": payload}]
    if kind in _SKIPPED_ITEMS:
        return []
    return [{"kind": "unknown", "raw": payload}]


def _unwrap_output(output: Any) -> tuple[str, bool]:
    """Return the text of a tool output and whether the tool failed.

    The output may be a JSON object with the text under ``output`` and the exit
    code under ``metadata``.
    """
    if not isinstance(output, str):
        return json.dumps(output, indent=2), False
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return output, False
    if isinstance(parsed, dict) and "output" in parsed:
        metadata = parsed.get("metadata")
        exit_code = metadata.get("exit_code") if isinstance(metadata, dict) else 0
        return str(parsed.get("output") or ""), bool(exit_code)
    return output, False


def _convert_turn_context(payload: JsonObject, context: JsonObject) -> list[JsonObject]:
    """Return a record for each of model and effort that this turn changes."""
    entries: list[JsonObject] = []
    model = payload.get("model")
    effort = payload.get("effort")
    if model and model != context["model"]:
        entries.append({"kind": "model_change", "provider": "codex", "model": model})
        context["model"] = model
    if effort and effort != context["effort"]:
        entries.append({"kind": "thinking_level", "level": effort})
        context["effort"] = effort
    return entries


HARNESS = Codex()
