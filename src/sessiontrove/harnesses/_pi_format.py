"""Reader for the Pi session format, which Pi, OMP, and OpenClaw share.

A Pi session is a ``.jsonl`` file. Its first record has the type ``session``.
OMP may write one ``title`` record before it. The records after the header
form a tree through ``id`` and ``parentId``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, TextIO

from sessiontrove.harness import JsonObject, SessionRef, list_machine_dirs
from sessiontrove.harnesses._jsonl import list_jsonl_files, parse_json_line

_LINE_LIMIT = 65536
_PREVIEW_RECORDS = 50
_PREVIEW_CHARS = 160


def scan(
    root: Path, agent: str, parts: tuple[str, ...]
) -> list[tuple[JsonObject, SessionRef]]:
    """Return the sessions in the directory ``parts`` below each machine.

    Args:
      root: Directory given to the ``view`` command.
      agent: Harness name written into each summary.
      parts: Path components from a machine directory to the session store,
        such as ``("pi", "sessions")``.
    """
    root = Path(os.path.abspath(root))
    found: list[tuple[JsonObject, SessionRef]] = []
    for machine, base in list_machine_dirs(root):
        directory = _descend(base, parts)
        if directory is not None:
            found += scan_directory(directory, root, agent, machine)
    return found


def scan_directory(
    directory: Path, root: Path, agent: str, machine: str
) -> list[tuple[JsonObject, SessionRef]]:
    """Return the sessions in one directory tree.

    A file without a session header and the task session of a spawned
    subagent are left out.
    """
    found: list[tuple[JsonObject, SessionRef]] = []
    for path in list_jsonl_files(directory):
        summary = _summarize(path)
        if summary is None:
            continue
        summary["agent"] = agent
        summary["machine"] = machine
        summary["id"] = path.relative_to(root).as_posix()
        found.append((summary, SessionRef(path)))
    return found


def parse_session(path: Path, agent: str) -> JsonObject:
    """Return one Pi-format session file as viewer records."""
    meta: JsonObject = {}
    records: list[JsonObject] = []
    last_id: str | None = None
    with open(path, encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = parse_json_line(line)
            if record is None:
                records.append(
                    {
                        "id": f"line-{number}",
                        "parentId": last_id,
                        "timestamp": None,
                        "kind": "unknown",
                        "raw": line,
                    }
                )
                last_id = f"line-{number}"
                continue
            if _read_header_record(record, meta):
                continue
            entry = _convert_record(record, number, last_id)
            records.append(entry)
            last_id = entry["id"]
    return {"agent": agent, "meta": meta, "records": records}


def _descend(base: Path, parts: tuple[str, ...]) -> Path | None:
    """Return ``base`` joined with ``parts``, or None when it is not a real directory.

    A symlink at any component counts as not real.
    """
    directory = base
    for part in parts:
        directory = directory / part
        if directory.is_symlink():
            return None
    return directory if directory.is_dir() else None


def _read_header_record(record: JsonObject, meta: JsonObject) -> bool:
    """Copy title and session data into ``meta`` and return whether to skip the record.

    A ``title_change`` record updates the title and is also kept as a record.
    """
    kind = record.get("type")
    if kind == "title":
        meta["title"] = record.get("title") or meta.get("title")
        return True
    if kind == "title_change" and record.get("title"):
        meta["title"] = record["title"]
    if kind == "session" and "session_id" not in meta:
        meta.update(
            session_id=record.get("id"),
            started=record.get("timestamp"),
            cwd=record.get("cwd"),
            version=record.get("version"),
        )
        if record.get("title"):
            meta["title"] = record["title"]
        return True
    return False


def _summarize(path: Path) -> JsonObject | None:
    """Return the session list row of one file, or None when it is not a session."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            header, title = _read_header(handle)
            if header is None:
                return None
            preview = _read_preview(handle)
        size = path.stat().st_size
    except OSError:
        return None
    if preview is None:
        return None
    return {
        "name": path.stem,
        "session_id": header.get("id"),
        "cwd": header.get("cwd"),
        "started": header.get("timestamp"),
        "title": title,
        "preview": preview,
        "size": size,
    }


def _read_header(handle: TextIO) -> tuple[JsonObject | None, str | None]:
    """Return the session header and title, allowing a ``title`` record before it."""
    title = None
    for _ in range(4):
        record = parse_json_line(handle.readline(_LINE_LIMIT))
        if record is None:
            return None, None
        if record.get("type") == "title":
            title = record.get("title") or title
            continue
        if record.get("type") == "session":
            return record, record.get("title") or title
        return None, None
    return None, None


def _read_preview(handle: TextIO) -> str | None:
    """Return the first user text, or None for the task session of a subagent."""
    for _ in range(_PREVIEW_RECORDS):
        line = handle.readline(_LINE_LIMIT)
        if not line:
            break
        record = parse_json_line(line)
        if record is None:
            continue
        if record.get("type") == "session_init":
            return None
        if record.get("type") != "message":
            continue
        message = record.get("message")
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        texts = [
            part.get("text")
            for part in _list_parts(message.get("content"))
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        text = " ".join(" ".join(filter(None, texts)).split())
        if text:
            return text[:_PREVIEW_CHARS]
    return ""


def _convert_record(record: JsonObject, number: int, last_id: str | None) -> JsonObject:
    """Return the viewer record for one session record on line ``number``."""
    base = {
        "id": str(record.get("id") or f"line-{number}"),
        "parentId": record.get("parentId", last_id),
        "timestamp": record.get("timestamp"),
    }
    kind = record.get("type")
    if kind == "message":
        return base | _convert_message(record)
    if kind == "model_change":
        return base | {
            "kind": "model_change",
            "provider": record.get("provider"),
            "model": record.get("modelId") or record.get("model"),
        }
    if kind == "thinking_level_change":
        return base | {"kind": "thinking_level", "level": record.get("thinkingLevel")}
    if kind == "title_change":
        return base | {
            "kind": "custom",
            "customType": "title",
            "raw": record.get("title"),
        }
    if kind == "custom_message":
        return base | {
            "kind": "custom",
            "customType": record.get("customType") or "message",
            "raw": record.get("content") or record.get("details"),
        }
    if kind == "session_init":
        return base | {
            "kind": "custom",
            "customType": "session_init",
            "raw": {"task": record.get("task"), "tools": record.get("tools")},
        }
    if kind == "compaction":
        return base | {
            "kind": "compaction",
            "summary": record.get("summary"),
            "tokensBefore": record.get("tokensBefore"),
        }
    if kind == "custom":
        return base | {
            "kind": "custom",
            "customType": record.get("customType"),
            "raw": record.get("data"),
        }
    return base | {"kind": "unknown", "raw": record}


def _convert_message(record: JsonObject) -> JsonObject:
    """Return the kind and parts of a ``message`` record."""
    message = record.get("message")
    if not isinstance(message, dict):
        return {"kind": "unknown", "raw": record}
    role = message.get("role")
    parts = [_convert_part(part) for part in _list_parts(message.get("content"))]
    if role == "user":
        return {"kind": "user", "parts": parts}
    if role == "assistant":
        return {
            "kind": "assistant",
            "model": message.get("model"),
            "stopReason": message.get("stopReason"),
            "usage": message.get("usage"),
            "parts": parts,
        }
    if role == "toolResult":
        return {
            "kind": "tool_result",
            "toolName": message.get("toolName"),
            "isError": bool(message.get("isError")),
            "parts": parts,
        }
    return {"kind": "unknown", "raw": record}


def _list_parts(content: Any) -> list[Any]:
    """Return message content as a list of parts. A string becomes one text part."""
    if isinstance(content, list):
        return content
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return []


def _convert_part(part: Any) -> JsonObject:
    """Return the viewer part for one content part of a message."""
    if not isinstance(part, dict):
        return {"type": "unknown", "raw": part}
    kind = part.get("type")
    if kind == "text":
        return {"type": "text", "text": part.get("text")}
    if kind == "thinking":
        return {"type": "thinking", "text": part.get("thinking")}
    if kind == "toolCall":
        return {
            "type": "tool_call",
            "name": part.get("name"),
            "arguments": part.get("arguments"),
        }
    if kind == "image":
        return {
            "type": "image",
            "mimeType": part.get("mimeType"),
            "data": part.get("data"),
        }
    return {"type": "unknown", "raw": part}
