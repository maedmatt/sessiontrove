"""Typed records returned by session readers and their JSON wire format.

Readers construct immutable :class:`Session`, :class:`Transcript`, record, and
part instances using snake_case field names. :func:`to_json` converts them into
the JSON objects that ``static/viewer.js`` reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True, kw_only=True)
class Session:
    """One archived session: its location on disk and its list-row fields."""

    path: Path
    """File that holds the session."""

    key: str = ""
    """Identifier of the session inside ``path``, for a file that holds several."""

    id: str = ""
    """Unique identifier of the session in the archive."""

    agent: str = ""
    """Harness name written into the session list."""

    machine: str = ""
    """Machine directory in the archive, or ``""`` when viewing one machine."""

    name: str | None = None
    """Short display fallback name, such as the file stem."""

    session_id: str | None = None
    """Native session identifier stored inside the session file."""

    title: str | None = None
    """Human-readable session title, when available."""

    preview: str = ""
    """Short excerpt of the first user message."""

    started: str | None = None
    """ISO 8601 timestamp of when the session started."""

    cwd: str | None = None
    """Working directory recorded for the session."""

    size: int | None = None
    """Size of the session file in bytes."""


@dataclass(frozen=True, slots=True, kw_only=True)
class TextPart:
    """Plain or markdown text inside a message."""

    text: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ThinkingPart:
    """Model reasoning text inside an assistant message."""

    text: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCallPart:
    """One tool invocation emitted by an assistant message."""

    name: str | None = None
    arguments: Any = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ImagePart:
    """An inline base64 image or an image attachment served via ``/api/asset``."""

    mime_type: str | None = None
    data: str | None = None
    file: str | None = None
    name: str | None = None
    size: int | None = None
    width: int | None = None
    height: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AttachmentPart:
    """A non-image attachment or an attachment missing from an export."""

    name: str | None = None
    mime_type: str | None = None
    file: str | None = None
    size: int | None = None
    width: int | None = None
    height: int | None = None
    unavailable: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class UnknownPart:
    """Fallback for a content part that the reader does not recognize."""

    raw: Any = None


type Part = (
    TextPart | ThinkingPart | ToolCallPart | ImagePart | AttachmentPart | UnknownPart
)


@dataclass(frozen=True, slots=True, kw_only=True)
class UserRecord:
    """One user message in a transcript."""

    id: str
    parent_id: str | None = None
    timestamp: str | None = None
    parts: tuple[Part, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class AssistantRecord:
    """One assistant message in a transcript."""

    id: str
    parent_id: str | None = None
    timestamp: str | None = None
    parts: tuple[Part, ...] = ()
    model: str | None = None
    stop_reason: str | None = None
    usage: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolResultRecord:
    """Output returned from a tool invocation."""

    id: str
    parent_id: str | None = None
    timestamp: str | None = None
    parts: tuple[Part, ...] = ()
    tool_name: str | None = None
    is_error: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelChangeRecord:
    """Event recording a change of active model or provider."""

    id: str
    parent_id: str | None = None
    timestamp: str | None = None
    provider: str | None = None
    model: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ThinkingLevelRecord:
    """Event recording a change of reasoning effort or thinking level."""

    id: str
    parent_id: str | None = None
    timestamp: str | None = None
    level: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CompactionRecord:
    """Event recording context compaction and its summary."""

    id: str
    parent_id: str | None = None
    timestamp: str | None = None
    summary: str | None = None
    tokens_before: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CustomRecord:
    """Harness-specific event shown behind a custom label."""

    id: str
    parent_id: str | None = None
    timestamp: str | None = None
    custom_type: str | None = None
    raw: Any = None


@dataclass(frozen=True, slots=True, kw_only=True)
class UnknownRecord:
    """Fallback for a line or record that the reader does not recognize."""

    id: str
    parent_id: str | None = None
    timestamp: str | None = None
    raw: Any = None


type Record = (
    UserRecord
    | AssistantRecord
    | ToolResultRecord
    | ModelChangeRecord
    | ThinkingLevelRecord
    | CompactionRecord
    | CustomRecord
    | UnknownRecord
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Transcript:
    """One parsed session: its harness name, metadata, and conversation records."""

    agent: str
    records: tuple[Record, ...] = ()
    id: str | None = None
    session_id: str | None = None
    title: str | None = None
    started: str | None = None
    updated: str | None = None
    cwd: str | None = None
    version: int | str | None = None
    current_node: str | None = None


def to_json(value: Session | Transcript | Record | Part) -> dict[str, Any]:
    """Convert a viewer dataclass into the JSON object read by ``viewer.js``."""
    if isinstance(value, Session):
        return _session_to_json(value)
    if isinstance(value, Transcript):
        return _transcript_to_json(value)
    if isinstance(value, _PART_TYPES):
        return _part_to_json(value)
    return _record_to_json(value)


_PART_TYPES = (
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ImagePart,
    AttachmentPart,
    UnknownPart,
)


def _session_to_json(session: Session) -> dict[str, Any]:
    """Convert a session list row into JSON, excluding its filesystem path."""
    result: dict[str, Any] = {
        "id": session.id,
        "agent": session.agent,
        "machine": session.machine,
        "preview": session.preview,
    }
    optional = {
        "name": session.name,
        "session_id": session.session_id,
        "title": session.title,
        "started": session.started,
        "cwd": session.cwd,
        "size": session.size,
    }
    return result | _drop_none(optional)


def _transcript_to_json(transcript: Transcript) -> dict[str, Any]:
    """Convert a parsed transcript into the JSON payload of ``/api/session``."""
    meta = _drop_none(
        {
            "session_id": transcript.session_id,
            "title": transcript.title,
            "started": transcript.started,
            "updated": transcript.updated,
            "cwd": transcript.cwd,
            "version": transcript.version,
            "current_node": transcript.current_node,
        }
    )
    result: dict[str, Any] = {
        "agent": transcript.agent,
        "meta": meta,
        "records": [_record_to_json(record) for record in transcript.records],
    }
    if transcript.id is not None:
        result["id"] = transcript.id
    return result


def _record_to_json(record: Record) -> dict[str, Any]:
    """Convert one transcript record into its wire JSON object."""
    base: dict[str, Any] = {
        "id": record.id,
        "parentId": record.parent_id,
        "timestamp": record.timestamp,
    }
    match record:
        case UserRecord(parts=parts):
            return base | {
                "kind": "user",
                "parts": [_part_to_json(part) for part in parts],
            }
        case AssistantRecord(
            parts=parts, model=model, stop_reason=stop_reason, usage=usage
        ):
            optional = _drop_none(
                {"model": model, "stopReason": stop_reason, "usage": usage}
            )
            return base | {
                "kind": "assistant",
                **optional,
                "parts": [_part_to_json(part) for part in parts],
            }
        case ToolResultRecord(parts=parts, tool_name=tool_name, is_error=is_error):
            return base | {
                "kind": "tool_result",
                "toolName": tool_name,
                "isError": is_error,
                "parts": [_part_to_json(part) for part in parts],
            }
        case ModelChangeRecord(provider=provider, model=model):
            return base | {
                "kind": "model_change",
                "provider": provider,
                "model": model,
            }
        case ThinkingLevelRecord(level=level):
            return base | {"kind": "thinking_level", "level": level}
        case CompactionRecord(summary=summary, tokens_before=tokens_before):
            optional = _drop_none({"tokensBefore": tokens_before})
            return base | {"kind": "compaction", "summary": summary, **optional}
        case CustomRecord(custom_type=custom_type, raw=raw):
            return base | {"kind": "custom", "customType": custom_type, "raw": raw}
        case UnknownRecord(raw=raw):
            return base | {"kind": "unknown", "raw": raw}


def _part_to_json(part: Part) -> dict[str, Any]:
    """Convert one message content part into its wire JSON object."""
    match part:
        case TextPart(text=text):
            return {"type": "text", "text": text}
        case ThinkingPart(text=text):
            return {"type": "thinking", "text": text}
        case ToolCallPart(name=name, arguments=arguments):
            return {"type": "tool_call", "name": name, "arguments": arguments}
        case ImagePart(
            mime_type=mime_type,
            data=data,
            file=file,
            name=name,
            size=size,
            width=width,
            height=height,
        ):
            optional = _drop_none(
                {
                    "mimeType": mime_type,
                    "data": data,
                    "file": file,
                    "name": name,
                    "size": size,
                    "width": width,
                    "height": height,
                }
            )
            return {"type": "image", **optional}
        case AttachmentPart(
            name=name,
            mime_type=mime_type,
            file=file,
            size=size,
            width=width,
            height=height,
            unavailable=unavailable,
        ):
            optional = _drop_none(
                {
                    "name": name,
                    "mimeType": mime_type,
                    "file": file,
                    "size": size,
                    "width": width,
                    "height": height,
                }
            )
            if unavailable:
                optional["unavailable"] = True
            return {"type": "attachment", **optional}
        case UnknownPart(raw=raw):
            return {"type": "unknown", "raw": raw}


def _drop_none(mapping: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``mapping`` without entries whose value is None."""
    return {key: value for key, value in mapping.items() if value is not None}
