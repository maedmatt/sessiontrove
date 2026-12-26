"""Typed records returned by session readers and their JSON wire format.

Readers construct immutable :class:`Session`, :class:`Transcript`, record, and
part instances using snake_case field names. :func:`to_json` derives the JSON
objects read by ``static/viewer.js`` from the dataclass fields.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

type Author = Literal["user", "agent", "system"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Session:
    """One archived session: its location on disk and its list-row fields."""

    path: Path
    """File that holds the session."""

    key: str = ""
    """Identifier of the session inside ``path``, for a file that holds several."""

    id: str | None = None
    """Unique identifier of the session in the archive."""

    agent: str | None = None
    """Harness name written into the session list."""

    machine: str | None = None
    """Machine directory in the archive, or ``""`` when viewing one machine."""

    name: str | None = None
    """Short display fallback name, such as the file stem."""

    session_id: str | None = None
    """Native session identifier stored inside the session file."""

    title: str | None = None

    preview: str = ""
    """Short excerpt of the first user message."""

    started: str | None = None
    """ISO 8601 timestamp of when the session started."""

    updated: str | None = None
    """ISO 8601 timestamp of the session's last activity."""

    author: Author | None = None
    """Author of the session's first non-system user-side message."""

    sender: str | None = None
    """Sender name when the session was started by another agent."""

    cwd: str | None = None
    """Working directory recorded for the session."""

    parent_session: str | None = None
    """Parent session id or file stem when forked from another session."""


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


@dataclass(frozen=True, slots=True, kw_only=True)
class AttachmentPart:
    """A non-image attachment or an attachment missing from an export."""

    name: str | None = None
    mime_type: str | None = None
    file: str | None = None
    size: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class UnknownPart:
    """Fallback for a content part that the reader does not recognize."""

    raw: Any = None


type Part = (
    TextPart | ThinkingPart | ToolCallPart | ImagePart | AttachmentPart | UnknownPart
)


@dataclass(frozen=True, slots=True)
class RecordHeader:
    """Identity, parent link, and timestamp shared by every transcript record."""

    id: str
    parent_id: str | None = None
    timestamp: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class UserRecord:
    """One user-side message in a transcript."""

    header: RecordHeader
    parts: tuple[Part, ...] = ()
    author: Author = "user"
    sender: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AssistantRecord:
    """One assistant message in a transcript."""

    header: RecordHeader
    parts: tuple[Part, ...] = ()
    model: str | None = None
    cost: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolResultRecord:
    """Output returned from a tool invocation."""

    header: RecordHeader
    parts: tuple[Part, ...] = ()
    tool_name: str | None = None
    is_error: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelChangeRecord:
    """Event recording a change of active model or provider."""

    header: RecordHeader
    provider: str | None = None
    model: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ThinkingLevelRecord:
    """Event recording a change of reasoning effort or thinking level."""

    header: RecordHeader
    level: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CompactionRecord:
    """Event recording context compaction and its summary."""

    header: RecordHeader
    summary: str | None = None
    tokens_before: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CustomRecord:
    """Harness-specific event shown behind a custom label."""

    header: RecordHeader
    custom_type: str | None = None
    raw: Any = None


@dataclass(frozen=True, slots=True, kw_only=True)
class UnknownRecord:
    """Fallback for a line or record that the reader does not recognize."""

    header: RecordHeader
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
    """Harness name that produced the transcript."""

    records: tuple[Record, ...] = ()

    id: str | None = None
    """Unique identifier of the session in the archive."""

    session_id: str | None = None
    """Native session identifier stored inside the session file."""

    title: str | None = None

    started: str | None = None
    """ISO 8601 timestamp of when the session started."""

    cwd: str | None = None
    """Working directory recorded for the session."""

    current_node: str | None = None
    """Record id of the active branch tip, when the format tracks one."""


_WIRE_TAGS: dict[type, tuple[str, str]] = {
    UserRecord: ("kind", "user"),
    AssistantRecord: ("kind", "assistant"),
    ToolResultRecord: ("kind", "tool_result"),
    ModelChangeRecord: ("kind", "model_change"),
    ThinkingLevelRecord: ("kind", "thinking_level"),
    CompactionRecord: ("kind", "compaction"),
    CustomRecord: ("kind", "custom"),
    UnknownRecord: ("kind", "unknown"),
    TextPart: ("type", "text"),
    ThinkingPart: ("type", "thinking"),
    ToolCallPart: ("type", "tool_call"),
    ImagePart: ("type", "image"),
    AttachmentPart: ("type", "attachment"),
    UnknownPart: ("type", "unknown"),
}
_SESSION_INTERNAL = frozenset({"path", "key"})
_TRANSCRIPT_TOP = frozenset({"id", "agent", "records"})


def to_json(value: Session | Transcript | Record | Part) -> dict[str, Any]:
    """Convert a viewer dataclass into the JSON object read by ``viewer.js``."""
    if isinstance(value, Session):
        return _session_to_json(value)
    if isinstance(value, Transcript):
        return _transcript_to_json(value)
    tag_key, tag_value = _WIRE_TAGS[type(value)]
    return {tag_key: tag_value} | _fields_to_json(value, camel=True)


def _session_to_json(session: Session) -> dict[str, Any]:
    """Convert a session row into JSON, rejecting unset archive metadata."""
    if not session.id or not session.agent or session.machine is None:
        raise ValueError(
            "Session must have id, agent, and machine set before serving; "
            f"got id={session.id!r}, agent={session.agent!r}, "
            f"machine={session.machine!r}."
        )
    return _fields_to_json(session, exclude=_SESSION_INTERNAL, camel=False)


def _transcript_to_json(transcript: Transcript) -> dict[str, Any]:
    """Convert a parsed transcript into the JSON payload of ``/api/session``."""
    result: dict[str, Any] = {
        "agent": transcript.agent,
        "meta": _fields_to_json(transcript, exclude=_TRANSCRIPT_TOP, camel=False),
        "records": [to_json(record) for record in transcript.records],
    }
    if transcript.id is not None:
        result["id"] = transcript.id
    return result


def _fields_to_json(
    value: Any, *, exclude: frozenset[str] = frozenset(), camel: bool
) -> dict[str, Any]:
    """Serialize non-None dataclass fields of ``value`` into a JSON dict."""
    result: dict[str, Any] = {}
    for item in fields(value):
        if item.name in exclude:
            continue
        field_value = getattr(value, item.name)
        if field_value is None:
            continue
        if isinstance(field_value, RecordHeader):
            result.update(_fields_to_json(field_value, camel=camel))
            continue
        if item.name == "cost":
            result["usage"] = {"cost": {"total": field_value}}
            continue
        key = _to_camel(item.name) if camel else item.name
        if item.name == "parts":
            field_value = [to_json(part) for part in field_value]
        result[key] = field_value
    return result


def _to_camel(name: str) -> str:
    """Convert a ``snake_case`` field name to ``camelCase``."""
    head, *tail = name.split("_")
    return head + "".join(word.capitalize() for word in tail)
