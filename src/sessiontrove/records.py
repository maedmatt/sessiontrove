"""Typed records returned by session readers and their JSON wire format.

Readers construct immutable :class:`Session`, :class:`Transcript`, record, and
part instances using snake_case field names. :func:`to_json` derives the JSON
objects read by ``static/viewer.js`` from the dataclass fields.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

type Author = Literal["user", "agent", "system"]

_MIN_TZ = timezone(timedelta(hours=-14))
_MAX_TZ = timezone(timedelta(hours=14))
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _replace_surrogates(value: str) -> str:
    """Replace unpaired UTF-16 surrogates in ``value`` with U+FFFD."""
    if value.isascii():
        return value
    return _SURROGATE_RE.sub("\ufffd", value)


def _clean_str(value: Any) -> str:
    """Return ``value`` as a valid UTF-8 string, or ``""`` when not a string."""
    return _replace_surrogates(value) if isinstance(value, str) else ""


def _clean_opt_str(value: Any) -> str | None:
    """Return ``value`` as a valid UTF-8 string, or None when not a string."""
    return _replace_surrogates(value) if isinstance(value, str) else None


def _clean_timestamp(value: Any) -> str | None:
    """Return ``value`` when it is an ISO timestamp showable in any timezone."""
    text = _clean_opt_str(value)
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
        utc = (
            parsed.replace(tzinfo=UTC)
            if parsed.tzinfo is None
            else parsed.astimezone(UTC)
        )
        utc.astimezone(_MIN_TZ)
        utc.astimezone(_MAX_TZ)
        utc.astimezone()
        utc.timestamp()
    except ValueError, OverflowError, OSError:
        return None
    return text


def _clean_opt_int(value: Any) -> int | None:
    """Return ``value`` when it is an int (excluding bool), else None."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _clean_opt_float(value: Any) -> float | None:
    """Return ``value`` when it is a finite real number (excluding bool), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return value if isinstance(value, float) else float(value)


def _clean_nested(value: Any) -> Any:
    """Replace unpaired surrogates in strings nested inside JSON-like containers."""
    if isinstance(value, str):
        return _replace_surrogates(value)
    if isinstance(value, list):
        cleaned = [_clean_nested(item) for item in value]
        return (
            cleaned
            if any(a is not b for a, b in zip(cleaned, value, strict=True))
            else value
        )
    if isinstance(value, tuple):
        cleaned_t = tuple(_clean_nested(item) for item in value)
        return (
            cleaned_t
            if any(a is not b for a, b in zip(cleaned_t, value, strict=True))
            else value
        )
    if isinstance(value, dict):
        return _clean_dict(value)
    return value


def _clean_dict(mapping: dict[Any, Any]) -> dict[Any, Any]:
    """Replace unpaired surrogates inside keys and values of ``mapping``."""
    changed = False
    out: dict[Any, Any] = {}
    for key, item in mapping.items():
        clean_key = _clean_nested(key)
        clean_item = _clean_nested(item)
        if clean_key is not key or clean_item is not item:
            changed = True
        out[clean_key] = clean_item
    return out if changed else mapping


def _set_normalized(
    instance: Any, normalizers: Sequence[tuple[str, Callable[[Any], Any]]]
) -> None:
    """Normalize selected fields on a frozen dataclass during ``__post_init__``."""
    for name, clean in normalizers:
        current = getattr(instance, name)
        cleaned = clean(current)
        if cleaned is not current:
            object.__setattr__(instance, name, cleaned)


_SESSION_FIELDS = (
    ("key", _clean_str),
    ("id", _clean_opt_str),
    ("agent", _clean_opt_str),
    ("machine", _clean_opt_str),
    ("name", _clean_opt_str),
    ("session_id", _clean_opt_str),
    ("title", _clean_opt_str),
    ("preview", _clean_str),
    ("started", _clean_timestamp),
    ("updated", _clean_timestamp),
    ("sender", _clean_opt_str),
    ("cwd", _clean_opt_str),
    ("parent_session", _clean_opt_str),
    ("note", _clean_opt_str),
)
_TEXT_FIELDS = (("text", _clean_opt_str),)
_TOOL_CALL_FIELDS = (("name", _clean_opt_str), ("arguments", _clean_nested))
_IMAGE_FIELDS = (
    ("mime_type", _clean_opt_str),
    ("data", _clean_opt_str),
    ("file", _clean_opt_str),
    ("name", _clean_opt_str),
)
_ATTACHMENT_FIELDS = (
    ("name", _clean_opt_str),
    ("mime_type", _clean_opt_str),
    ("file", _clean_opt_str),
    ("size", _clean_opt_int),
)
_RAW_FIELDS = (("raw", _clean_nested),)
_HEADER_FIELDS = (
    ("id", _clean_str),
    ("parent_id", _clean_opt_str),
    ("timestamp", _clean_timestamp),
    ("parent_turn", _clean_opt_int),
)
_USER_FIELDS = (("sender", _clean_opt_str),)
_ASSISTANT_FIELDS = (("model", _clean_opt_str), ("cost", _clean_opt_float))
_TOOL_RESULT_FIELDS = (("tool_name", _clean_opt_str),)
_MODEL_CHANGE_FIELDS = (("provider", _clean_opt_str), ("model", _clean_opt_str))
_THINKING_LEVEL_FIELDS = (("level", _clean_opt_str),)
_COMPACTION_FIELDS = (
    ("summary", _clean_opt_str),
    ("tokens_before", _clean_opt_int),
)
_CUSTOM_FIELDS = (("custom_type", _clean_opt_str), ("raw", _clean_nested))
_TRANSCRIPT_FIELDS = (
    ("agent", _clean_str),
    ("id", _clean_opt_str),
    ("session_id", _clean_opt_str),
    ("title", _clean_opt_str),
    ("started", _clean_timestamp),
    ("cwd", _clean_opt_str),
    ("current_node", _clean_opt_str),
    ("note", _clean_opt_str),
)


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

    note: str | None = None
    """Reader warning about this session, such as falling back to an older copy."""

    def __post_init__(self) -> None:
        _set_normalized(self, _SESSION_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class TextPart:
    """Plain or markdown text inside a message."""

    text: str | None = None

    def __post_init__(self) -> None:
        _set_normalized(self, _TEXT_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class ThinkingPart:
    """Model reasoning text inside an assistant message."""

    text: str | None = None

    def __post_init__(self) -> None:
        _set_normalized(self, _TEXT_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCallPart:
    """One tool invocation emitted by an assistant message."""

    name: str | None = None
    arguments: Any = None

    def __post_init__(self) -> None:
        _set_normalized(self, _TOOL_CALL_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class ImagePart:
    """An inline base64 image or an image attachment served via ``/api/asset``."""

    mime_type: str | None = None
    data: str | None = None
    file: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        _set_normalized(self, _IMAGE_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class AttachmentPart:
    """A non-image attachment or an attachment missing from an export."""

    name: str | None = None
    mime_type: str | None = None
    file: str | None = None
    size: int | None = None

    def __post_init__(self) -> None:
        _set_normalized(self, _ATTACHMENT_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class UnknownPart:
    """Fallback for a content part that the reader does not recognize."""

    raw: Any = None

    def __post_init__(self) -> None:
        _set_normalized(self, _RAW_FIELDS)


type Part = (
    TextPart | ThinkingPart | ToolCallPart | ImagePart | AttachmentPart | UnknownPart
)


@dataclass(frozen=True, slots=True)
class RecordHeader:
    """Identity, parent link, and timestamp shared by every transcript record."""

    id: str
    parent_id: str | None = None
    timestamp: str | None = None
    parent_turn: int | None = None

    def __post_init__(self) -> None:
        _set_normalized(self, _HEADER_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class UserRecord:
    """One user-side message in a transcript."""

    header: RecordHeader
    parts: tuple[Part, ...] = ()
    author: Author = "user"
    sender: str | None = None

    def __post_init__(self) -> None:
        _set_normalized(self, _USER_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class AssistantRecord:
    """One assistant message in a transcript."""

    header: RecordHeader
    parts: tuple[Part, ...] = ()
    model: str | None = None
    cost: float | None = None

    def __post_init__(self) -> None:
        _set_normalized(self, _ASSISTANT_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolResultRecord:
    """Output returned from a tool invocation."""

    header: RecordHeader
    parts: tuple[Part, ...] = ()
    tool_name: str | None = None
    is_error: bool = False

    def __post_init__(self) -> None:
        _set_normalized(self, _TOOL_RESULT_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelChangeRecord:
    """Event recording a change of active model or provider."""

    header: RecordHeader
    provider: str | None = None
    model: str | None = None

    def __post_init__(self) -> None:
        _set_normalized(self, _MODEL_CHANGE_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class ThinkingLevelRecord:
    """Event recording a change of reasoning effort or thinking level."""

    header: RecordHeader
    level: str | None = None

    def __post_init__(self) -> None:
        _set_normalized(self, _THINKING_LEVEL_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class CompactionRecord:
    """Event recording context compaction and its summary."""

    header: RecordHeader
    summary: str | None = None
    tokens_before: int | None = None

    def __post_init__(self) -> None:
        _set_normalized(self, _COMPACTION_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class CustomRecord:
    """Harness-specific event shown behind a custom label."""

    header: RecordHeader
    custom_type: str | None = None
    raw: Any = None

    def __post_init__(self) -> None:
        _set_normalized(self, _CUSTOM_FIELDS)


@dataclass(frozen=True, slots=True, kw_only=True)
class UnknownRecord:
    """Fallback for a line or record that the reader does not recognize."""

    header: RecordHeader
    raw: Any = None

    def __post_init__(self) -> None:
        _set_normalized(self, _RAW_FIELDS)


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

    note: str | None = None
    """Reader warning or notice about this transcript, if any."""

    def __post_init__(self) -> None:
        _set_normalized(self, _TRANSCRIPT_FIELDS)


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
_HEADER_INTERNAL = frozenset({"parent_turn"})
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
            result.update(
                _fields_to_json(field_value, exclude=_HEADER_INTERNAL, camel=camel)
            )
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
