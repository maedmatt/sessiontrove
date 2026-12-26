"""ChatGPT harness.

ChatGPT does not store conversations on the computer, so this harness has no
sources. The viewer reads a data export that the user downloaded from ChatGPT.
An export is a directory with ``conversations-*.json`` files, each of which
holds a list of conversations, next to the attachment files, which are named
``<file id>.dat``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sessiontrove.harness import (
    Asset,
    Harness,
    Host,
    JsonObject,
    Source,
)
from sessiontrove.records import (
    AssistantRecord,
    AttachmentPart,
    CustomRecord,
    ImagePart,
    Part,
    Record,
    Session,
    TextPart,
    ThinkingPart,
    Transcript,
    UnknownPart,
    UserRecord,
    to_json,
)

_PREVIEW_CHARS = 160

# First bytes of a file and the content type they identify.
_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)
# Format name at bytes 8 to 12 of a RIFF file and its content type.
_RIFF_FORMATS = {b"WEBP": "image/webp", b"WAVE": "audio/wav"}


class ChatGpt(Harness):
    """Conversations and attachments of a downloaded ChatGPT data export."""

    name = "chatgpt"

    def sources(self, host: Host) -> Sequence[Source]:
        return ()

    def find(self, root: Path) -> list[Session]:
        root = Path(os.path.abspath(root))
        found: list[Session] = []
        for export in _list_exports(root):
            for shard in sorted(export.glob("conversations-*.json")):
                if shard.is_symlink() or not shard.is_file():
                    continue
                relative = shard.relative_to(root).as_posix()
                for conversation_id, conversation in _read_conversations(shard):
                    found.append(
                        Session(
                            path=shard,
                            key=conversation_id,
                            id=f"chatgpt:{relative}#{conversation_id}",
                            name=conversation_id,
                            session_id=conversation_id,
                            title=conversation.get("title"),
                            preview=_read_preview(conversation),
                            started=_to_timestamp(conversation.get("create_time")),
                            agent=self.name,
                            machine="",
                        )
                    )
        return found

    def parse(self, session: Session) -> Transcript:
        conversation = _load_conversation(session)
        export = session.path.parent
        asset_names = _read_asset_names(export)
        records: list[Record] = []
        # A node without a shown message maps to its parent, so that the
        # children of the node attach to the nearest record that is shown.
        redirects: dict[str, str | None] = {}

        mapping = conversation.get("mapping")
        if not isinstance(mapping, dict):
            mapping = {}
        for key, node in mapping.items():
            if not isinstance(node, dict):
                continue
            record_id = str(node.get("id") or key)
            parent = _follow_redirects(node.get("parent"), redirects)
            message = node.get("message")
            if not isinstance(message, dict):
                redirects[record_id] = parent
                continue
            timestamp = _to_timestamp(message.get("create_time"))
            entry = _convert_message(
                message, export, asset_names, record_id, parent, timestamp
            )
            if entry is None:
                redirects[record_id] = parent
                continue
            records.append(entry)

        current = _follow_redirects(conversation.get("current_node"), redirects)
        return Transcript(
            agent=self.name,
            records=tuple(records),
            session_id=session.key,
            title=conversation.get("title"),
            started=_to_timestamp(conversation.get("create_time")),
            updated=_to_timestamp(conversation.get("update_time")),
            current_node=current,
        )

    def asset(self, session: Session, filename: str) -> Asset | None:
        if Path(filename).name != filename or not filename.endswith(".dat"):
            return None
        export = session.path.parent
        path = export / filename
        if path.is_symlink() or not path.is_file():
            return None
        name = _read_asset_names(export).get(filename, filename)
        return Asset(path, _detect_content_type(path, name), name)


def _list_exports(root: Path) -> list[Path]:
    """Return the export directories at ``root``, below it, and in ``chatGPT/``."""
    if root.is_symlink() or not root.is_dir():
        return []
    children = sorted(
        path for path in root.iterdir() if path.is_dir() and not path.is_symlink()
    )
    candidates = [root, *children]
    account = root / "chatGPT"
    if account in children:
        candidates += sorted(
            path
            for path in account.iterdir()
            if path.is_dir() and not path.is_symlink()
        )
    return [path for path in candidates if any(path.glob("conversations-*.json"))]


def _read_conversations(shard: Path) -> list[tuple[str, JsonObject]]:
    """Return ``(id, conversation)`` pairs for the conversations in one file."""
    conversations = _read_json(shard)
    if not isinstance(conversations, list):
        return []
    found: list[tuple[str, JsonObject]] = []
    for conversation in conversations:
        if not isinstance(conversation, dict):
            continue
        conversation_id = conversation.get("id") or conversation.get("conversation_id")
        if conversation_id:
            found.append((str(conversation_id), conversation))
    return found


def _load_conversation(session: Session) -> JsonObject:
    """Return the conversation that ``session`` refers to."""
    for conversation_id, conversation in _read_conversations(session.path):
        if conversation_id == session.key:
            return conversation
    raise OSError(f"conversation not found in {session.path}")


def _read_json(path: Path) -> Any:
    """Return the parsed content of a JSON file, or None when it cannot be read."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return json.load(handle)
    except OSError, json.JSONDecodeError:
        return None


def _read_asset_names(export: Path) -> dict[str, str]:
    """Return the original file name of each attachment file in the export."""
    value = _read_json(export / "conversation_asset_file_names.json")
    if not isinstance(value, dict):
        return {}
    return {
        key: name
        for key, name in value.items()
        if isinstance(key, str) and isinstance(name, str)
    }


def _read_preview(conversation: JsonObject) -> str:
    """Return the first text that the user wrote, or ``""``."""
    mapping = conversation.get("mapping")
    if not isinstance(mapping, dict):
        return ""
    for node in mapping.values():
        message = node.get("message") if isinstance(node, dict) else None
        if not isinstance(message, dict):
            continue
        author = message.get("author")
        if not isinstance(author, dict) or author.get("role") != "user":
            continue
        text = " ".join(_list_texts(message.get("content")))
        text = " ".join(text.split())
        if text:
            return text[:_PREVIEW_CHARS]
    return ""


def _list_texts(content: Any) -> list[str]:
    """Return the texts in the content of one message, including transcriptions."""
    if not isinstance(content, dict):
        return []
    texts = []
    for part in content.get("parts") or []:
        if isinstance(part, str):
            texts.append(part)
        elif (
            isinstance(part, dict)
            and part.get("content_type") == "audio_transcription"
            and isinstance(part.get("text"), str)
        ):
            texts.append(part["text"])
    if not texts and isinstance(content.get("content"), str):
        texts.append(content["content"])
    return texts


def _convert_message(
    message: JsonObject,
    export: Path,
    asset_names: dict[str, str],
    record_id: str,
    parent_id: str | None,
    timestamp: str | None,
) -> Record | None:
    """Return the viewer record for one message, or None when it has no content."""
    author = message.get("author")
    role = author.get("role") if isinstance(author, dict) else None
    metadata = message.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    attachments = _list_attachments(metadata)
    parts, referenced = _convert_content(
        message.get("content"), export, asset_names, attachments
    )
    for file_id, attachment in attachments.items():
        if file_id in referenced:
            continue
        parts.append(_convert_attachment(file_id, attachment, export, asset_names))

    if not parts:
        return None
    part_tuple = tuple(parts)
    if role == "user":
        return UserRecord(
            id=record_id, parent_id=parent_id, timestamp=timestamp, parts=part_tuple
        )
    if role == "assistant":
        return AssistantRecord(
            id=record_id,
            parent_id=parent_id,
            timestamp=timestamp,
            model=metadata.get("model_slug"),
            parts=part_tuple,
        )
    return CustomRecord(
        id=record_id,
        parent_id=parent_id,
        timestamp=timestamp,
        custom_type=role or "message",
        raw={"author": author, "parts": [to_json(part) for part in parts]},
    )


def _list_attachments(metadata: JsonObject) -> dict[str, JsonObject]:
    """Return the attachment entries of a message by file id."""
    found: dict[str, JsonObject] = {}
    attachments = metadata.get("attachments")
    if not isinstance(attachments, list):
        return found
    for attachment in attachments:
        if not isinstance(attachment, dict):
            continue
        file_id = attachment.get("id") or attachment.get("file_id")
        if file_id:
            found[str(file_id)] = attachment
    return found


def _convert_content(
    content: Any,
    export: Path,
    asset_names: dict[str, str],
    attachments: dict[str, JsonObject],
) -> tuple[list[Part], set[str]]:
    """Return the viewer parts of a message and the file ids that they show."""
    if not isinstance(content, dict):
        return [], set()
    kind = content.get("content_type")
    if kind == "thoughts":
        return _convert_thoughts(content), set()
    if kind == "reasoning_recap":
        text = content.get("content")
        return ([ThinkingPart(text=text)] if text else []), set()

    parts: list[Part] = []
    referenced: set[str] = set()
    for part in content.get("parts") or []:
        converted, file_ids = _convert_part(part, export, asset_names, attachments)
        referenced.update(file_ids)
        if converted is None:
            continue
        if isinstance(converted, list):
            parts.extend(converted)
        else:
            parts.append(converted)
    if not parts and isinstance(content.get("content"), str):
        parts.append(TextPart(text=content["content"]))
    return parts, referenced


def _convert_thoughts(content: JsonObject) -> list[Part]:
    """Return one thinking part for each thought that has text."""
    parts: list[Part] = []
    for thought in content.get("thoughts") or []:
        if not isinstance(thought, dict):
            continue
        text = thought.get("content") or thought.get("summary")
        if text:
            parts.append(ThinkingPart(text=text))
    return parts


def _convert_part(
    part: Any,
    export: Path,
    asset_names: dict[str, str],
    attachments: dict[str, JsonObject],
) -> tuple[Part | list[Part] | None, set[str]]:
    """Return the viewer part for one content part and the file ids it shows.

    The part is None for content that the viewer does not show.
    """
    if isinstance(part, str):
        return TextPart(text=part), set()
    if not isinstance(part, dict):
        return UnknownPart(raw=part), set()

    kind = part.get("content_type") or part.get("type")
    if kind == "audio_transcription":
        text = part.get("text")
        return (TextPart(text=text) if text else None), set()
    if kind in ("image_asset_pointer", "audio_asset_pointer"):
        file_id = _read_file_id(part.get("asset_pointer"))
        converted = _convert_pointer(part, file_id, export, asset_names, attachments)
        return converted, ({file_id} if file_id else set())
    if kind == "real_time_user_audio_video_asset_pointer":
        audio = part.get("audio_asset_pointer")
        if not isinstance(audio, dict):
            return None, set()
        file_id = _read_file_id(audio.get("asset_pointer"))
        converted = _convert_pointer(audio, file_id, export, asset_names, attachments)
        return converted, ({file_id} if file_id else set())
    if kind == "app_pairing_content":
        return None, set()
    if isinstance(part.get("text"), str):
        return TextPart(text=part["text"]), set()
    return UnknownPart(raw=part), set()


def _convert_pointer(
    pointer: JsonObject,
    file_id: str | None,
    export: Path,
    asset_names: dict[str, str],
    attachments: dict[str, JsonObject],
) -> Part | None:
    """Return an image or attachment part for a file that is in the export."""
    if not file_id:
        return None
    filename = _find_asset_file(export, file_id)
    if filename is None:
        return None
    attachment = attachments.get(file_id, {})
    name = attachment.get("name") or asset_names.get(filename, filename)
    mime_type = attachment.get("mime_type") or _detect_content_type(
        export / filename, name
    )
    size = pointer.get("size_bytes") or attachment.get("size")
    width = pointer.get("width") or None
    height = pointer.get("height") or None
    if mime_type.startswith("image/"):
        return ImagePart(
            file=filename,
            name=name,
            mime_type=mime_type,
            size=size,
            width=width,
            height=height,
        )
    return AttachmentPart(
        file=filename,
        name=name,
        mime_type=mime_type,
        size=size,
        width=width,
        height=height,
    )


def _convert_attachment(
    file_id: str, attachment: JsonObject, export: Path, asset_names: dict[str, str]
) -> Part:
    """Return a part for an attachment that no content part shows.

    The part is marked ``unavailable`` when the export does not hold the file.
    """
    filename = _find_asset_file(export, file_id)
    name = attachment.get("name")
    if filename:
        name = name or asset_names.get(filename, filename)
        mime_type = attachment.get("mime_type") or _detect_content_type(
            export / filename, name
        )
    else:
        mime_type = attachment.get("mime_type") or "application/octet-stream"
    resolved_name = name or file_id
    size = attachment.get("size")
    if filename and mime_type.startswith("image/"):
        return ImagePart(
            file=filename,
            name=resolved_name,
            mime_type=mime_type,
            size=size,
        )
    return AttachmentPart(
        file=filename,
        name=resolved_name,
        mime_type=mime_type,
        size=size,
        unavailable=filename is None,
    )


def _find_asset_file(export: Path, file_id: str) -> str | None:
    """Return the name of the ``.dat`` file for ``file_id`` when the export has it."""
    filename = file_id if file_id.endswith(".dat") else f"{file_id}.dat"
    path = export / filename
    if path.is_file() and not path.is_symlink():
        return filename
    return None


def _read_file_id(pointer: Any) -> str | None:
    """Return the file id in an asset pointer such as ``file-service://file-abc``."""
    if not isinstance(pointer, str):
        return None
    return pointer.split("://", 1)[-1]


def _follow_redirects(record_id: Any, redirects: dict[str, str | None]) -> str | None:
    """Return the nearest shown record that ``record_id`` leads to, or None."""
    if record_id is None:
        return None
    record_id = str(record_id)
    seen: set[str] = set()
    while record_id in redirects and record_id not in seen:
        seen.add(record_id)
        record_id = redirects[record_id]
        if record_id is None:
            return None
    return record_id


def _to_timestamp(value: Any) -> str | None:
    """Return an ISO 8601 timestamp for a Unix time in seconds or a string."""
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(value, UTC).isoformat()
        except OverflowError, OSError, ValueError:
            return None
    return value if isinstance(value, str) else None


def _detect_content_type(path: Path, name: str) -> str:
    """Return the content type of an attachment from its first bytes or its name.

    Export files all end in ``.dat``, so the file content decides first.
    """
    try:
        with open(path, "rb") as handle:
            head = handle.read(512)
    except OSError:
        return "application/octet-stream"
    sniffed = _sniff_content_type(head)
    if sniffed is not None:
        return sniffed
    if Path(name).suffix.lower() in (".txt", ".tex"):
        return "text/plain; charset=utf-8"
    return "application/octet-stream"


def _sniff_content_type(head: bytes) -> str | None:
    """Return the content type that the first bytes of a file identify, or None."""
    for signature, content_type in _SIGNATURES:
        if head.startswith(signature):
            return content_type
    if head.startswith(b"RIFF") and head[8:12] in _RIFF_FORMATS:
        return _RIFF_FORMATS[head[8:12]]
    if head.startswith(b"%PDF"):
        return "application/pdf"
    if b"<svg" in head.lstrip(b"\xef\xbb\xbf\x00\t\r\n ")[:256].lower():
        return "image/svg+xml"
    if head.startswith(b"PK\x03\x04"):
        return "application/zip"
    return None


HARNESS = ChatGpt()
