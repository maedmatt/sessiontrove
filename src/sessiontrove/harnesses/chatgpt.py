"""ChatGPT harness.

ChatGPT does not store conversations on the computer, so this harness has no
sources. The viewer reads a data export that the user downloaded from ChatGPT.
An export is a directory with ``conversations-*.json`` files, each of which
holds a list of conversations, next to the attachment files, which are named
``<file id>.dat``.
"""

from __future__ import annotations

import os
import stat
import threading
import warnings
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sessiontrove.authors import build_user_record
from sessiontrove.harness import (
    Asset,
    Harness,
    Host,
    JsonObject,
    Source,
)
from sessiontrove.harnesses._common import (
    READER_ERRORS,
    follow_redirects,
    format_preview,
    iter_sessions,
    list_files,
    list_subdirs,
    non_empty_str,
    read_json_file,
    safe_convert,
    timestamp_from_epoch,
)
from sessiontrove.records import (
    AssistantRecord,
    AttachmentPart,
    Author,
    CustomRecord,
    ImagePart,
    Part,
    Record,
    RecordHeader,
    Session,
    TextPart,
    ThinkingPart,
    Transcript,
    UnknownPart,
    UserRecord,
    to_json,
)
from sessiontrove.text_format import replace_surrogates

# First bytes of a file and the content type they identify.
_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)
# Format name at bytes 8 to 12 of a RIFF file and its content type.
_RIFF_FORMATS = {b"WEBP": "image/webp", b"WAVE": "audio/wav"}
_EMPTY_CONTENT_VALUES: tuple[Any, ...] = (None, "", [], {})
_RECOGNIZED_CONTENT_TYPES = frozenset(
    {"text", "multimodal_text", "code", "execution_output"}
)
_SHARD_CACHE_SIZE = 16

type _FileStamp = tuple[str, int, int, int, int]


@dataclass(frozen=True, slots=True)
class _CachedShard:
    """Decoded conversations of one shard file, in file order and by id."""

    items: tuple[tuple[str, JsonObject], ...]
    by_id: dict[str, list[JsonObject]]


_CACHE_LOCK = threading.Lock()
_SHARD_CACHE: OrderedDict[_FileStamp, _CachedShard] = OrderedDict()
_ASSET_NAMES_CACHE: OrderedDict[_FileStamp, dict[str, str]] = OrderedDict()


class ChatGpt(Harness):
    """Conversations and attachments of a downloaded ChatGPT data export."""

    name = "chatgpt"

    def sources(self, host: Host) -> Sequence[Source]:
        return ()

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        for shard in list_files(store_dir, suffixes=(".json",), recursive=False):
            if not shard.name.startswith("conversations-"):
                continue
            yield from iter_sessions(
                _read_shard(shard).items,
                lambda item, s=shard: _summarize(s, item[0], item[1]),
            )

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
            parent = follow_redirects(node.get("parent"), redirects)
            message = node.get("message")
            if not isinstance(message, dict):
                redirects[record_id] = parent
                continue
            header = RecordHeader(
                id=record_id,
                parent_id=parent,
                timestamp=timestamp_from_epoch(message.get("create_time")),
            )
            entries = safe_convert(
                lambda m=message, h=header: _convert_message(m, export, asset_names, h),
                header,
                message,
            )
            if not entries:
                redirects[record_id] = parent
                continue
            records.extend(entries)

        current = follow_redirects(conversation.get("current_node"), redirects)
        return Transcript(
            agent=self.name,
            records=tuple(records),
            session_id=session.key,
            title=non_empty_str(conversation.get("title")),
            started=timestamp_from_epoch(conversation.get("create_time")),
            current_node=current,
        )

    def asset(self, session: Session, filename: str) -> Asset | None:
        if Path(filename).name != filename or not filename.endswith(".dat"):
            return None
        try:
            conversation = _load_conversation(session)
        except OSError:
            return None
        if filename not in _conversation_asset_filenames(conversation):
            return None
        export = session.path.parent
        path = export / filename
        if path.is_symlink() or not path.is_file():
            return None
        name = _read_asset_names(export).get(filename, filename)
        return Asset(path, _detect_content_type(path, name), name)

    def store_dirs(self, root: Path) -> Iterator[tuple[str, Path]]:
        """Yield each ChatGPT export directory found below ``root``."""
        for export in _list_exports(root):
            yield "", export


def _list_exports(root: Path) -> list[Path]:
    """Return the export directories at ``root``, below it, and in ``chatGPT/``."""
    if root.is_symlink() or not root.is_dir():
        return []
    children = list_subdirs(root)
    candidates = [root, *children]
    account = root / "chatGPT"
    if account in children:
        candidates += list_subdirs(account)
    return [path for path in candidates if any(path.glob("conversations-*.json"))]


def _summarize(shard: Path, conversation_id: str, conversation: JsonObject) -> Session:
    """Return the session row of one ChatGPT conversation object."""
    preview, author, sender = _read_preview(conversation, shard.parent)
    return Session(
        path=shard,
        key=conversation_id,
        name=conversation_id,
        session_id=conversation_id,
        title=non_empty_str(conversation.get("title")),
        preview=preview,
        started=timestamp_from_epoch(conversation.get("create_time")),
        updated=timestamp_from_epoch(conversation.get("update_time")),
        author=author,
        sender=sender,
    )


def _file_stamp(path: Path) -> _FileStamp | None:
    """Return a regular-file identity stamp for ``path``, or None for links/missing."""
    try:
        status = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(status.st_mode):
        return None
    return (
        os.path.realpath(path),
        status.st_dev,
        status.st_ino,
        status.st_mtime_ns,
        status.st_size,
    )


def _read_shard(shard: Path) -> _CachedShard:
    """Decode ``shard`` once per file state, reusing a bounded LRU cache."""
    stamp = _file_stamp(shard)
    if stamp is None:
        return _CachedShard((), {})
    with _CACHE_LOCK:
        cached = _SHARD_CACHE.get(stamp)
        if cached is not None:
            _SHARD_CACHE.move_to_end(stamp)
            return cached
    conversations = read_json_file(shard)
    if not isinstance(conversations, list):
        message = f"cannot read the conversations in {str(shard)!r}"
        warnings.warn(message, UserWarning, stacklevel=2)
        return _CachedShard((), {})
    items: list[tuple[str, JsonObject]] = []
    by_id: dict[str, list[JsonObject]] = {}
    for conversation in conversations:
        if not isinstance(conversation, dict):
            continue
        conversation_id = conversation.get("id") or conversation.get("conversation_id")
        if conversation_id:
            cid = replace_surrogates(str(conversation_id))
            items.append((cid, conversation))
            by_id.setdefault(cid, []).append(conversation)
    result = _CachedShard(tuple(items), by_id)
    with _CACHE_LOCK:
        _SHARD_CACHE[stamp] = result
        _SHARD_CACHE.move_to_end(stamp)
        while len(_SHARD_CACHE) > _SHARD_CACHE_SIZE:
            _SHARD_CACHE.popitem(last=False)
    return result


def _load_conversation(session: Session) -> JsonObject:
    """Return the conversation that ``session`` refers to.

    Of several with the same id, the first that can be summarized is listed, so
    the same one is returned here.
    """
    for conversation in _read_shard(session.path).by_id.get(session.key, ()):
        try:
            _summarize(session.path, session.key, conversation)
        except READER_ERRORS:
            continue
        return conversation
    raise OSError(f"conversation not found in {session.path}")


def _read_asset_names(export: Path) -> dict[str, str]:
    """Return the original file name of each attachment file in the export."""
    path = export / "conversation_asset_file_names.json"
    stamp = _file_stamp(path)
    if stamp is None:
        return {}
    with _CACHE_LOCK:
        cached = _ASSET_NAMES_CACHE.get(stamp)
        if cached is not None:
            _ASSET_NAMES_CACHE.move_to_end(stamp)
            return cached
    value = read_json_file(path)
    if not isinstance(value, dict):
        return {}
    names = {
        key: name
        for key, name in value.items()
        if isinstance(key, str) and isinstance(name, str)
    }
    with _CACHE_LOCK:
        _ASSET_NAMES_CACHE[stamp] = names
        _ASSET_NAMES_CACHE.move_to_end(stamp)
        while len(_ASSET_NAMES_CACHE) > _SHARD_CACHE_SIZE:
            _ASSET_NAMES_CACHE.popitem(last=False)
    return names


def _read_preview(
    conversation: JsonObject, export: Path
) -> tuple[str, Author | None, str | None]:
    """Return ``(preview, author, sender)`` from the first non-system user turns."""
    mapping = conversation.get("mapping")
    if not isinstance(mapping, dict):
        return "", None, None
    author: Author | None = None
    sender: str | None = None
    preview = ""
    placeholder = RecordHeader(id="preview")
    for node in mapping.values():
        message = node.get("message") if isinstance(node, dict) else None
        if not isinstance(message, dict):
            continue
        msg_author_obj = message.get("author")
        if not isinstance(msg_author_obj, dict) or msg_author_obj.get("role") != "user":
            continue
        converted = _convert_message(message, export, {}, placeholder)
        if not isinstance(converted, UserRecord) or converted.author == "system":
            continue
        if author is None:
            author, sender = converted.author, converted.sender
        if not preview:
            texts = [
                part.text
                for part in converted.parts
                if isinstance(part, TextPart) and part.text
            ]
            preview = format_preview(" ".join(texts))
        if author is not None and preview:
            break
    return preview, author, sender


def _convert_message(
    message: JsonObject,
    export: Path,
    asset_names: dict[str, str],
    header: RecordHeader,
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
        return build_user_record(header, part_tuple)
    if role == "assistant":
        return AssistantRecord(
            header=header, model=metadata.get("model_slug"), parts=part_tuple
        )
    return CustomRecord(
        header=header,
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
        return ([UnknownPart(raw=content)] if content else []), set()
    kind = content.get("content_type")
    if kind == "thoughts":
        return _convert_thoughts(content), set()
    if kind == "reasoning_recap":
        text = content.get("content")
        return ([ThinkingPart(text=text)] if text else []), set()

    parts, referenced = _convert_parts(
        content.get("parts"), export, asset_names, attachments
    )
    if parts:
        return parts, referenced
    text = non_empty_str(content.get("text")) or non_empty_str(content.get("content"))
    if text is not None:
        return [TextPart(text=text)], referenced
    if _has_unrecognized_content(content, kind):
        return [UnknownPart(raw=content)], referenced
    return [], referenced


def _convert_parts(
    raw_parts: Any,
    export: Path,
    asset_names: dict[str, str],
    attachments: dict[str, JsonObject],
) -> tuple[list[Part], set[str]]:
    """Convert a list of content parts into viewer parts and referenced file ids."""
    if not isinstance(raw_parts, list):
        return [], set()
    parts: list[Part] = []
    referenced: set[str] = set()
    for part in raw_parts:
        converted, file_id = _convert_part(part, export, asset_names, attachments)
        if file_id:
            referenced.add(file_id)
        if converted is not None:
            parts.append(converted)
    return parts, referenced


def _has_unrecognized_content(content: JsonObject, kind: Any) -> bool:
    """Return whether ``content`` holds non-empty unrecognized data."""
    if kind in _RECOGNIZED_CONTENT_TYPES:
        return False
    if kind is None and isinstance(content.get("parts"), list):
        return False
    return any(
        value not in _EMPTY_CONTENT_VALUES
        for key, value in content.items()
        if key != "content_type"
    )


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
) -> tuple[Part | None, str | None]:
    """Return the viewer part for one content part and any file id it shows.

    The part is None for content that the viewer does not show.
    """
    if isinstance(part, str):
        return TextPart(text=part), None
    if not isinstance(part, dict):
        return UnknownPart(raw=part), None

    kind = part.get("content_type") or part.get("type")
    if kind == "audio_transcription":
        text = part.get("text")
        return (TextPart(text=text) if text else None), None
    if kind in ("image_asset_pointer", "audio_asset_pointer"):
        file_id = _read_file_id(part.get("asset_pointer"))
        return _convert_pointer(
            part, file_id, export, asset_names, attachments
        ), file_id
    if kind == "real_time_user_audio_video_asset_pointer":
        audio = part.get("audio_asset_pointer")
        if not isinstance(audio, dict):
            return None, None
        file_id = _read_file_id(audio.get("asset_pointer"))
        return _convert_pointer(
            audio, file_id, export, asset_names, attachments
        ), file_id
    if kind == "app_pairing_content":
        return None, None
    if isinstance(part.get("text"), str):
        return TextPart(text=part["text"]), None
    return UnknownPart(raw=part), None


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
    if mime_type.startswith("image/"):
        return ImagePart(file=filename, name=name, mime_type=mime_type)
    return AttachmentPart(file=filename, name=name, mime_type=mime_type, size=size)


def _convert_attachment(
    file_id: str, attachment: JsonObject, export: Path, asset_names: dict[str, str]
) -> Part:
    """Return a part for an attachment that no content part shows."""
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
        return ImagePart(file=filename, name=resolved_name, mime_type=mime_type)
    return AttachmentPart(
        file=filename,
        name=resolved_name,
        mime_type=mime_type,
        size=size,
    )


def _part_file_id(part: Any) -> str | None:
    """Return the file id referenced by a media asset pointer part, or None."""
    if not isinstance(part, dict):
        return None
    kind = part.get("content_type") or part.get("type")
    if kind in ("image_asset_pointer", "audio_asset_pointer"):
        return _read_file_id(part.get("asset_pointer"))
    if kind == "real_time_user_audio_video_asset_pointer":
        audio = part.get("audio_asset_pointer")
        return (
            _read_file_id(audio.get("asset_pointer"))
            if isinstance(audio, dict)
            else None
        )
    return None


def _message_file_ids(message: JsonObject) -> Iterator[str]:
    """Yield every attachment or media pointer file id referenced by ``message``."""
    metadata = message.get("metadata")
    if isinstance(metadata, dict):
        yield from _list_attachments(metadata)
    content = message.get("content")
    if isinstance(content, dict):
        parts = content.get("parts")
        for part in parts if isinstance(parts, list) else []:
            file_id = _part_file_id(part)
            if file_id:
                yield file_id


def _conversation_asset_filenames(conversation: JsonObject) -> set[str]:
    """Return the ``.dat`` filenames referenced by ``conversation``."""
    mapping = conversation.get("mapping")
    if not isinstance(mapping, dict):
        return set()
    filenames: set[str] = set()
    for node in mapping.values():
        message = node.get("message") if isinstance(node, dict) else None
        if not isinstance(message, dict):
            continue
        for file_id in _message_file_ids(message):
            name = _asset_filename(file_id)
            if name is not None:
                filenames.add(name)
    return filenames


def _asset_filename(file_id: str) -> str | None:
    """Return the safe ``.dat`` filename for ``file_id``, or None if unsafe."""
    filename = file_id if file_id.endswith(".dat") else f"{file_id}.dat"
    return filename if Path(filename).name == filename else None


def _find_asset_file(export: Path, file_id: str) -> str | None:
    """Return the name of the ``.dat`` file for ``file_id`` when the export has it."""
    filename = _asset_filename(file_id)
    if filename is None:
        return None
    path = export / filename
    if path.is_file() and not path.is_symlink():
        return filename
    return None


def _read_file_id(pointer: Any) -> str | None:
    """Return the file id in an asset pointer such as ``file-service://file-abc``."""
    if not isinstance(pointer, str):
        return None
    return pointer.split("://", 1)[-1]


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
