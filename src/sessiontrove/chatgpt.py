"""Read ChatGPT data exports without changing them."""

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

_PREVIEW_CHARS = 160


@dataclass(frozen=True, slots=True)
class Session:
    export: Path
    shard: Path
    conversation_id: str


def find(root: Path) -> list[tuple[dict, Session]]:
    """Return every conversation in a ChatGPT export below ``root``."""

    root = Path(os.path.abspath(root))
    found = []
    for export in _exports(root):
        for shard in sorted(export.glob("conversations-*.json")):
            if shard.is_symlink() or not shard.is_file():
                continue
            conversations = _read_json(shard)
            if not isinstance(conversations, list):
                continue
            for conversation in conversations:
                if not isinstance(conversation, dict):
                    continue
                conversation_id = conversation.get("id") or conversation.get(
                    "conversation_id"
                )
                if not conversation_id:
                    continue
                relative = shard.relative_to(root).as_posix()
                summary = {
                    "id": f"chatgpt:{relative}#{conversation_id}",
                    "name": str(conversation_id),
                    "session_id": str(conversation_id),
                    "title": conversation.get("title"),
                    "preview": _preview(conversation),
                    "started": _timestamp(conversation.get("create_time")),
                    "agent": "chatgpt",
                    "machine": "",
                }
                found.append(
                    (
                        summary,
                        Session(export, shard, str(conversation_id)),
                    )
                )
    return found


def parse(session: Session) -> dict:
    """Parse one conversation into the viewer's neutral record format."""

    conversation = _conversation(session)
    asset_names = _asset_names(session.export)
    records = []
    redirects = {}

    mapping = conversation.get("mapping")
    if not isinstance(mapping, dict):
        mapping = {}
    for key, node in mapping.items():
        if not isinstance(node, dict):
            continue
        record_id = str(node.get("id") or key)
        parent = _redirect(node.get("parent"), redirects)
        message = node.get("message")
        if not isinstance(message, dict):
            redirects[record_id] = parent
            continue
        entry = _message(message, session.export, asset_names)
        if entry is None:
            redirects[record_id] = parent
            continue
        entry.update(
            id=record_id,
            parentId=parent,
            timestamp=_timestamp(message.get("create_time")),
        )
        records.append(entry)

    current = _redirect(conversation.get("current_node"), redirects)
    meta = {
        "session_id": session.conversation_id,
        "title": conversation.get("title"),
        "started": _timestamp(conversation.get("create_time")),
        "updated": _timestamp(conversation.get("update_time")),
        "current_node": current,
    }
    return {"agent": "chatgpt", "meta": meta, "records": records}


def asset(session: Session, filename: str) -> tuple[Path, str, str] | None:
    """Resolve one exported attachment, restricted to its export directory."""

    if Path(filename).name != filename or not filename.endswith(".dat"):
        return None
    path = session.export / filename
    if path.is_symlink() or not path.is_file():
        return None
    name = _asset_names(session.export).get(filename, filename)
    return path, _mime_type(path, name), name


def _exports(root: Path) -> list[Path]:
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


def _conversation(session: Session) -> dict:
    conversations = _read_json(session.shard)
    if isinstance(conversations, list):
        for conversation in conversations:
            if not isinstance(conversation, dict):
                continue
            conversation_id = conversation.get("id") or conversation.get(
                "conversation_id"
            )
            if str(conversation_id) == session.conversation_id:
                return conversation
    raise OSError(f"conversation not found in {session.shard}")


def _read_json(path: Path):
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _asset_names(export: Path) -> dict[str, str]:
    value = _read_json(export / "conversation_asset_file_names.json")
    if not isinstance(value, dict):
        return {}
    return {
        key: name
        for key, name in value.items()
        if isinstance(key, str) and isinstance(name, str)
    }


def _preview(conversation: dict) -> str:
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
        text = " ".join(_text_parts(message.get("content")))
        text = " ".join(text.split())
        if text:
            return text[:_PREVIEW_CHARS]
    return ""


def _text_parts(content) -> list[str]:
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


def _message(message: dict, export: Path, asset_names: dict[str, str]) -> dict | None:
    author = message.get("author")
    role = author.get("role") if isinstance(author, dict) else None
    metadata = message.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    attachments = _attachments(metadata)
    parts, referenced = _content_parts(
        message.get("content"), export, asset_names, attachments
    )
    for file_id, attachment in attachments.items():
        if file_id in referenced:
            continue
        parts.append(_attachment_part(file_id, attachment, export, asset_names))

    if not parts:
        return None
    if role == "user":
        return {"kind": "user", "parts": parts}
    if role == "assistant":
        return {
            "kind": "assistant",
            "model": metadata.get("model_slug"),
            "parts": parts,
        }
    return {
        "kind": "custom",
        "customType": role or "message",
        "raw": {"author": author, "parts": parts},
    }


def _attachments(metadata: dict) -> dict[str, dict]:
    found = {}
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


def _content_parts(
    content, export: Path, asset_names: dict[str, str], attachments: dict[str, dict]
) -> tuple[list[dict], set[str]]:
    if not isinstance(content, dict):
        return [], set()
    kind = content.get("content_type")
    if kind == "thoughts":
        parts = []
        for thought in content.get("thoughts") or []:
            if not isinstance(thought, dict):
                continue
            text = thought.get("content") or thought.get("summary")
            if text:
                parts.append({"type": "thinking", "text": text})
        return parts, set()
    if kind == "reasoning_recap":
        text = content.get("content")
        return ([{"type": "thinking", "text": text}] if text else []), set()

    parts = []
    referenced = set()
    for part in content.get("parts") or []:
        converted, file_ids = _part(part, export, asset_names, attachments)
        referenced.update(file_ids)
        if converted is None:
            continue
        if isinstance(converted, list):
            parts.extend(converted)
        else:
            parts.append(converted)
    if not parts and isinstance(content.get("content"), str):
        parts.append({"type": "text", "text": content["content"]})
    return parts, referenced


def _part(
    part, export: Path, asset_names: dict[str, str], attachments: dict[str, dict]
) -> tuple[dict | list[dict] | None, set[str]]:
    if isinstance(part, str):
        return {"type": "text", "text": part}, set()
    if not isinstance(part, dict):
        return {"type": "unknown", "raw": part}, set()

    kind = part.get("content_type") or part.get("type")
    if kind == "audio_transcription":
        text = part.get("text")
        return ({"type": "text", "text": text} if text else None), set()
    if kind in ("image_asset_pointer", "audio_asset_pointer"):
        file_id = _file_id(part.get("asset_pointer"))
        converted = _pointer_part(part, file_id, export, asset_names, attachments)
        return converted, ({file_id} if file_id else set())
    if kind == "real_time_user_audio_video_asset_pointer":
        audio = part.get("audio_asset_pointer")
        if not isinstance(audio, dict):
            return None, set()
        file_id = _file_id(audio.get("asset_pointer"))
        converted = _pointer_part(audio, file_id, export, asset_names, attachments)
        return converted, ({file_id} if file_id else set())
    if kind == "app_pairing_content":
        return None, set()
    if isinstance(part.get("text"), str):
        return {"type": "text", "text": part["text"]}, set()
    return {"type": "unknown", "raw": part}, set()


def _pointer_part(
    pointer: dict,
    file_id: str | None,
    export: Path,
    asset_names: dict[str, str],
    attachments: dict[str, dict],
) -> dict | None:
    if not file_id:
        return None
    filename = _physical_file(export, file_id)
    if filename is None:
        return None
    attachment = attachments.get(file_id, {})
    name = attachment.get("name") or asset_names.get(filename, filename)
    mime_type = attachment.get("mime_type") or _mime_type(export / filename, name)
    size = pointer.get("size_bytes") or attachment.get("size")
    result = {
        "type": "image" if mime_type.startswith("image/") else "attachment",
        "file": filename,
        "name": name,
        "mimeType": mime_type,
        "size": size,
    }
    for dimension in ("width", "height"):
        if pointer.get(dimension):
            result[dimension] = pointer[dimension]
    return result


def _attachment_part(
    file_id: str, attachment: dict, export: Path, asset_names: dict[str, str]
) -> dict:
    filename = _physical_file(export, file_id)
    name = attachment.get("name")
    if filename:
        name = name or asset_names.get(filename, filename)
        mime_type = attachment.get("mime_type") or _mime_type(export / filename, name)
    else:
        mime_type = attachment.get("mime_type") or "application/octet-stream"
    result = {
        "type": "image"
        if filename and mime_type.startswith("image/")
        else "attachment",
        "name": name or file_id,
        "mimeType": mime_type,
        "size": attachment.get("size"),
    }
    if filename:
        result["file"] = filename
    else:
        result["unavailable"] = True
    return result


def _physical_file(export: Path, file_id: str) -> str | None:
    filename = file_id if file_id.endswith(".dat") else f"{file_id}.dat"
    path = export / filename
    if path.is_file() and not path.is_symlink():
        return filename
    return None


def _file_id(pointer) -> str | None:
    if not isinstance(pointer, str):
        return None
    return pointer.split("://", 1)[-1]


def _redirect(record_id, redirects: dict) -> str | None:
    if record_id is None:
        return None
    record_id = str(record_id)
    seen = set()
    while record_id in redirects and record_id not in seen:
        seen.add(record_id)
        record_id = redirects[record_id]
        if record_id is None:
            return None
    return record_id


def _timestamp(value) -> str | None:
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(value, UTC).isoformat()
        except (OverflowError, OSError, ValueError):
            return None
    return value if isinstance(value, str) else None


def _mime_type(path: Path, name: str) -> str:
    try:
        with open(path, "rb") as handle:
            head = handle.read(512)
    except OSError:
        return "application/octet-stream"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith(b"RIFF") and head[8:12] == b"WAVE":
        return "audio/wav"
    if head.startswith(b"%PDF"):
        return "application/pdf"
    if b"<svg" in head.lstrip(b"\xef\xbb\xbf\x00\t\r\n ")[:256].lower():
        return "image/svg+xml"
    if head.startswith(b"PK\x03\x04"):
        return "application/zip"
    if Path(name).suffix.lower() in (".txt", ".tex"):
        return "text/plain; charset=utf-8"
    return "application/octet-stream"
