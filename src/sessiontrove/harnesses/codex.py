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
import re
from collections import Counter
from collections.abc import Callable, Generator, Iterator, Sequence
from compression import zstd
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TextIO

from sessiontrove.authors import build_user_record, classify_text
from sessiontrove.harness import Harness, Host, JsonObject, Source
from sessiontrove.harnesses._common import (
    READER_ERRORS,
    build_context_items,
    chain_records,
    format_preview,
    format_tool_definitions,
    iter_head_records,
    iter_json_lines,
    iter_sessions,
    list_files,
    non_empty_str,
    real_dir,
    safe_convert,
    unreadable_line_record,
)
from sessiontrove.records import (
    AssistantRecord,
    Author,
    CompactionRecord,
    ContextItem,
    CustomRecord,
    ModelChangeRecord,
    Part,
    Record,
    RecordHeader,
    Session,
    SessionContext,
    TextPart,
    ThinkingLevelRecord,
    ThinkingPart,
    ToolCallPart,
    ToolResultRecord,
    Transcript,
    UnknownPart,
    UnknownRecord,
)

# Codex compresses a finished rollout with zstd and keeps the name of the
# uncompressed file as a prefix.
_ROLLOUT_PATTERNS = ("*.jsonl", "*.jsonl.zst")
_ROLLOUT_SUFFIXES = (".jsonl", ".jsonl.zst")
_OLDER_COPY_NOTE = (
    "The newest archived copy of this session is damaged. This is the other copy."
)
# Texts with the role ``user`` that Codex itself writes.
_ADDED_MESSAGE_RE = re.compile(
    r"\s*(?:# AGENTS\.md instructions\b|<(environment_context|user_instructions|"
    r"turn_aborted|subagent_notification|recommended_plugins|skill|"
    r"in-app-browser-context|external_codex_apps_open_page|"
    r"guardian_tool_descriptions)(?:\s[^>]*)?>)"
)
# Fields of a turn that repeat a message, except when Codex saved no message.
_TURN_FIELD_NAMES = ("developer_instructions", "user_instructions")
_AGENTS_HEADING_RE = re.compile(r"\s*# AGENTS\.md instructions[^\n]*\n")
_WRAPPING_TAG_RE = re.compile(r"<(INSTRUCTIONS|user_instructions)>(.*)</\1>", re.DOTALL)
_LEADING_TAG_RE = re.compile(r"\s*<([A-Za-z][\w-]{0,60})")
_ROLLOUT_DIRS = ("sessions", "archived_sessions")
_SKIPPED_EVENTS = frozenset(
    {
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
)
_SKIPPED_ITEMS = frozenset({"message", "ghost_snapshot"})
_SKIPPED_RECORDS = frozenset(
    {
        "world_state",
        "inter_agent_communication_metadata",
        "token_usage_record",
    }
)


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
            Source(
                path=codex_dir / "history.jsonl",
                target=Path("history.jsonl"),
                is_file=True,
            ),
            Source(
                path=codex_dir / "session_index.jsonl",
                target=Path("session_index.jsonl"),
                is_file=True,
            ),
        )

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        titles = _read_titles(store_dir / "session_index.jsonl")
        return iter_sessions(
            _list_session_groups(store_dir),
            lambda paths: _summarize_group(paths, titles),
        )

    def parse(self, session: Session) -> Transcript:
        transcript, note = _read_newest_copy(
            session, lambda path: self._parse_rollout(session, path)
        )
        return replace(transcript, note=note)

    def context(self, session: Session) -> SessionContext:
        items, note = _read_newest_copy(session, _read_context)
        return SessionContext(items, note)

    # Private methods.

    def _parse_rollout(self, session: Session, path: Path) -> Transcript:
        """Return the transcript in ``path``."""
        records: list[Record] = []
        session_id: str | None = None
        started: str | None = None
        cwd: str | None = None
        saw_meta = False
        tool_names: dict[Any, Any] = {}
        context = _TurnContext()
        with _open_rollout(path) as handle:
            for number, line, record in iter_json_lines(handle):
                if record is None:
                    records.append(unreadable_line_record(number, line))
                    continue
                if record.get("type") == "session_meta" and not saw_meta:
                    payload = record.get("payload")
                    if isinstance(payload, dict):
                        session_id = non_empty_str(payload.get("id"))
                        started = non_empty_str(
                            payload.get("timestamp")
                        ) or non_empty_str(record.get("timestamp"))
                        cwd = non_empty_str(payload.get("cwd"))
                        saw_meta = True
                        continue
                header = RecordHeader(
                    id=f"line-{number}",
                    timestamp=non_empty_str(record.get("timestamp")),
                )
                entries = safe_convert(
                    lambda r=record, h=header: _convert_record(
                        r, tool_names, context, h
                    ),
                    header,
                    record,
                )
                for offset, item in enumerate(entries):
                    if len(entries) > 1:
                        item = replace(
                            item,
                            header=replace(item.header, id=f"line-{number}-{offset}"),
                        )
                    records.append(item)
        return Transcript(
            agent=self.name,
            records=chain_records(records),
            session_id=session_id,
            title=session.title or _title_for_session(session, session_id),
            started=started,
            cwd=cwd,
        )


def _read_newest_copy[T](
    session: Session, read: Callable[[Path], T]
) -> tuple[T, str | None]:
    """Read the newest readable copy of a rollout, with a note if it is older.

    Raises:
      OSError: No copy of the session can be read.
    """
    sibling = _find_sibling(session.path)
    is_older = sibling is not None and _rank_copy(sibling) > _rank_copy(session.path)
    try:
        note = session.note or (_OLDER_COPY_NOTE if is_older else None)
        return read(session.path), note
    except OSError:
        if sibling is None or not _is_same_session(sibling, session):
            raise
        return read(sibling), _OLDER_COPY_NOTE


@dataclass(frozen=True, slots=True)
class _ContextRecord:
    """The texts of one rollout item that may be context."""

    role: str
    """Role of a message, or ``meta`` or ``field`` for the other items."""
    texts: list[tuple[str, str]]
    timestamp: str | None


def _read_context(path: Path) -> tuple[ContextItem, ...]:
    """Return the base instructions and the messages that Codex itself added."""
    records: list[_ContextRecord] = []
    messages: Counter[str] = Counter()
    items: Counter[str] = Counter()
    with _open_rollout(path) as handle:
        for _, _, record in iter_json_lines(handle):
            payload = record.get("payload") if record is not None else None
            if record is None or not isinstance(payload, dict):
                continue
            if record.get("type") == "event_msg":
                is_message = payload.get("type") == "user_message"
                typed = _read_user_texts(payload) or ()
                (messages if is_message else items).update(map(_squeeze, typed))
                continue
            role, texts = _read_context_texts(record.get("type"), payload)
            if texts:
                timestamp = non_empty_str(record.get("timestamp"))
                records.append(_ContextRecord(role, texts, timestamp))
    # One message can be saved as both kinds of event, so the counts are not added.
    return _select_added(records, messages | items)


def _select_added(
    records: Sequence[_ContextRecord], typed: Counter[str]
) -> tuple[ContextItem, ...]:
    """Drop the messages in ``typed`` and the fields that repeat a message."""
    kept = [
        replace(record, texts=_drop_typed(record.texts, typed))
        if record.role == "user"
        else record
        for record in records
    ]
    saved = {
        _unwrap_instructions(text)
        for record in kept
        if record.role != "field"
        for _, text in record.texts
    }
    return tuple(
        item
        for record in kept
        for item in build_context_items(
            [
                (name, text)
                for name, text in record.texts
                if record.role != "field" or _unwrap_instructions(text) not in saved
            ],
            record.timestamp,
        )
    )


def _drop_typed(
    texts: Sequence[tuple[str, str]], typed: Counter[str]
) -> list[tuple[str, str]]:
    """Return the added texts of a user message, using up its events in ``typed``.

    Codex saves what the user typed a second time, as an event that holds either
    the whole message or its separate blocks.
    """
    whole = _squeeze("".join(text for _, text in texts))
    if typed[whole] > 0:
        typed[whole] -= 1
        return []
    added: list[tuple[str, str]] = []
    for _, text in texts:
        key = _squeeze(text)
        if typed[key] > 0:
            typed[key] -= 1
        elif match := _ADDED_MESSAGE_RE.match(text):
            added.append((match[1] or "AGENTS.md", text))
    return added


def _squeeze(text: str) -> str:
    """Return ``text`` without whitespace, which differs between the two copies."""
    return "".join(text.split())


def _unwrap_instructions(text: str) -> str:
    """Return ``text`` without the heading and the tag that Codex puts around it."""
    body = _AGENTS_HEADING_RE.sub("", text, count=1).strip()
    match = _WRAPPING_TAG_RE.fullmatch(body)
    return match[2].strip() if match else body


def _read_context_texts(
    kind: Any, payload: JsonObject
) -> tuple[str, list[tuple[str, str]]]:
    """Return the role and the ``(name, text)`` pairs of one rollout item."""
    if kind == "session_meta":
        base = payload.get("base_instructions")
        text = base.get("text") if isinstance(base, dict) else base
        prompt = [("base instructions", text)] if isinstance(text, str) else []
        return "meta", prompt + format_tool_definitions(payload.get("dynamic_tools"))
    if kind == "turn_context":
        fields = ((name, payload.get(name)) for name in _TURN_FIELD_NAMES)
        return "field", [(name, text) for name, text in fields if isinstance(text, str)]
    role = payload.get("role")
    content = payload.get("content")
    if payload.get("type") != "message" or not isinstance(content, list):
        return "", []
    if role not in ("developer", "system", "user"):
        return "", []
    texts = [
        block["text"]
        for block in content
        if isinstance(block, dict) and isinstance(block.get("text"), str)
    ]
    return role, [(f"{role}: {_read_tag(text) or 'message'}", text) for text in texts]


def _read_tag(text: str) -> str | None:
    """Return the name of the tag that ``text`` starts with, if any."""
    match = _LEADING_TAG_RE.match(text)
    return match[1] if match else None


def _list_session_groups(store_dir: Path) -> list[list[Path]]:
    """Return candidate rollout files grouped per session, preferred copy first.

    Codex compresses a finished rollout, and the archive keeps the plain file
    that it copied before. Within each pair, the file modified last comes
    first, and the compressed one comes first when both have the same time.
    """
    groups: dict[Path, list[Path]] = {}
    for rollout_dir in _ROLLOUT_DIRS:
        directory = real_dir(store_dir, rollout_dir)
        for path in list_files(directory, suffixes=_ROLLOUT_SUFFIXES):
            plain = path.with_name(path.name.removesuffix(".zst"))
            groups.setdefault(plain, []).append(path)
    return [sorted(paths, key=_rank_copy, reverse=True) for paths in groups.values()]


def _rank_copy(path: Path) -> tuple[int, bool]:
    """Return the sort key by which the preferred copy of a rollout is highest."""
    return _read_mtime_ns(path), path.name.endswith(".zst")


def _find_sibling(path: Path) -> Path | None:
    """Return the other copy of a rollout, plain or compressed, if it is a file."""
    plain_name = path.name.removesuffix(".zst")
    name = plain_name if plain_name != path.name else f"{plain_name}.zst"
    sibling = path.with_name(name)
    return sibling if sibling.is_file() and not sibling.is_symlink() else None


def _is_same_session(sibling: Path, session: Session) -> bool:
    """Return whether the other copy is a readable rollout of the same session."""
    try:
        other = _summarize(sibling, {})
    except READER_ERRORS:
        return False
    return other is not None and other.session_id == session.session_id


def _summarize_group(paths: Sequence[Path], titles: dict[str, str]) -> Session | None:
    """Return the session row of the best readable rollout in ``paths``.

    An older copy without unreadable data is preferred to a newer one with it,
    if both hold the same session.
    """
    intact = _summarize_first(paths, titles, strict=True)
    if intact is not None and intact.path == paths[0]:
        return intact
    readable = _summarize_first(paths, titles, strict=False)
    if intact is None or readable is None:
        return readable
    return intact if intact.session_id == readable.session_id else readable


def _summarize_first(
    paths: Sequence[Path], titles: dict[str, str], *, strict: bool
) -> Session | None:
    """Return the session row of the first rollout in ``paths`` that can be read."""
    for index, path in enumerate(paths):
        try:
            session = _summarize(path, titles, strict=strict)
        except READER_ERRORS:
            continue
        if session is None:
            return None
        return replace(session, note=_OLDER_COPY_NOTE) if index > 0 else session
    return None


def _read_mtime_ns(path: Path) -> int:
    """Return the modification time of ``path``, or 0 when it cannot be read."""
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


@contextmanager
def _open_rollout(path: Path) -> Generator[TextIO]:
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


def _summarize(
    path: Path, titles: dict[str, str], *, strict: bool = False
) -> Session | None:
    """Return the session row of one rollout, or None for a subagent rollout.

    Raises:
      ValueError: The file does not start with a rollout header.
    """
    with _open_rollout(path) as handle:
        header = next(iter_head_records(handle, 1, strict=strict), None)
        if header is None:
            raise ValueError(f"{path} has no rollout header")
        if isinstance(header, dict):
            payload = header.get("payload")
            if header.get("type") != "session_meta" or not isinstance(payload, dict):
                raise ValueError(f"{path} has no rollout header")
            if isinstance(payload.get("source"), dict):
                return None
        else:
            header = {}
            payload = {}
        preview, author, sender = _read_preview(handle, strict=strict)
    session_id = non_empty_str(payload.get("id"))
    return Session(
        path=path,
        name=path.name.removesuffix(".zst").removesuffix(".jsonl"),
        session_id=session_id,
        title=titles.get(session_id) if session_id else None,
        cwd=non_empty_str(payload.get("cwd")),
        started=non_empty_str(payload.get("timestamp"))
        or non_empty_str(header.get("timestamp")),
        author=author,
        sender=sender,
        preview=preview,
    )


def _read_preview(
    handle: TextIO, *, strict: bool
) -> tuple[str, Author | None, str | None]:
    """Return ``(preview, author, sender)`` from the first non-system user turns."""
    author: Author | None = None
    sender: str | None = None
    preview = ""
    for record in iter_head_records(handle, strict=strict):
        if not isinstance(record, dict) or record.get("type") != "event_msg":
            continue
        texts = _read_user_texts(record.get("payload"))
        if texts is None:
            continue
        non_empty = [text for text in texts if text]
        msg_author, msg_sender = classify_text("\n".join(non_empty))
        if msg_author == "system":
            continue
        if author is None:
            author, sender = msg_author, msg_sender
        if not preview:
            preview = format_preview(" ".join(non_empty))
        if author is not None and preview:
            break
    return preview, author, sender


def _read_user_texts(payload: Any) -> list[str] | None:
    """Return text parts of a user message event, or None for other events."""
    if not isinstance(payload, dict):
        return None
    if payload.get("type") == "user_message":
        text = payload.get("message")
        return [text] if isinstance(text, str) else []
    item = payload.get("item")
    if payload.get("type") != "item_completed" or not isinstance(item, dict):
        return None
    if item.get("type") != "UserMessage":
        return None
    content = item.get("content")
    if not isinstance(content, list):
        return []
    parts = [_convert_part(part) for part in content]
    return [part.text for part in parts if isinstance(part, TextPart) and part.text]


def _title_for_session(session: Session, session_id: str | None) -> str | None:
    """Look up the thread name of ``session_id`` in the enclosing store index."""
    if not session_id:
        return None
    for ancestor in session.path.parents:
        if ancestor.name in _ROLLOUT_DIRS:
            return _read_titles(ancestor.parent / "session_index.jsonl").get(session_id)
    return None


def _read_titles(path: Path) -> dict[str, str]:
    """Return the thread name of each session id in ``session_index.jsonl``."""
    titles: dict[str, str] = {}
    if path.is_symlink() or not path.is_file():
        return titles
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for _, _, record in iter_json_lines(handle):
                if not record:
                    continue
                session_id = non_empty_str(record.get("id"))
                thread_name = non_empty_str(record.get("thread_name"))
                if session_id and thread_name:
                    titles[session_id] = thread_name
    except OSError:
        pass
    return titles


@dataclass(slots=True)
class _TurnContext:
    """Active model and reasoning effort tracked across Codex turn contexts."""

    model: str | None = None
    effort: str | None = None


def _convert_record(
    record: JsonObject,
    tool_names: dict[Any, Any],
    context: _TurnContext,
    header: RecordHeader,
) -> list[Record]:
    """Return the viewer records for one envelope, which may be none.

    Args:
      record: Envelope read from the rollout.
      tool_names: Tool name by call id. Tool calls add to it, and tool outputs
        read from it.
      context: Current ``model`` and ``effort``. A ``turn_context`` envelope
        updates it.
      header: Identity, parent link, and timestamp for the record.
    """
    kind = record.get("type")
    payload = record.get("payload")
    payload = payload if isinstance(payload, dict) else {}
    if kind == "event_msg":
        return _convert_event(payload, context, header)
    if kind == "response_item":
        return _convert_item(payload, tool_names, context, header)
    if kind == "turn_context":
        return _convert_turn_context(payload, context, header)
    if kind == "compacted":
        return [CompactionRecord(header=header, summary=payload.get("message"))]
    if kind in _SKIPPED_RECORDS:
        return []
    return [UnknownRecord(header=header, raw=record)]


def _convert_event(
    payload: JsonObject, context: _TurnContext, header: RecordHeader
) -> list[Record]:
    """Return the viewer records for the payload of an ``event_msg`` envelope."""
    kind = payload.get("type")
    if kind == "user_message":
        return [build_user_record(header, (TextPart(text=payload.get("message")),))]
    if kind == "agent_message":
        return [
            AssistantRecord(
                header=header,
                model=context.model,
                parts=(TextPart(text=payload.get("message")),),
            )
        ]
    if kind == "item_completed":
        return _convert_completed_item(payload.get("item"), context, header)
    if kind in _SKIPPED_EVENTS:
        return []
    return [CustomRecord(header=header, custom_type=kind, raw=payload)]


def _convert_completed_item(
    item: Any, context: _TurnContext, header: RecordHeader
) -> list[Record]:
    """Return the viewer records for the item of an ``item_completed`` event.

    Codex versions since October 2025 write user and agent messages as items
    and no longer write ``user_message`` and ``agent_message`` events. Every
    other item repeats a ``response_item`` envelope and is skipped.
    """
    if not isinstance(item, dict):
        return []
    parts = tuple(_convert_part(part) for part in item.get("content") or [])
    if item.get("type") == "UserMessage":
        return [build_user_record(header, parts)]
    if item.get("type") == "AgentMessage":
        return [AssistantRecord(header=header, model=context.model, parts=parts)]
    return []


def _convert_item(
    payload: JsonObject,
    tool_names: dict[Any, Any],
    context: _TurnContext,
    header: RecordHeader,
) -> list[Record]:
    """Return the viewer records for the payload of a ``response_item`` envelope."""
    kind = payload.get("type")
    model = context.model
    if kind == "reasoning":
        summary = payload.get("summary")
        parts = tuple(
            ThinkingPart(text=part.get("text"))
            for part in (summary if isinstance(summary, list) else [])
            if isinstance(part, dict) and part.get("text")
        )
        return (
            [AssistantRecord(header=header, model=model, parts=parts)] if parts else []
        )
    if kind in ("function_call", "custom_tool_call"):
        _remember_tool(tool_names, payload.get("call_id"), payload.get("name"))
        call = ToolCallPart(
            name=payload.get("name"),
            arguments=payload.get("arguments") or payload.get("input"),
        )
        return [AssistantRecord(header=header, model=model, parts=(call,))]
    if kind in ("function_call_output", "custom_tool_call_output"):
        text, is_error = _unwrap_output(payload.get("output"))
        return [
            ToolResultRecord(
                header=header,
                tool_name=_lookup_tool(tool_names, payload.get("call_id")),
                is_error=is_error,
                parts=(TextPart(text=text),),
            )
        ]
    if kind == "web_search_call":
        call = ToolCallPart(name="web_search", arguments=payload.get("action"))
        return [AssistantRecord(header=header, model=model, parts=(call,))]
    if kind == "tool_search_call":
        _remember_tool(tool_names, payload.get("call_id"), "tool_search")
        call = ToolCallPart(name="tool_search", arguments=payload.get("arguments"))
        return [AssistantRecord(header=header, model=model, parts=(call,))]
    if kind == "tool_search_output":
        text = json.dumps(payload.get("tools"), indent=2)
        return [
            ToolResultRecord(
                header=header,
                tool_name=_lookup_tool(tool_names, payload.get("call_id")),
                is_error=False,
                parts=(TextPart(text=text),),
            )
        ]
    if kind == "agent_message":
        return [
            CustomRecord(header=header, custom_type="inter-agent message", raw=payload)
        ]
    if kind in _SKIPPED_ITEMS:
        return []
    return [UnknownRecord(header=header, raw=payload)]


def _remember_tool(tool_names: dict[Any, Any], raw_id: Any, name: Any) -> None:
    """Record ``name`` under ``raw_id`` when ``raw_id`` is a non-empty string."""
    call_id = non_empty_str(raw_id)
    if call_id is not None:
        tool_names[call_id] = name


def _lookup_tool(tool_names: dict[Any, Any], raw_id: Any) -> str | None:
    """Return the tool name recorded for ``raw_id``, or None."""
    call_id = non_empty_str(raw_id)
    return non_empty_str(tool_names.get(call_id)) if call_id is not None else None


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


def _convert_turn_context(
    payload: JsonObject, context: _TurnContext, header: RecordHeader
) -> list[Record]:
    """Return a record for each of model and effort that this turn changes."""
    entries: list[Record] = []
    model = payload.get("model")
    effort = payload.get("effort")
    if model and model != context.model:
        entries.append(ModelChangeRecord(header=header, provider="codex", model=model))
        context.model = model
    if effort and effort != context.effort:
        entries.append(ThinkingLevelRecord(header=header, level=effort))
        context.effort = effort
    return entries


def _convert_part(part: Any) -> Part:
    """Return the viewer part for one content part of a message item."""
    if isinstance(part, dict) and part.get("type") in ("text", "Text"):
        return TextPart(text=part.get("text"))
    return UnknownPart(raw=part)


HARNESS = Codex()
