"""Patterns and helpers shared by harness modules."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, TextIO
from urllib.parse import unquote, urlsplit

from sessiontrove.harness import JsonObject
from sessiontrove.records import (
    ContextItem,
    Record,
    RecordHeader,
    Session,
    UnknownRecord,
    clean_timestamp,
)
from sessiontrove.text_format import parse_timestamp

READER_ERRORS = (
    OSError,
    sqlite3.Error,
    TypeError,
    ValueError,
    AttributeError,
    KeyError,
)
"""Errors ignored per item when listing sessions so one bad file cannot hide others."""

DATA_ERRORS = (TypeError, ValueError, AttributeError, KeyError)
"""Data-shape errors caught per record when converting a transcript."""

TEMPORARY_PATTERNS = ("*.lock", "*.tmp")
"""Globs for lock and temporary files skipped during archiving."""

LINE_LIMIT = 16 * 1024 * 1024
"""Longest line, in characters, that is read when summarizing a session.

A prompt with an attached image is one line of several megabytes, so the limit
only guards against a damaged file without line breaks.
"""

PREVIEW_RECORDS = 50
"""Maximum lines inspected at the start of a file when summarizing a session."""

PREVIEW_CHARS = 160
"""Maximum length of a session preview string."""
# Sizes in bytes of the parts read from the end of a file, tried in order.
_TAIL_SIZES = (64 * 1024, 1024 * 1024, LINE_LIMIT)
_MAX_INDENT_GROWTH = 5


class _OversizedLine:
    """Marker yielded when a JSONL line exceeds ``LINE_LIMIT`` characters."""


OVERSIZED_LINE = _OversizedLine()


def format_preview(text: str) -> str:
    """Collapse whitespace in ``text`` and trim it to ``PREVIEW_CHARS``."""
    return " ".join(text.split())[:PREVIEW_CHARS]


def unwrap_prompt(text: str, tag: str) -> str:
    """Return the text inside ``<tag>``, or ``text`` when the tag is missing.

    Some harnesses wrap the typed prompt in a tag and add their own context
    around it.
    """
    open_tag = f"<{tag}>"
    start = text.find(open_tag)
    if start < 0:
        return text
    content_start = start + len(open_tag)
    end = text.find(f"</{tag}>", content_start)
    return text[content_start:end] if end >= 0 else text


def non_empty_str(value: Any) -> str | None:
    """Return ``value`` when it is a non-empty string, else None."""
    return value if isinstance(value, str) and value else None


def timestamp_from_epoch(value: Any, *, milliseconds: bool = False) -> str | None:
    """Return an ISO 8601 UTC timestamp for a Unix time or non-empty string."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = value / 1000 if milliseconds else value
        try:
            return datetime.fromtimestamp(seconds, UTC).isoformat()
        except OverflowError, OSError, ValueError:
            return None
    return non_empty_str(value)


def file_uri_to_path(value: Any) -> str | None:
    """Decode a ``file://`` URI to a path, or return a non-empty string as-is."""
    text = non_empty_str(value)
    if text is None:
        return None
    if text.startswith("file://"):
        return unquote(urlsplit(text).path) or None
    return text


@contextmanager
def open_sqlite_readonly(path: Path) -> Generator[sqlite3.Connection]:
    """Open ``path`` read-only and immutable without creating WAL sidecars."""
    uri = f"{Path(os.path.realpath(path)).as_uri()}?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        yield connection


def parse_json_line(line: str, *, strict: bool = False) -> JsonObject | None:
    """Return the JSON object on ``line``, or None when the line holds none.

    Raises:
      ValueError: ``strict`` is set, and a number is too long to convert or the
        data is nested too deeply.
    """
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    except (ValueError, RecursionError) as error:
        if strict:
            raise ValueError(f"cannot decode a JSON line: {error}") from error
        return None
    return record if isinstance(record, dict) else None


def iter_head_records(
    handle: TextIO,
    max_records: int = PREVIEW_RECORDS,
    *,
    line_limit: int = LINE_LIMIT,
    strict: bool = False,
) -> Iterator[JsonObject | _OversizedLine | None]:
    """Yield up to ``max_records`` parsed JSONL records from ``handle``.

    Blank lines are skipped. A JSON-object line longer than ``line_limit``
    characters is discarded as a whole and yields :data:`OVERSIZED_LINE` once,
    counting as one record. A line that is not a JSON object yields ``None``.
    ``strict`` is passed to :func:`parse_json_line`.
    """
    seen = 0
    while seen < max_records:
        chunk = handle.readline(line_limit)
        if not chunk:
            break
        if not chunk.endswith("\n") and _drain_line(handle, line_limit):
            seen += 1
            yield OVERSIZED_LINE if chunk.lstrip().startswith("{") else None
            continue
        line = chunk.strip()
        if not line:
            continue
        seen += 1
        yield parse_json_line(line, strict=strict)


def _drain_line(handle: TextIO, line_limit: int) -> bool:
    """Discard the remainder of the current line and return whether any existed."""
    drained = False
    while rest := handle.readline(line_limit):
        drained = True
        if rest.endswith("\n"):
            break
    return drained


def read_last_timestamp(path: Path) -> str | None:
    """Return the timestamp of the last JSONL record that has a valid one.

    Harnesses rewrite or touch old session files, so the modification time of a
    file can be much later than its last record. Only the end of the file is
    read. The part grows when the last records are long, up to ``LINE_LIMIT``.
    None stands for no such record, or for an end that cannot be read.
    """
    try:
        with open(path, "rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            for tail_size in _TAIL_SIZES:
                start = max(0, size - tail_size)
                timestamp = _find_last_timestamp(handle, start, size)
                if timestamp is not None or start == 0:
                    return timestamp
    except OSError:
        return None
    return None


def _find_last_timestamp(handle: BinaryIO, start: int, end: int) -> str | None:
    """Return the last valid timestamp of the lines that begin after ``start``."""
    # The byte before the part tells whether its first line is complete.
    handle.seek(max(0, start - 1))
    data = handle.read(end - max(0, start - 1))
    first_line = 0 if start == 0 else data.find(b"\n") + 1
    if start > 0 and first_line == 0:
        return None
    line_end = len(data)
    while line_end > first_line:
        line_start = max(first_line, data.rfind(b"\n", first_line, line_end) + 1)
        line = data[line_start:line_end]
        if line and not line.isspace():
            record = parse_json_line(line.decode("utf-8", errors="replace"))
            timestamp = clean_timestamp(record.get("timestamp")) if record else None
            if timestamp is not None:
                return timestamp
        line_end = line_start - 1
    return None


def pick_latest_timestamp(*timestamps: str | None) -> str | None:
    """Return the latest of the valid ISO 8601 ``timestamps``, or None."""
    parsed = [(parse_timestamp(clean_timestamp(value)), value) for value in timestamps]
    valid = [(moment, value) for moment, value in parsed if moment is not None]
    return max(valid, key=lambda pair: pair[0])[1] if valid else None


def iter_json_lines(handle: TextIO) -> Iterator[tuple[int, str, JsonObject | None]]:
    """Yield ``(line_number, stripped_line, parsed)`` for each non-empty line."""
    for number, raw_line in enumerate(handle, start=1):
        line = raw_line.strip()
        if not line:
            continue
        yield number, line, parse_json_line(line)


def read_json_file(path: Path) -> Any:
    """Return the parsed JSON content of a regular file, or None on failure."""
    if path.is_symlink() or not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return json.load(handle)
    except OSError, ValueError, RecursionError:
        return None


def format_tool_definitions(tools: Any) -> list[tuple[str, str]]:
    """Return a named context text for a non-empty list of tool definitions."""
    if not isinstance(tools, list) or not tools:
        return []
    return [("tool definitions", format_json(tools))]


def format_json(value: Any) -> str:
    """Format ``value`` as indented JSON, or compact when indenting inflates it.

    The indentation of deeply nested data grows with the square of its depth.
    """
    compact = json.dumps(value, ensure_ascii=False)
    limit = _MAX_INDENT_GROWTH * len(compact) + 1_000
    chunks: list[str] = []
    length = 0
    try:
        for chunk in json.JSONEncoder(indent=2, ensure_ascii=False).iterencode(value):
            chunks.append(chunk)
            length += len(chunk)
            if length > limit:
                return compact
    except RecursionError:
        return compact
    return "".join(chunks)


def build_context_items(
    texts: Iterable[tuple[str, str]], timestamp: str | None
) -> list[ContextItem]:
    """Build one item per name from the ``(name, text)`` pairs of one record."""
    by_name: dict[str, list[str]] = {}
    for name, text in texts:
        by_name.setdefault(name, []).append(text)
    return [
        ContextItem(name, "\n\n".join(parts), timestamp)
        for name, parts in by_name.items()
    ]


def real_dir(base: Path, *parts: str) -> Path | None:
    """Return ``base`` joined with ``parts`` when it is a real, non-hidden directory.

    A symlink at ``base`` or any component, or a hidden component starting with
    ``"."``, returns None.
    """
    if base.is_symlink():
        return None
    directory = base
    for part in parts:
        if part.startswith("."):
            return None
        directory = directory / part
        if directory.is_symlink():
            return None
    return directory if directory.is_dir() else None


def list_subdirs(directory: Path | None) -> list[Path]:
    """Return non-hidden, non-symlink subdirectories of ``directory``, sorted."""
    if directory is None or directory.is_symlink() or not directory.is_dir():
        return []
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return []
    return [
        child
        for child in entries
        if not child.name.startswith(".") and not child.is_symlink() and child.is_dir()
    ]


def list_files(
    directory: Path | None,
    *,
    suffixes: tuple[str, ...] = (".jsonl",),
    recursive: bool = True,
) -> list[Path]:
    """Return regular files below ``directory`` matching ``suffixes``, sorted.

    Symlinks and hidden directories (names starting with ``"."``) are skipped.
    """
    if directory is None or directory.is_symlink() or not directory.is_dir():
        return []
    if not recursive:
        try:
            entries = sorted(directory.iterdir())
        except OSError:
            return []
        return [
            path
            for path in entries
            if path.name.endswith(suffixes) and not path.is_symlink() and path.is_file()
        ]
    files: list[Path] = []
    for current, dirnames, filenames in os.walk(directory, followlinks=False):
        parent = Path(current)
        # Assigning in place stops os.walk from entering hidden or linked dirs.
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not name.startswith(".") and not (parent / name).is_symlink()
        )
        for filename in sorted(filenames):
            path = parent / filename
            if filename.endswith(suffixes) and not path.is_symlink() and path.is_file():
                files.append(path)
    return files


def iter_sessions[T](
    items: Iterable[T], summarize: Callable[[T], Session | None]
) -> Iterator[Session]:
    """Yield summarized sessions from ``items``, skipping any item that fails."""
    for item in items:
        try:
            session = summarize(item)
        except READER_ERRORS:
            continue
        if session is not None:
            yield session


def safe_convert(
    convert: Callable[[], Record | list[Record] | None],
    header: RecordHeader,
    raw: Any,
) -> list[Record]:
    """Run ``convert`` and fall back to an :class:`UnknownRecord` on data errors."""
    try:
        result = convert()
    except DATA_ERRORS:
        return [UnknownRecord(header=header, raw=raw)]
    if result is None:
        return []
    return result if isinstance(result, list) else [result]


def unreadable_line_record(
    number: int, line: str, parent_id: str | None = None
) -> UnknownRecord:
    """Return the fallback record for a line that is not a JSON object."""
    return UnknownRecord(
        header=RecordHeader(id=f"line-{number}", parent_id=parent_id),
        raw=line,
    )


def chain_records(records: Iterable[Record]) -> tuple[Record, ...]:
    """Link ``records`` into a linear parent chain in order."""
    chained: list[Record] = []
    last_id: str | None = None
    for record in records:
        entry = replace(record, header=replace(record.header, parent_id=last_id))
        chained.append(entry)
        last_id = entry.header.id
    return tuple(chained)


def follow_redirects(record_id: Any, redirects: Mapping[str, str | None]) -> str | None:
    """Return the nearest kept ancestor that ``record_id`` leads to, or None."""
    if record_id is None:
        return None
    current: str | None = str(record_id)
    seen: set[str] = set()
    while current is not None and current in redirects and current not in seen:
        seen.add(current)
        current = redirects[current]
    return current
