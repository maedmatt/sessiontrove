"""Patterns and helpers shared by harness modules."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, TextIO

from sessiontrove.harness import JsonObject
from sessiontrove.records import RecordHeader, UnknownRecord

TEMPORARY_PATTERNS = ("*.lock", "*.tmp")
"""Globs for lock and temporary files skipped during archiving."""

LINE_LIMIT = 65536
"""Maximum bytes read per line when scanning headers and previews."""

PREVIEW_RECORDS = 50
"""Maximum lines inspected after the header when looking for a preview."""

PREVIEW_CHARS = 160
"""Maximum length of a session preview string."""


def format_preview(text: str) -> str:
    """Collapse whitespace in ``text`` and trim it to ``PREVIEW_CHARS``."""
    return " ".join(text.split())[:PREVIEW_CHARS]


def parse_json_line(line: str) -> JsonObject | None:
    """Return the JSON object on ``line``, or None when the line holds none."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    return record if isinstance(record, dict) else None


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
    except OSError, json.JSONDecodeError:
        return None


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
    return [
        child
        for child in sorted(directory.iterdir())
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
        return [
            path
            for path in sorted(directory.iterdir())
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


def unreadable_line_record(
    number: int, line: str, parent_id: str | None
) -> UnknownRecord:
    """Return the fallback record for a line that is not a JSON object."""
    return UnknownRecord(
        header=RecordHeader(id=f"line-{number}", parent_id=parent_id),
        raw=line,
    )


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
