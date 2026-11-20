"""Helpers for harnesses that store a session as one JSON object per line."""

from __future__ import annotations

import json
import os
from pathlib import Path

from sessiontrove.harness import JsonObject


def parse_json_line(line: str) -> JsonObject | None:
    """Return the JSON object on ``line``, or None when the line holds none."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    return record if isinstance(record, dict) else None


def list_jsonl_files(
    directory: Path, *, suffixes: tuple[str, ...] = (".jsonl",)
) -> list[Path]:
    """Return the files below ``directory`` that end in a suffix, in name order.

    Symlinks are skipped, both as files and as directories.
    """
    files: list[Path] = []
    for current, dirnames, filenames in os.walk(directory, followlinks=False):
        parent = Path(current)
        # Assigning in place stops os.walk from descending into symlinks.
        dirnames[:] = sorted(
            name for name in dirnames if not (parent / name).is_symlink()
        )
        for filename in sorted(filenames):
            path = parent / filename
            if filename.endswith(suffixes) and not path.is_symlink() and path.is_file():
                files.append(path)
    return files
