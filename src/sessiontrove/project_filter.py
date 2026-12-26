"""Project path and exact-folder matching for ``--project``."""

from __future__ import annotations

import contextlib
import fnmatch
import os
import shlex
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

from sessiontrove.archive_query import UsageError
from sessiontrove.session_index import IndexedSession
from sessiontrove.text_format import is_safe_cli_arg, sanitize_line

_MAX_OTHER_FOLDERS = 3


@dataclass(frozen=True, slots=True)
class ProjectMatchNote:
    """Note printed when exact-folder ``--project`` excluded similar folder names."""

    matched_name: str
    other_folders: tuple[str, ...]
    include_all_arg: str
    message: str


def resolve_project_matcher(
    project: str, indexed: Sequence[IndexedSession]
) -> tuple[Callable[[str | None], bool], str | None]:
    """Return ``(matcher, exact_folder_name)`` for ``--project``."""
    folders = [item.session.cwd for item in indexed]
    matcher, exact_name = _choose_matcher(
        project, [cwd for cwd in folders if _is_possible(cwd)]
    )
    return (lambda cwd: _is_possible(cwd) and matcher(cwd)), exact_name


def _is_possible(cwd: str | None) -> TypeGuard[str]:
    """Return whether ``cwd`` can exist: no real path contains a null character."""
    return bool(cwd) and "\0" not in cwd


def _choose_matcher(
    project: str, folders: Sequence[str]
) -> tuple[Callable[[str | None], bool], str | None]:
    """Choose how ``project`` is matched, given the archived ``folders``."""
    cleaned = project.strip()
    if not cleaned:
        raise UsageError("--project must not be empty.")
    expanded = os.path.expanduser(cleaned)
    is_path_like = (
        cleaned in (".", "..")
        or cleaned.startswith(("./", "../", "~/", "~", "/"))
        or (os.sep in cleaned and Path(expanded).exists())
    )
    if is_path_like:
        targets = frozenset(
            {
                _normalize_dir(os.path.abspath(expanded)),
                _normalize_dir(os.path.realpath(expanded)),
            }
        )
        return (lambda cwd: _matches_path_prefix(cwd, targets)), None
    if "*" in cleaned or "?" in cleaned:
        pattern = cleaned.lower()
        return (lambda cwd: _matches_wildcard(cwd, pattern)), None

    exact_matcher = _build_exact_folder_matcher(cleaned)
    if any(exact_matcher(cwd) for cwd in folders):
        return exact_matcher, cleaned
    needle = cleaned.lower()
    return (lambda cwd: cwd is not None and needle in cwd.lower()), None


def build_other_folders_note(
    exact_name: str,
    candidates: Sequence[IndexedSession],
    exact_matcher: Callable[[str | None], bool],
) -> ProjectMatchNote | None:
    """Build a one-line note if other folders also contain ``exact_name``."""
    needle = exact_name.lower()
    counts: Counter[str] = Counter()
    for item in candidates:
        cwd = item.session.cwd
        if not _is_possible(cwd) or exact_matcher(cwd) or needle not in cwd.lower():
            continue
        counts[_matching_folder_label(cwd, needle)] += 1
    if not counts:
        return None
    ordered = tuple(
        sanitize_line(name)
        for name, _ in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    )
    clean_exact = sanitize_line(exact_name)
    include_arg = f"*{exact_name}*"
    hint_suffix = _format_project_hint(include_arg, plural=len(ordered) > 1)
    if len(ordered) == 1:
        message = (
            f"Matched folder '{clean_exact}' only "
            f"(1 other folder contains '{clean_exact}': {ordered[0]}{hint_suffix})."
        )
    else:
        shown = ", ".join(ordered[:_MAX_OTHER_FOLDERS])
        extra = len(ordered) - _MAX_OTHER_FOLDERS
        listed = f"{shown}, +{extra} more" if extra > 0 else shown
        message = (
            f"Matched folder '{clean_exact}' only "
            f"({len(ordered)} other folders contain '{clean_exact}': "
            f"{listed}{hint_suffix})."
        )
    return ProjectMatchNote(
        matched_name=clean_exact,
        other_folders=ordered,
        include_all_arg=include_arg,
        message=message,
    )


def _format_project_hint(include_arg: str, *, plural: bool) -> str:
    """Format the safe ``--project`` wildcard suggestion, or empty if unsafe."""
    if not is_safe_cli_arg(include_arg):
        return ""
    quoted = shlex.quote(include_arg)
    flag = (
        f"--project={quoted}" if include_arg.startswith("-") else f"--project {quoted}"
    )
    target = "all" if plural else "it"
    return f"; use {flag} to include {target}"


def _build_exact_folder_matcher(name: str) -> Callable[[str | None], bool]:
    """Build a case-insensitive matcher for an exact folder name or path segment."""
    needle = name.strip("/").lower()
    if "/" not in needle:
        return lambda cwd: cwd is not None and needle in _path_segments_lower(cwd)
    segment_path = f"/{needle}"
    return lambda cwd: _matches_segment_path(cwd, segment_path)


def _matches_segment_path(cwd: str | None, segment_path: str) -> bool:
    """Return whether ``cwd`` ends with or contains ``segment_path`` at a boundary."""
    if not cwd:
        return False
    normalized = _normalize_dir(cwd).lower()
    return normalized.endswith(segment_path) or f"{segment_path}/" in normalized


def _matches_wildcard(cwd: str | None, pattern: str) -> bool:
    """Match ``cwd`` case-insensitively against a wildcard pattern."""
    if not cwd:
        return False
    lowered = _normalize_dir(cwd).lower()
    if "/" in pattern or pattern.startswith("*"):
        return fnmatch.fnmatchcase(lowered, pattern)
    return any(
        fnmatch.fnmatchcase(segment, pattern) for segment in _path_segments_lower(cwd)
    )


def _matching_folder_label(cwd: str, needle: str) -> str:
    """Return the deepest folder name in ``cwd`` containing ``needle``."""
    parts = [part for part in _normalize_dir(cwd).split("/") if part]
    for part in reversed(parts):
        if needle in part.lower():
            return part
    return parts[-1] if parts else cwd


def _path_segments_lower(cwd: str) -> tuple[str, ...]:
    """Return lowercased non-empty path segments of ``cwd``."""
    return tuple(part.lower() for part in _normalize_dir(cwd).split("/") if part)


def _normalize_dir(path: str) -> str:
    """Remove trailing slashes except for the filesystem root."""
    stripped = path.rstrip("/")
    return stripped or "/"


def _matches_path_prefix(cwd: str | None, targets: frozenset[str]) -> bool:
    """Return whether ``cwd`` equals or lies inside any directory in ``targets``."""
    if not cwd:
        return False
    candidates = [_normalize_dir(cwd)]
    with contextlib.suppress(OSError):
        candidates.append(_normalize_dir(os.path.realpath(cwd)))
    for candidate in candidates:
        for target in targets:
            if target == "/" or candidate == target:
                return True
            if candidate.startswith(f"{target}/"):
                return True
    return False
