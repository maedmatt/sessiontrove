"""Session filtering and project-name resolution across reading commands."""

from __future__ import annotations

import fnmatch
import os
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sessiontrove.archive_query import (
    UsageError,
    require_archive_dir,
    resolve_archive_path,
    validate_agent_names,
)
from sessiontrove.authors import matches_author_filter, parse_from_filter
from sessiontrove.harness import Harness
from sessiontrove.records import Author
from sessiontrove.session_index import (
    IndexedSession,
    load_indexed_sessions,
    parse_timestamp,
)

_DURATION_RE = re.compile(r"^(\d+)([smhdw])$", re.IGNORECASE)
_DURATION_UNITS: dict[str, str] = {
    "s": "seconds",
    "m": "minutes",
    "h": "hours",
    "d": "days",
    "w": "weeks",
}
_MAX_OTHER_FOLDERS = 3


@dataclass(frozen=True, slots=True)
class ProjectMatchNote:
    """Note printed when exact-folder ``--project`` excluded similar folder names."""

    matched_name: str
    other_folders: tuple[str, ...]
    include_all_arg: str
    message: str


@dataclass(frozen=True, slots=True)
class LoadedArchive:
    """Archive scan and filter result shared by reading commands."""

    root: Path
    explicit_archive: Path | None
    indexed: list[IndexedSession]
    filtered: list[IndexedSession]
    harnesses: dict[str, Harness]
    project_note: ProjectMatchNote | None = None


@dataclass(frozen=True, slots=True)
class SessionFilter:
    """Shared session filter options across ``list``, ``search``, and ``stats``."""

    agents: tuple[str, ...] = ()
    project: str | None = None
    since: str | None = None
    from_author: str | None = None

    @property
    def has_any(self) -> bool:
        """Return whether at least one filter field is active."""
        return bool(self.agents or self.project or self.since or self.from_author)

    def active_flags(self) -> list[str]:
        """Return the CLI flag names that are set on this filter."""
        flags: list[str] = []
        if self.agents:
            flags.append("--agent")
        if self.project is not None:
            flags.append("--project")
        if self.since is not None:
            flags.append("--since")
        if self.from_author is not None:
            flags.append("--from")
        return flags

    def to_cli_args(self) -> tuple[str, ...]:
        """Serialize active filter fields back into CLI option tokens."""
        args: list[str] = []
        for agent in self.agents:
            args.extend(["--agent", agent])
        if self.project is not None:
            args.extend(["--project", self.project])
        if self.since is not None:
            args.extend(["--since", self.since])
        if self.from_author is not None:
            args.extend(["--from", self.from_author])
        return tuple(args)

    def format_summary(self) -> str:
        """Format active filters for a no-match line, or ``""`` when none."""
        parts: list[str] = []
        if self.agents:
            parts.append(f"--agent {','.join(self.agents)}")
        if self.project is not None:
            parts.append(f"--project {self.project}")
        if self.since is not None:
            parts.append(f"--since {self.since}")
        if self.from_author is not None:
            parts.append(f"--from {self.from_author}")
        return f" ({', '.join(parts)})" if parts else ""


def parse_since(spec: str, *, now: datetime | None = None) -> datetime:
    """Parse ``--since`` such as ``7d``, ``24h``, or ``2026-12-01`` into UTC."""
    cleaned = spec.strip()
    match = _DURATION_RE.fullmatch(cleaned)
    if match:
        amount = int(match.group(1))
        if amount <= 0:
            raise UsageError(
                f"invalid --since duration {spec!r}: value must be positive. "
                "Use e.g. 7d, 24h, or 2026-12-01."
            )
        unit = _DURATION_UNITS[match.group(2).lower()]
        anchor = datetime.now(UTC) if now is None else now.astimezone(UTC)
        return anchor - timedelta(**{unit: amount})
    parsed = parse_timestamp(cleaned)
    if parsed is None:
        raise UsageError(
            f"invalid --since value {spec!r}. "
            "Use a duration like 7d or 24h, or a date like 2026-12-01."
        )
    return parsed


def parse_from_option(value: str | None) -> tuple[Author, str | None] | None:
    """Parse ``--from`` into ``(author, sender)`` or raise :class:`UsageError`."""
    if value is None:
        return None
    try:
        return parse_from_filter(value)
    except ValueError as error:
        raise UsageError(str(error)) from None


def load_filtered_archive(
    explicit_archive: Path | None,
    *,
    agents: Sequence[str] = (),
    project: str | None = None,
    since: str | None = None,
    from_author: str | None = None,
) -> LoadedArchive:
    """Resolve, scan, and filter an archive for ``list``, ``search``, or ``stats``."""
    root = require_archive_dir(resolve_archive_path(explicit_archive))
    indexed, harnesses = load_indexed_sessions(root)
    filtered, project_note = filter_sessions_with_note(
        indexed,
        agents=agents,
        project=project,
        since=since,
        from_author=from_author,
        known_agents=tuple(harnesses),
    )
    return LoadedArchive(
        root=root,
        explicit_archive=explicit_archive,
        indexed=indexed,
        filtered=filtered,
        harnesses=harnesses,
        project_note=project_note,
    )


def filter_sessions(
    indexed: Sequence[IndexedSession],
    *,
    agents: Sequence[str],
    project: str | None,
    since: str | None,
    known_agents: Sequence[str],
    from_author: str | None = None,
    now: datetime | None = None,
) -> list[IndexedSession]:
    """Filter ``indexed`` sessions by agent, project, activity time, and author."""
    filtered, _ = filter_sessions_with_note(
        indexed,
        agents=agents,
        project=project,
        since=since,
        known_agents=known_agents,
        from_author=from_author,
        now=now,
    )
    return filtered


def filter_sessions_with_note(
    indexed: Sequence[IndexedSession],
    *,
    agents: Sequence[str],
    project: str | None,
    since: str | None,
    known_agents: Sequence[str],
    from_author: str | None = None,
    now: datetime | None = None,
) -> tuple[list[IndexedSession], ProjectMatchNote | None]:
    """Filter ``indexed`` sessions and return an exact-folder note when applicable."""
    agent_filter = validate_agent_names(agents, known_agents)
    cutoff = parse_since(since, now=now) if since is not None else None
    parsed_from = parse_from_option(from_author)
    non_project = [
        item
        for item in indexed
        if _passes_non_project_filters(item, agent_filter, cutoff, parsed_from)
    ]
    if project is None:
        return non_project, None
    matcher, exact_name = _resolve_project_matcher(project, indexed)
    matched = [item for item in non_project if matcher(item.session.cwd)]
    note = (
        _build_other_folders_note(exact_name, non_project, matcher)
        if exact_name is not None
        else None
    )
    return matched, note


def _passes_non_project_filters(
    item: IndexedSession,
    agent_filter: frozenset[str] | None,
    cutoff: datetime | None,
    parsed_from: tuple[Author, str | None] | None,
) -> bool:
    """Return whether ``item`` passes agent, activity cutoff, and starter filters."""
    if agent_filter is not None and item.session.agent not in agent_filter:
        return False
    activity = item.activity_at
    if cutoff is not None and (activity is None or activity < cutoff):
        return False
    if parsed_from is not None and not matches_author_filter(
        item.session.author, item.session.sender, parsed_from[0], parsed_from[1]
    ):
        return False
    return True


def _resolve_project_matcher(
    project: str, indexed: Sequence[IndexedSession]
) -> tuple[Callable[[str | None], bool], str | None]:
    """Return ``(matcher, exact_folder_name)`` for ``--project``."""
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
    if any(exact_matcher(item.session.cwd) for item in indexed):
        return exact_matcher, cleaned
    needle = cleaned.lower()
    return (lambda cwd: cwd is not None and needle in cwd.lower()), None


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


def _build_other_folders_note(
    exact_name: str,
    candidates: Sequence[IndexedSession],
    exact_matcher: Callable[[str | None], bool],
) -> ProjectMatchNote | None:
    """Build a one-line note if other folders also contain ``exact_name``."""
    needle = exact_name.lower()
    counts: Counter[str] = Counter()
    for item in candidates:
        cwd = item.session.cwd
        if not cwd or exact_matcher(cwd) or needle not in cwd.lower():
            continue
        folder = _matching_folder_label(cwd, needle)
        counts[folder] += 1
    if not counts:
        return None
    ordered = tuple(
        name for name, _ in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    )
    include_arg = f"*{exact_name}*"
    if len(ordered) == 1:
        message = (
            f"Matched folder '{exact_name}' only "
            f"(1 other folder contains '{exact_name}': {ordered[0]}; "
            f"use --project '{include_arg}' to include it)."
        )
    else:
        shown = ", ".join(ordered[:_MAX_OTHER_FOLDERS])
        extra = len(ordered) - _MAX_OTHER_FOLDERS
        listed = f"{shown}, +{extra} more" if extra > 0 else shown
        message = (
            f"Matched folder '{exact_name}' only "
            f"({len(ordered)} other folders contain '{exact_name}': {listed}; "
            f"use --project '{include_arg}' to include all)."
        )
    return ProjectMatchNote(
        matched_name=exact_name,
        other_folders=ordered,
        include_all_arg=include_arg,
        message=message,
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
    candidates = (_normalize_dir(cwd), _normalize_dir(os.path.realpath(cwd)))
    for candidate in candidates:
        for target in targets:
            if target == "/" or candidate == target:
                return True
            if candidate.startswith(f"{target}/"):
                return True
    return False
