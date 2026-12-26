"""Session filtering and option parsing across reading commands."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path

from sessiontrove.archive_query import (
    UsageError,
    require_archive_dir,
    resolve_archive_path,
    validate_agent_names,
)
from sessiontrove.authors import matches_author_filter, parse_from_filter
from sessiontrove.harness import Harness
from sessiontrove.project_filter import (
    ProjectMatchNote as ProjectMatchNote,
)
from sessiontrove.project_filter import (
    build_other_folders_note,
    resolve_project_matcher,
)
from sessiontrove.records import Author
from sessiontrove.session_index import IndexedSession, load_indexed_sessions
from sessiontrove.text_format import sanitize_line

_DURATION_RE = re.compile(r"^(\d+)([smhdw])$", re.IGNORECASE)
_DURATION_UNITS: dict[str, str] = {
    "s": "seconds",
    "m": "minutes",
    "h": "hours",
    "d": "days",
    "w": "weeks",
}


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
            parts.append(
                f"--agent {','.join(sanitize_line(agent) for agent in self.agents)}"
            )
        if self.project is not None:
            parts.append(f"--project {sanitize_line(self.project)}")
        if self.since is not None:
            parts.append(f"--since {sanitize_line(self.since)}")
        if self.from_author is not None:
            parts.append(f"--from {sanitize_line(self.from_author)}")
        return f" ({', '.join(parts)})" if parts else ""


def parse_since(
    spec: str, *, now: datetime | None = None, tz: tzinfo | None = None
) -> datetime:
    """Parse ``--since`` (``7d``, ``24h``, or local date ``2026-12-01``) into UTC."""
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
        try:
            return anchor - timedelta(**{unit: amount})
        except OverflowError:
            raise UsageError(
                f"invalid --since duration {spec!r}: duration is out of range."
            ) from None
    try:
        parsed = datetime.fromisoformat(cleaned)
        if parsed.tzinfo is None:
            local_tz = datetime.now().astimezone().tzinfo if tz is None else tz
            parsed = parsed.replace(tzinfo=local_tz)
        return parsed.astimezone(UTC)
    except ValueError, OverflowError, OSError:
        raise UsageError(
            f"invalid --since value {spec!r}. "
            "Use a duration like 7d or 24h, or a date like 2026-12-01."
        ) from None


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
    matcher, exact_name = resolve_project_matcher(project, indexed)
    matched = [item for item in non_project if matcher(item.session.cwd)]
    note = (
        build_other_folders_note(exact_name, non_project, matcher)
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
