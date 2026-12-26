"""Session filtering and zero-match diagnostics across reading commands."""

from __future__ import annotations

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
from sessiontrove.text_format import format_local_day

_DURATION_RE = re.compile(r"^(\d+)([smhdw])$", re.IGNORECASE)
_DURATION_UNITS: dict[str, str] = {
    "s": "seconds",
    "m": "minutes",
    "h": "hours",
    "d": "days",
    "w": "weeks",
}
_MAX_LISTED_AGENTS = 6


@dataclass(frozen=True, slots=True)
class LoadedArchive:
    """Archive scan and filter result shared by reading commands."""

    root: Path
    explicit_archive: Path | None
    indexed: list[IndexedSession]
    filtered: list[IndexedSession]
    harnesses: dict[str, Harness]


@dataclass(frozen=True, slots=True)
class OutsideHint:
    """Summary of what sessions exist just outside a zero-match filter."""

    message: str
    relaxed_args: tuple[str, ...]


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
    filtered = filter_sessions(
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
    agent_filter = validate_agent_names(agents, known_agents)
    cutoff = parse_since(since, now=now) if since is not None else None
    project_match = _build_project_matcher(project) if project is not None else None
    parsed_from = parse_from_option(from_author)
    result: list[IndexedSession] = []
    for item in indexed:
        if agent_filter is not None and item.session.agent not in agent_filter:
            continue
        activity = item.activity_at
        if cutoff is not None and (activity is None or activity < cutoff):
            continue
        if project_match is not None and not project_match(item.session.cwd):
            continue
        if parsed_from is not None and not matches_author_filter(
            item.session.author, item.session.sender, parsed_from[0], parsed_from[1]
        ):
            continue
        result.append(item)
    return result


def describe_outside_filters(
    indexed: Sequence[IndexedSession],
    sess_filter: SessionFilter,
    *,
    known_agents: Sequence[str],
    now: datetime | None = None,
) -> OutsideHint | None:
    """Describe sessions just outside ``sess_filter`` when filtering leaves zero."""
    if not indexed or not sess_filter.has_any:
        return None
    relaxations = _single_relaxations(sess_filter)
    for relaxed, reason in relaxations:
        matches = filter_sessions(
            indexed,
            agents=relaxed.agents,
            project=relaxed.project,
            since=relaxed.since,
            from_author=relaxed.from_author,
            known_agents=known_agents,
            now=now,
        )
        if matches:
            return OutsideHint(
                message=_format_relaxed_hint(matches, relaxed, reason),
                relaxed_args=relaxed.to_cli_args(),
            )
    if sess_filter.agents:
        agent_only = SessionFilter(agents=sess_filter.agents)
        matches = filter_sessions(
            indexed,
            agents=agent_only.agents,
            project=None,
            since=None,
            known_agents=known_agents,
            now=now,
        )
        if matches:
            return OutsideHint(
                message=_format_count_hint(matches, agent_only.agents, "in total"),
                relaxed_args=agent_only.to_cli_args(),
            )
    present = _top_agents(indexed)
    detail = f"in archive ({', '.join(present)})" if present else "in archive"
    return OutsideHint(
        message=_format_count_hint(indexed, (), detail),
        relaxed_args=(),
    )


def _single_relaxations(
    sess_filter: SessionFilter,
) -> list[tuple[SessionFilter, str]]:
    """Return single-field filter relaxations ordered from narrowest to broadest."""
    candidates: list[tuple[SessionFilter, str]] = []
    if sess_filter.since is not None:
        relaxed = SessionFilter(
            agents=sess_filter.agents,
            project=sess_filter.project,
            from_author=sess_filter.from_author,
        )
        reason = (
            ""
            if relaxed.agents and not relaxed.project and not relaxed.from_author
            else f"outside --since {sess_filter.since}"
        )
        candidates.append((relaxed, reason))
    if sess_filter.from_author is not None:
        relaxed = SessionFilter(
            agents=sess_filter.agents,
            project=sess_filter.project,
            since=sess_filter.since,
        )
        candidates.append((relaxed, f"without --from {sess_filter.from_author}"))
    if sess_filter.project is not None:
        relaxed = SessionFilter(
            agents=sess_filter.agents,
            since=sess_filter.since,
            from_author=sess_filter.from_author,
        )
        candidates.append((relaxed, "in other projects"))
    if sess_filter.agents:
        relaxed = SessionFilter(
            project=sess_filter.project,
            since=sess_filter.since,
            from_author=sess_filter.from_author,
        )
        candidates.append((relaxed, "for other agents"))
    return candidates


def _format_relaxed_hint(
    matches: Sequence[IndexedSession], relaxed: SessionFilter, reason: str
) -> str:
    """Format one human-readable outside-filter sentence."""
    if reason == "for other agents":
        agents_text = ", ".join(_top_agents(matches))
        suffix = f"for other agents ({agents_text})" if agents_text else reason
        return _format_count_hint(matches, (), suffix)
    return _format_count_hint(matches, relaxed.agents, reason)


def _format_count_hint(
    matches: Sequence[IndexedSession], agents: Sequence[str], qualifier: str
) -> str:
    """Build ``'N [agent] session(s) exist[s] [qualifier], last used YYYY-MM-DD.'``."""
    count = len(matches)
    noun = "session" if count == 1 else "sessions"
    verb = "exists" if count == 1 else "exist"
    agent_prefix = f"{', '.join(agents)} " if agents else ""
    base = f"{count} {agent_prefix}{noun} {verb}"
    if qualifier:
        base = f"{base} {qualifier}"
    last_date = _latest_date(matches)
    return f"{base}, last used {last_date}." if last_date else f"{base}."


def _latest_date(items: Sequence[IndexedSession]) -> str | None:
    """Return local ``YYYY-MM-DD`` of the newest activity in newest-first ``items``."""
    for item in items:
        if item.activity_at is not None:
            return format_local_day(item.activity_at)
        if item.activity_raw:
            return item.activity_raw[:10]
    return None


def _top_agents(items: Sequence[IndexedSession]) -> list[str]:
    """Return up to ``_MAX_LISTED_AGENTS`` agent names sorted by frequency."""
    counts = Counter(item.session.agent for item in items if item.session.agent)
    return [name for name, _ in counts.most_common(_MAX_LISTED_AGENTS)]


def _build_project_matcher(project: str) -> Callable[[str | None], bool]:
    """Return a matcher for ``--project`` (resolved path prefix or text substring)."""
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
        return lambda cwd: _matches_path_prefix(cwd, targets)
    needle = cleaned.lower()
    return lambda cwd: cwd is not None and needle in cwd.lower()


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
