"""Archive location, short IDs, session filtering, and freshness checks."""

from __future__ import annotations

import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sessiontrove.authors import matches_author_filter, parse_from_filter
from sessiontrove.harness import Harness
from sessiontrove.records import Author, Session
from sessiontrove.registry import load_harnesses
from sessiontrove.scan import list_machine_dirs, scan_archive
from sessiontrove.text_format import format_cli_command

ARCHIVE_ENV_VAR = "SESSIONTROVE_ARCHIVE"
DEFAULT_ARCHIVE = Path("~/.sessiontrove")
STALE_ARCHIVE_AGE_S = 86400.0
_SHORT_ID_MIN_LEN = 8
_DURATION_RE = re.compile(r"^(\d+)([smhdw])$", re.IGNORECASE)
_DURATION_UNITS: dict[str, str] = {
    "s": "seconds",
    "m": "minutes",
    "h": "hours",
    "d": "days",
    "w": "weeks",
}


class UsageError(ValueError):
    """Raised for an invalid command-line option value (CLI exit code 2)."""


class SessionNotFoundError(ValueError):
    """Raised when no archived session matches a requested id."""


class AmbiguousSessionError(ValueError):
    """Raised when several archived sessions match a requested id."""

    def __init__(self, query: str, candidates: Sequence[IndexedSession]) -> None:
        self.query = query
        self.candidates = tuple(candidates)
        super().__init__(
            f"session id {query!r} matches {len(self.candidates)} sessions. "
            "Pass a longer id from the list below."
        )


@dataclass(frozen=True, slots=True)
class IndexedSession:
    """One scanned session paired with its unique short id and parsed timestamps."""

    session: Session
    short_id: str
    native_id: str
    started_at: datetime | None
    updated_at: datetime | None = None

    @property
    def activity_at(self) -> datetime | None:
        """Return last activity time, falling back to ``started_at``."""
        return self.updated_at or self.started_at

    @property
    def activity_raw(self) -> str | None:
        """Return raw ISO timestamp of last activity, falling back to ``started``."""
        return self.session.updated or self.session.started


@dataclass(frozen=True, slots=True)
class LoadedArchive:
    """Archive scan and filter result shared by reading commands."""

    root: Path
    explicit_archive: Path | None
    indexed: list[IndexedSession]
    filtered: list[IndexedSession]
    harnesses: dict[str, Harness]


def resolve_archive_path(
    explicit: Path | None, environ: Mapping[str, str] | None = None
) -> Path:
    """Resolve the archive path from flag, ``SESSIONTROVE_ARCHIVE``, or default."""
    if explicit is not None:
        return explicit.expanduser()
    env = os.environ if environ is None else environ
    override = env.get(ARCHIVE_ENV_VAR, "").strip()
    if override:
        return Path(override).expanduser()
    return DEFAULT_ARCHIVE.expanduser()


def require_archive_dir(path: Path) -> Path:
    """Return ``path`` when it is an existing directory, else raise with next step."""
    if path.is_dir():
        return path
    raise ValueError(
        f"archive not found at {path}. "
        "Run 'sessiontrove archive' to create one, or pass --archive PATH."
    )


def check_non_negative(flag: str, value: int) -> None:
    """Raise :class:`UsageError` when an integer option is negative."""
    if value < 0:
        raise UsageError(
            f"{flag} must be 0 or greater, got {value}. Use 0 for no limit."
        )


def native_session_id(session: Session) -> str:
    """Return the agent's own session identifier, falling back to name or archive id."""
    return session.session_id or session.name or session.id or ""


def parse_timestamp(value: str | None) -> datetime | None:
    """Parse an ISO 8601 timestamp into UTC, returning None when absent or invalid."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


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


def assign_short_ids(sessions: Sequence[Session]) -> list[str]:
    """Assign each session the shortest unique suffix of its native id (>= 8 chars).

    When two sessions share the exact same native id, they fall back to their
    unique archive id.
    """
    natives = [native_session_id(session) for session in sessions]
    short_ids = [native[-_SHORT_ID_MIN_LEN:] for native in natives]
    pending = _colliding_indices(short_ids)
    length = _SHORT_ID_MIN_LEN + 1
    while pending:
        advanced: list[int] = []
        for idx in pending:
            native = natives[idx]
            if length <= len(native):
                short_ids[idx] = native[-length:]
                advanced.append(idx)
            else:
                short_ids[idx] = sessions[idx].id or native
        if not advanced:
            break
        pending = _colliding_indices(short_ids)
        length += 1
    return short_ids


def _colliding_indices(values: Sequence[str]) -> list[int]:
    """Return indices whose value appears more than once or is empty."""
    counts = Counter(values)
    return [i for i, value in enumerate(values) if not value or counts[value] > 1]


def load_indexed_sessions(
    archive_root: Path, harnesses: Sequence[Harness] | None = None
) -> tuple[list[IndexedSession], dict[str, Harness]]:
    """Scan ``archive_root``, sort newest activity first, and attach short ids."""
    loaded = tuple(load_harnesses()) if harnesses is None else tuple(harnesses)
    scanned = scan_archive(archive_root, loaded)
    started_times = [parse_timestamp(session.started) for session in scanned]
    updated_times = [parse_timestamp(session.updated) for session in scanned]
    epoch_min = datetime.min.replace(tzinfo=UTC)
    order = sorted(
        range(len(scanned)),
        key=lambda i: (
            (updated_times[i] or started_times[i]) is not None,
            updated_times[i] or started_times[i] or epoch_min,
            started_times[i] or epoch_min,
            scanned[i].id or "",
        ),
        reverse=True,
    )
    ordered_sessions = [scanned[i] for i in order]
    short_ids = assign_short_ids(ordered_sessions)
    indexed = [
        IndexedSession(
            session=ordered_sessions[pos],
            short_id=short_ids[pos],
            native_id=native_session_id(ordered_sessions[pos]),
            started_at=started_times[orig],
            updated_at=updated_times[orig],
        )
        for pos, orig in enumerate(order)
    ]
    return indexed, {harness.name: harness for harness in loaded}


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
    """Resolve, scan, and filter an archive for ``list`` or ``search``."""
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


def emit_freshness_warning(
    root: Path,
    indexed: Sequence[IndexedSession],
    *,
    explicit_archive: Path | None,
) -> None:
    """Print the stale-archive note to stderr when the archive is older than a day."""
    warning = format_freshness_warning(
        root,
        [item.session for item in indexed],
        explicit_archive=explicit_archive,
    )
    if warning is not None:
        print(warning, file=sys.stderr)


def error_exit_code(error: Exception) -> int:
    """Print ``error`` to stderr and return 2 for :class:`UsageError`, else 1."""
    print(f"error: {error}", file=sys.stderr)
    return 2 if isinstance(error, UsageError) else 1


def resolve_session_id(query: str, indexed: Sequence[IndexedSession]) -> IndexedSession:
    """Resolve ``query`` against short id, native id, archive id, or unique part."""
    cleaned = query.strip()
    if not cleaned:
        raise UsageError(
            "session id must not be empty. Run 'sessiontrove list' to see session ids."
        )
    lowered = cleaned.lower()
    predicates: tuple[Callable[[IndexedSession], bool], ...] = (
        lambda item: item.short_id == cleaned,
        lambda item: item.native_id == cleaned,
        lambda item: item.session.id == cleaned,
        lambda item: cleaned in item.native_id,
        lambda item: lowered in item.native_id.lower(),
        lambda item: item.session.id is not None and lowered in item.session.id.lower(),
    )
    for predicate in predicates:
        matches = [item for item in indexed if predicate(item)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise AmbiguousSessionError(cleaned, matches)
    raise SessionNotFoundError(
        f"no session matching {cleaned!r}. "
        "Run 'sessiontrove list' or 'sessiontrove search' to find session ids."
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
    agent_filter = _validate_agents(agents, known_agents)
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


def _validate_agents(
    agents: Sequence[str], known_agents: Sequence[str]
) -> frozenset[str] | None:
    """Validate requested agent names against ``known_agents``."""
    if not agents:
        return None
    known = set(known_agents)
    unknown = sorted(set(agents) - known)
    if unknown:
        available = ", ".join(sorted(known))
        raise UsageError(
            f"unknown agent: {', '.join(unknown)}. Available agents: {available}."
        )
    return frozenset(agents)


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


def archive_last_updated(root: Path, sessions: Sequence[Session]) -> float | None:
    """Return the newest modification time (epoch seconds) of machine directories."""
    machine_names = {session.machine for session in sessions if session.machine}
    if machine_names:
        directories = [root / name for name in machine_names]
    elif sessions:
        directories = [root]
    else:
        children = [directory for _, directory in list_machine_dirs(root)[1:]]
        directories = children or [root]
    mtimes: list[float] = []
    for directory in directories:
        try:
            mtimes.append(os.stat(directory).st_mtime)
        except OSError:
            continue
    return max(mtimes) if mtimes else None


def format_freshness_warning(
    root: Path,
    sessions: Sequence[Session],
    *,
    explicit_archive: Path | None,
    now_s: float | None = None,
) -> str | None:
    """Return a one-line stderr warning if the archive is older than a day."""
    last_updated = archive_last_updated(root, sessions)
    if last_updated is None:
        return None
    current_s = time.time() if now_s is None else now_s
    age_s = current_s - last_updated
    if age_s <= STALE_ARCHIVE_AGE_S:
        return None
    stamp = datetime.fromtimestamp(last_updated, UTC).strftime("%Y-%m-%d %H:%M UTC")
    age_label = _format_age(age_s)
    refresh_cmd = format_cli_command(["archive"], explicit_archive=explicit_archive)
    return (
        f"note: archive last updated {stamp} ({age_label}); "
        f"run '{refresh_cmd}' to refresh"
    )


def _format_age(age_s: float) -> str:
    """Format an elapsed duration greater than one day as days or hours."""
    days = int(age_s // 86400)
    if days >= 2:
        return f"{days} days ago"
    hours = int(age_s // 3600)
    return f"{hours} hours ago"
