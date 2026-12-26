"""Zero-match diagnostics describing sessions just outside active filters."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sessiontrove.session_filters import SessionFilter, filter_sessions
from sessiontrove.session_index import IndexedSession
from sessiontrove.text_format import format_local_day, sanitize_line

_MAX_LISTED_AGENTS = 6


@dataclass(frozen=True, slots=True)
class OutsideHint:
    """Summary of what sessions exist just outside a zero-match filter."""

    message: str
    relaxed_args: tuple[str, ...]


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
    for relaxed, reason in _single_relaxations(sess_filter):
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
            else f"outside --since {sanitize_line(sess_filter.since)}"
        )
        candidates.append((relaxed, reason))
    if sess_filter.from_author is not None:
        relaxed = SessionFilter(
            agents=sess_filter.agents,
            project=sess_filter.project,
            since=sess_filter.since,
        )
        candidates.append(
            (relaxed, f"without --from {sanitize_line(sess_filter.from_author)}")
        )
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
    agent_prefix = (
        f"{', '.join(sanitize_line(agent) for agent in agents)} " if agents else ""
    )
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
    counts = Counter(
        sanitize_line(item.session.agent) for item in items if item.session.agent
    )
    return [name for name, _ in counts.most_common(_MAX_LISTED_AGENTS)]
