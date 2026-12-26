"""OpenClaw harness.

OpenClaw stores Pi-format sessions for each of its agents under
``agents/<agent>/sessions``. The same directories hold trajectory logs and
migration files. Those have no Pi session header, so the shared Pi-format
reader leaves them out. The ``sessions.json`` index of an agent labels some
sessions, and the agent name is the title of the others.

The viewer hides sessions that OpenClaw started by itself: heartbeat polls,
cron jobs, supervisor wakes, and control-plane tasks. It shows a user message
once when OpenClaw wrote it twice during a delivery retry.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

from sessiontrove.harness import Harness, Host, Source
from sessiontrove.harnesses import _pi_format
from sessiontrove.harnesses._common import (
    TEMPORARY_PATTERNS,
    follow_redirects,
    iter_json_lines,
    list_subdirs,
    non_empty_str,
    read_json_file,
    real_dir,
)
from sessiontrove.records import Record, Session, Transcript

# First words of the user message in a session that OpenClaw started by itself.
_SELF_STARTED_PREFIXES = (
    "[OpenClaw heartbeat poll]",
    "[cron:",
    "[SUPERVISOR",
    "Control-plane task id:",
)


class OpenClaw(Harness):
    """The ``sessions`` directory of every OpenClaw agent."""

    name = "openclaw"

    def sources(self, host: Host) -> Sequence[Source]:
        state_dir = host.resolve_directory(
            "OPENCLAW_STATE_DIR", host.home / ".openclaw"
        )
        agents_dir = state_dir / "agents"
        if not os.path.isdir(agents_dir):
            return ()
        return tuple(
            Source(
                path=agent_dir / "sessions",
                target=Path("agents") / agent_dir.name / "sessions",
                exclude_patterns=TEMPORARY_PATTERNS,
            )
            for agent_dir in sorted(agents_dir.iterdir(), key=lambda path: path.name)
            if _has_sessions(agent_dir)
        )

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        for sessions_dir in _list_session_dirs(store_dir):
            labels = _read_titles(sessions_dir / "sessions.json")
            agent_name = sessions_dir.parent.name
            for session in _pi_format.find_sessions_in_dir(sessions_dir):
                if session.preview.startswith(_SELF_STARTED_PREFIXES):
                    continue
                label = labels.get(session.session_id) if session.session_id else None
                yield replace(session, title=session.title or label or agent_name)

    def parse(self, session: Session) -> Transcript:
        parsed = _pi_format.parse_session(session.path, self.name)
        title = (
            parsed.title
            or session.title
            or _title_for_session(session, parsed.session_id)
        )
        duplicate_ids = _find_duplicate_ids(session.path)
        if not duplicate_ids:
            return replace(parsed, title=title)
        # A record whose parent was dropped is attached to the nearest kept parent.
        redirects: dict[str, str | None] = {}
        records: list[Record] = []
        for record in parsed.records:
            parent = follow_redirects(record.header.parent_id, redirects)
            if record.header.id in duplicate_ids:
                redirects[record.header.id] = parent
                continue
            header = replace(record.header, parent_id=parent)
            records.append(replace(record, header=header))
        return replace(parsed, title=title, records=tuple(records))


def _has_sessions(agent_dir: Path) -> bool:
    """Return whether an agent directory has a ``sessions`` directory of its own.

    A linked agent directory or a linked ``sessions`` directory is skipped,
    because it would archive the sessions of another agent a second time. An
    agent directory that cannot be read counts as having sessions, so that the
    archive reports it instead of hiding it.
    """
    sessions_dir = agent_dir / "sessions"
    if os.path.islink(agent_dir) or os.path.islink(sessions_dir):
        return False
    try:
        return stat.S_ISDIR(os.lstat(sessions_dir).st_mode)
    except FileNotFoundError, NotADirectoryError:
        return False
    except OSError:
        return True


def _list_session_dirs(store_dir: Path) -> list[Path]:
    """Return the ``sessions`` directory of every agent inside ``store_dir``."""
    agents_dir = real_dir(store_dir, "agents")
    return [
        sessions_dir
        for agent_dir in list_subdirs(agents_dir)
        if (sessions_dir := real_dir(agent_dir, "sessions")) is not None
    ]


def _title_for_session(session: Session, session_id: str | None) -> str | None:
    """Resolve a session label from ``sessions.json`` or its enclosing agent dir."""
    for ancestor in session.path.parents:
        if ancestor.name == "sessions":
            label = (
                _read_titles(ancestor / "sessions.json").get(session_id)
                if session_id
                else None
            )
            return label or ancestor.parent.name
    return None


def _read_titles(path: Path) -> dict[str, str]:
    """Return the label of each session id in the ``sessions.json`` of an agent."""
    index = read_json_file(path)
    if not isinstance(index, dict):
        return {}
    titles: dict[str, str] = {}
    for entry in index.values():
        if not isinstance(entry, dict):
            continue
        session_id = non_empty_str(entry.get("sessionId"))
        label = non_empty_str(entry.get("label"))
        if session_id and label:
            titles[session_id] = label
    return titles


def _find_duplicate_ids(path: Path) -> set[str]:
    """Return the ids of user messages that repeat an earlier idempotency key."""
    seen_keys: set[str] = set()
    duplicate_ids: set[str] = set()
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for _, _, record in iter_json_lines(handle):
                if record is None or record.get("type") != "message":
                    continue
                message = record.get("message")
                if not isinstance(message, dict) or message.get("role") != "user":
                    continue
                key = non_empty_str(message.get("idempotencyKey"))
                if key is None:
                    continue
                if key in seen_keys:
                    duplicate_ids.add(str(record.get("id")))
                else:
                    seen_keys.add(key)
    except OSError:
        pass
    return duplicate_ids


HARNESS = OpenClaw()
