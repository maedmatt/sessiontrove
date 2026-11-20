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

import json
import os
import stat
from collections.abc import Sequence
from pathlib import Path

from sessiontrove.harness import (
    Harness,
    Host,
    JsonObject,
    SessionRef,
    Source,
    list_machine_dirs,
)
from sessiontrove.harnesses import _pi_format
from sessiontrove.harnesses._jsonl import parse_json_line

_TEMPORARY_PATTERNS = ("*.lock", "*.tmp")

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
                exclude_patterns=_TEMPORARY_PATTERNS,
            )
            for agent_dir in sorted(agents_dir.iterdir(), key=lambda path: path.name)
            if _has_sessions(agent_dir)
        )

    def find(self, root: Path) -> list[tuple[JsonObject, SessionRef]]:
        root = Path(os.path.abspath(root))
        found: list[tuple[JsonObject, SessionRef]] = []
        for machine, base in list_machine_dirs(root):
            for sessions_dir in _list_sessions_dirs(base):
                found += self._find_in_sessions_dir(sessions_dir, root, machine)
        return found

    def parse(self, session: SessionRef) -> JsonObject:
        parsed = _pi_format.parse_session(session.path, self.name)
        duplicate_ids = _find_duplicate_ids(session.path)
        if not duplicate_ids:
            return parsed
        # A record whose parent was dropped is attached to the nearest kept parent.
        redirects: dict[str, str | None] = {}
        records: list[JsonObject] = []
        for record in parsed["records"]:
            parent = record.get("parentId")
            while parent in redirects:
                parent = redirects[parent]
            record["parentId"] = parent
            if record["id"] in duplicate_ids:
                redirects[record["id"]] = parent
                continue
            records.append(record)
        parsed["records"] = records
        return parsed

    # Private methods.

    def _find_in_sessions_dir(
        self, sessions_dir: Path, root: Path, machine: str
    ) -> list[tuple[JsonObject, SessionRef]]:
        """Return the sessions of one agent that a user started, with titles."""
        labels = _read_labels(sessions_dir / "sessions.json")
        agent_name = sessions_dir.parent.name
        found: list[tuple[JsonObject, SessionRef]] = []
        for summary, session in _pi_format.scan_directory(
            sessions_dir, root, self.name, machine
        ):
            if summary.get("preview", "").startswith(_SELF_STARTED_PREFIXES):
                continue
            summary["title"] = (
                summary.get("title") or labels.get(summary["session_id"]) or agent_name
            )
            found.append((summary, session))
        return found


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
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True


def _list_sessions_dirs(base: Path) -> list[Path]:
    """Return the ``sessions`` directory of every agent archived below ``base``."""
    agents_dir = base / "openclaw" / "agents"
    if (base / "openclaw").is_symlink() or not _is_real_directory(agents_dir):
        return []
    return [
        agent_dir / "sessions"
        for agent_dir in sorted(agents_dir.iterdir())
        if _is_real_directory(agent_dir) and _is_real_directory(agent_dir / "sessions")
    ]


def _find_duplicate_ids(path: Path) -> set[str]:
    """Return the ids of user messages that repeat an earlier idempotency key."""
    seen_keys: set[str] = set()
    duplicate_ids: set[str] = set()
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                record = parse_json_line(line)
                if record is None or record.get("type") != "message":
                    continue
                message = record.get("message")
                if not isinstance(message, dict) or message.get("role") != "user":
                    continue
                key = message.get("idempotencyKey")
                if not key:
                    continue
                if key in seen_keys:
                    duplicate_ids.add(str(record.get("id")))
                else:
                    seen_keys.add(key)
    except OSError:
        pass
    return duplicate_ids


def _read_labels(path: Path) -> dict[str, str]:
    """Return the label of each session id in the ``sessions.json`` of an agent."""
    if path.is_symlink() or not path.is_file():
        return {}
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            index = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(index, dict):
        return {}
    return {
        entry["sessionId"]: entry["label"]
        for entry in index.values()
        if isinstance(entry, dict) and entry.get("sessionId") and entry.get("label")
    }


def _is_real_directory(path: Path) -> bool:
    """Return whether ``path`` is a readable directory and not a symlink to one."""
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


HARNESS = OpenClaw()
