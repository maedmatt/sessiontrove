"""OpenClaw harness."""

from __future__ import annotations

import os
import stat
from collections.abc import Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Host, Source
from sessiontrove.harnesses._common import TEMPORARY_PATTERNS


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


HARNESS = OpenClaw()
