"""OpenClaw harness."""

from __future__ import annotations

import os
import stat
from collections.abc import Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Host, Source

_TEMPORARY_PATTERNS = ("*.lock", "*.tmp")


class OpenClaw(Harness):
    """The ``sessions`` directory of every OpenClaw agent."""

    name = "openclaw"

    def sources(self, host: Host) -> Sequence[Source]:
        state_dir = host.resolve_directory(
            "OPENCLAW_STATE_DIR", host.home / ".openclaw"
        )
        agents_dir = state_dir / "agents"
        if not _is_real_directory(agents_dir):
            return ()
        return tuple(
            Source(
                path=agent_dir / "sessions",
                target=Path("agents") / agent_dir.name / "sessions",
                exclude_patterns=_TEMPORARY_PATTERNS,
            )
            for agent_dir in sorted(agents_dir.iterdir(), key=lambda path: path.name)
            if _is_real_directory(agent_dir)
            and _is_real_directory(agent_dir / "sessions")
        )


def _is_real_directory(path: Path) -> bool:
    """Return whether ``path`` is a directory and not a symlink to one."""
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


HARNESS = OpenClaw()
