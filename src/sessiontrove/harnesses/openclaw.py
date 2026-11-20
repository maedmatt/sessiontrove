"""OpenClaw harness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Source, resolve_directory

_TEMPORARY_PATTERNS = ("*.lock", "*.tmp")


class OpenClaw(Harness):
    """The ``sessions`` directory of every OpenClaw agent."""

    name = "openclaw"

    def sources(self, home: Path, environ: Mapping[str, str]) -> Sequence[Source]:
        state_dir = resolve_directory(environ, "OPENCLAW_STATE_DIR", home / ".openclaw")
        agents_dir = state_dir / "agents"
        if not _is_real_directory(agents_dir):
            return ()
        return tuple(
            Source(
                path=agent_dir / "sessions",
                target=Path("agents") / agent_dir.name / "sessions",
                patterns=("*",),
                exclude_patterns=_TEMPORARY_PATTERNS,
            )
            for agent_dir in sorted(agents_dir.iterdir(), key=lambda path: path.name)
            if _is_real_directory(agent_dir)
            and _is_real_directory(agent_dir / "sessions")
        )


def _is_real_directory(path: Path) -> bool:
    """Return whether ``path`` is a directory and not a symlink to one."""
    return path.is_dir() and not path.is_symlink()


HARNESS = OpenClaw()
