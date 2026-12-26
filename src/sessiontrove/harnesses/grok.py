"""Grok harness."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Host, Source
from sessiontrove.harnesses._common import TEMPORARY_PATTERNS

# Exclude lock and temporary files plus the rebuildable search index database.
_SESSION_EXCLUDES = (
    *TEMPORARY_PATTERNS,
    "session_search.sqlite",
    "session_search.sqlite-*",
)


class Grok(Harness):
    """Sessions, agent-host databases, transcripts, and tool outputs of Grok."""

    name = "grok"

    def sources(self, host: Host) -> Sequence[Source]:
        grok_dir = host.resolve_directory("GROK_HOME", host.home / ".grok")
        return (
            Source(
                path=grok_dir / "sessions",
                target=Path("sessions"),
                exclude_patterns=_SESSION_EXCLUDES,
            ),
            Source(
                path=grok_dir / "agent-host/sessions",
                target=Path("agent-host/sessions"),
                patterns=("*/session.sqlite",),
                kind="sqlite",
            ),
            Source(
                path=grok_dir / "agent-host/sessions",
                target=Path("agent-host/sessions"),
                patterns=("*/meta.json",),
            ),
            Source(
                path=grok_dir / "agent-host/projects",
                target=Path("agent-host/projects"),
                patterns=("*/agent-transcripts/*",),
                exclude_patterns=TEMPORARY_PATTERNS,
            ),
            Source(
                path=grok_dir / "projects",
                target=Path("projects"),
                patterns=("*/agent-tools/*",),
                exclude_patterns=TEMPORARY_PATTERNS,
            ),
        )


HARNESS = Grok()
