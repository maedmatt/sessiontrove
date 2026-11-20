"""Oh My Pi (OMP) harness.

OMP is a Pi fork that keeps the Pi session format and adds session titles,
which the shared Pi-format reader understands.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from sessiontrove.harness import (
    Harness,
    JsonObject,
    SessionRef,
    Source,
    resolve_directory,
)
from sessiontrove.harnesses import _pi_format

_TEMPORARY_PATTERNS = ("*.lock", "*.tmp")


class Omp(Harness):
    """Session directories of OMP and the media blobs that sessions reference."""

    name = "omp"

    def sources(self, home: Path, environ: Mapping[str, str]) -> Sequence[Source]:
        agent_dir = resolve_directory(
            environ, "PI_CODING_AGENT_DIR", home / ".omp/agent"
        )
        return (
            Source(
                path=agent_dir / "sessions",
                target=Path("sessions"),
                patterns=("*",),
                exclude_patterns=_TEMPORARY_PATTERNS,
            ),
            Source(
                path=agent_dir / "blobs",
                target=Path("blobs"),
                patterns=("*",),
                exclude_patterns=_TEMPORARY_PATTERNS,
            ),
        )

    def find(self, root: Path) -> list[tuple[JsonObject, SessionRef]]:
        return _pi_format.scan(root, self.name, ("omp", "sessions"))

    def parse(self, session: SessionRef) -> JsonObject:
        return _pi_format.parse_session(session.path, self.name)


HARNESS = Omp()
