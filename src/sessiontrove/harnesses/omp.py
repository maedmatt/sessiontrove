"""Oh My Pi (OMP) harness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Source, resolve_directory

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


HARNESS = Omp()
