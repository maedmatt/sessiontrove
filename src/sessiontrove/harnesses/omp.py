"""Oh My Pi (OMP) harness."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Host, Source
from sessiontrove.harnesses._common import TEMPORARY_PATTERNS


class Omp(Harness):
    """Session directories of OMP and the media blobs that sessions reference.

    OMP is a fork of Pi and reads the same two variables as Pi. When one of
    them is set, Pi and OMP store their sessions in the same directory, and
    both harnesses archive that directory.
    """

    name = "omp"

    def sources(self, host: Host) -> Sequence[Source]:
        agent_dir = host.resolve_directory(
            "PI_CODING_AGENT_DIR", host.home / ".omp/agent"
        )
        sessions_dir = host.resolve_directory(
            "PI_CODING_AGENT_SESSION_DIR", agent_dir / "sessions"
        )
        return (
            Source(
                path=sessions_dir,
                target=Path("sessions"),
                exclude_patterns=TEMPORARY_PATTERNS,
            ),
            Source(
                path=agent_dir / "blobs",
                target=Path("blobs"),
                exclude_patterns=TEMPORARY_PATTERNS,
            ),
        )


HARNESS = Omp()
