"""Oh My Pi (OMP) harness.

OMP is a Pi fork that keeps the Pi session format and adds session titles,
which the shared Pi-format reader understands.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Host, Source
from sessiontrove.harnesses import _pi_format
from sessiontrove.harnesses._common import TEMPORARY_PATTERNS
from sessiontrove.records import ContextItem, Session, Transcript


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

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        return _pi_format.find_sessions(store_dir)

    def parse(self, session: Session) -> Transcript:
        return _pi_format.parse_session(session.path, self.name)

    def context(self, session: Session) -> Sequence[ContextItem]:
        return _pi_format.read_context(session.path)


HARNESS = Omp()
