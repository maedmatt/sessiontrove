"""Pi harness."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Host, Source
from sessiontrove.harnesses import _pi_format
from sessiontrove.records import ContextItem, Session, Transcript


class Pi(Harness):
    """Session transcripts of Pi."""

    name = "pi"

    def sources(self, host: Host) -> Sequence[Source]:
        agent_dir = host.resolve_directory(
            "PI_CODING_AGENT_DIR", host.home / ".pi/agent"
        )
        sessions_dir = host.resolve_directory(
            "PI_CODING_AGENT_SESSION_DIR", agent_dir / "sessions"
        )
        return (
            Source(path=sessions_dir, target=Path("sessions"), patterns=("*.jsonl",)),
        )

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        return _pi_format.find_sessions(store_dir)

    def parse(self, session: Session) -> Transcript:
        return _pi_format.parse_session(session.path, self.name)

    def context(self, session: Session) -> Sequence[ContextItem]:
        return _pi_format.read_context(session.path)


HARNESS = Pi()
