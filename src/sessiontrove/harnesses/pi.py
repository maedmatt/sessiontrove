"""Pi harness."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Host, JsonObject, SessionRef, Source
from sessiontrove.harnesses import _pi_format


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

    def find(self, root: Path) -> list[tuple[JsonObject, SessionRef]]:
        return _pi_format.scan(root, self.name, ("pi", "sessions"))

    def parse(self, session: SessionRef) -> JsonObject:
        return _pi_format.parse_session(session.path, self.name)


HARNESS = Pi()
