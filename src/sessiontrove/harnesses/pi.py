"""Pi harness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from sessiontrove.harness import Harness, JsonObject, SessionRef, Source
from sessiontrove.harnesses import _pi_format


class Pi(Harness):
    """Session transcripts of Pi."""

    name = "pi"

    def sources(self, home: Path, environ: Mapping[str, str]) -> Sequence[Source]:
        return (
            Source(
                path=home / ".pi/agent/sessions",
                target=Path("sessions"),
                patterns=("*.jsonl",),
            ),
        )

    def find(self, root: Path) -> list[tuple[JsonObject, SessionRef]]:
        return _pi_format.scan(root, self.name, ("pi", "sessions"))

    def parse(self, session: SessionRef) -> JsonObject:
        return _pi_format.parse_session(session.path, self.name)


HARNESS = Pi()
