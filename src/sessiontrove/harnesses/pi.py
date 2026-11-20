"""Pi harness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Source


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


HARNESS = Pi()
