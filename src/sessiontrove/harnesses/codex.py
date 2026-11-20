"""Codex harness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Source

# Codex compresses a finished rollout with zstd and keeps the name of the
# uncompressed file as a prefix.
_ROLLOUT_PATTERNS = ("*.jsonl", "*.jsonl.zst")


class Codex(Harness):
    """Current and archived rollouts, and the prompt history, of Codex."""

    name = "codex"

    def sources(self, home: Path, environ: Mapping[str, str]) -> Sequence[Source]:
        codex_dir = home / ".codex"
        return (
            Source(
                path=codex_dir / "sessions",
                target=Path("sessions"),
                patterns=_ROLLOUT_PATTERNS,
            ),
            Source(
                path=codex_dir / "archived_sessions",
                target=Path("archived_sessions"),
                patterns=_ROLLOUT_PATTERNS,
            ),
            Source(
                path=codex_dir / "history.jsonl",
                target=Path("history.jsonl"),
                patterns=("*.jsonl",),
            ),
        )


HARNESS = Codex()
