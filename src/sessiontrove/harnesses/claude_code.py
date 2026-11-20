"""Claude Code harness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Source


class ClaudeCode(Harness):
    """Project transcripts and the prompt history of Claude Code."""

    name = "claude-code"

    def sources(self, home: Path, environ: Mapping[str, str]) -> Sequence[Source]:
        config_dir = Path(
            environ.get("CLAUDE_CONFIG_DIR", home / ".claude")
        ).expanduser()
        return (
            Source(
                path=config_dir / "projects",
                target=Path("projects"),
                patterns=("*.jsonl", "agent-*.meta.json"),
            ),
            Source(
                path=config_dir / "history.jsonl",
                target=Path("history.jsonl"),
                patterns=("*.jsonl",),
            ),
        )


HARNESS = ClaudeCode()
