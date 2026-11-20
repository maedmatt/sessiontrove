"""Claude Code harness."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Host, Source


class ClaudeCode(Harness):
    """Project transcripts and the prompt history of Claude Code."""

    name = "claude-code"

    def sources(self, host: Host) -> Sequence[Source]:
        config_dir = host.resolve_directory("CLAUDE_CONFIG_DIR", host.home / ".claude")
        return (
            Source(
                path=config_dir / "projects",
                target=Path("projects"),
                # Claude Code stores a long tool output as a file under
                # tool-results and keeps only a reference in the transcript.
                patterns=("*.jsonl", "agent-*.meta.json", "*/tool-results/*"),
            ),
            Source(path=config_dir / "history.jsonl", target=Path("history.jsonl")),
        )


HARNESS = ClaudeCode()
