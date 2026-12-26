"""Antigravity CLI harness."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Host, Source


class AntigravityCli(Harness):
    """Conversations, transcripts, and the prompt history of the Antigravity CLI.

    The CLI keeps each conversation as one SQLite database under
    ``conversations`` and writes the transcript, the step outputs, and the
    uploaded files of that conversation under ``brain/<conversation id>``.
    ``implicit`` holds background context that the user did not start, and is
    left out on purpose.
    """

    name = "antigravity-cli"

    def sources(self, host: Host) -> Sequence[Source]:
        cli_dir = host.home / ".gemini/antigravity-cli"
        return (
            Source(
                path=cli_dir / "conversations",
                target=Path("conversations"),
                patterns=("*.db",),
                kind="sqlite",
            ),
            Source(
                path=cli_dir / "conversations",
                target=Path("conversations"),
                # Older versions stored a conversation as a protobuf file.
                patterns=("*.pb",),
            ),
            Source(
                path=cli_dir / "conversation_summaries.db",
                target=Path("conversation_summaries.db"),
                kind="sqlite",
            ),
            Source(
                path=cli_dir / "brain",
                target=Path("brain"),
                # scratch holds the working files of the agent, not the session.
                exclude_patterns=("*/scratch/*",),
            ),
            Source(
                path=cli_dir / "annotations",
                target=Path("annotations"),
                patterns=("*.pbtxt",),
            ),
            Source(path=cli_dir / "history.jsonl", target=Path("history.jsonl")),
        )


HARNESS = AntigravityCli()
