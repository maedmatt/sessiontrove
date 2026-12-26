"""Amp harness."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Host, Source


class Amp(Harness):
    """Thread JSON files and prompt history of Amp.

    On Linux, Amp stores data under ``$XDG_DATA_HOME/amp`` (default
    ``~/.local/share/amp``). On macOS and Windows it ignores ``XDG_DATA_HOME``
    and always uses ``~/.local/share/amp``.
    """

    name = "amp"

    def sources(self, host: Host) -> Sequence[Source]:
        default_data = host.home / ".local/share"
        if host.platform in ("darwin", "win32"):
            data_home = default_data
        else:
            data_home = host.resolve_directory("XDG_DATA_HOME", default_data)
        data_dir = data_home / "amp"
        return (
            Source(
                path=data_dir / "threads",
                target=Path("threads"),
                patterns=("*.json",),
            ),
            Source(path=data_dir / "history.jsonl", target=Path("history.jsonl")),
        )


HARNESS = Amp()
