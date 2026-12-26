"""OpenCode harness."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Host, Source


class OpenCode(Harness):
    """SQLite database and legacy JSON storage of OpenCode.

    OpenCode stores its current sessions in ``opencode.db`` and kept older
    sessions as JSON files under ``storage``. Both live under
    ``$XDG_DATA_HOME/opencode`` (default ``~/.local/share/opencode``).
    ``opencode.db`` also contains ``account`` and ``credential`` tables.
    """

    name = "opencode"

    def sources(self, host: Host) -> Sequence[Source]:
        data_home = host.resolve_directory("XDG_DATA_HOME", host.home / ".local/share")
        data_dir = data_home / "opencode"
        return (
            Source(
                path=data_dir / "opencode.db",
                target=Path("opencode.db"),
                kind="sqlite",
            ),
            Source(
                path=data_dir / "storage",
                target=Path("storage"),
                patterns=("*.json",),
            ),
        )


HARNESS = OpenCode()
