"""Implementation of ``sessiontrove view``."""

from __future__ import annotations

import sys
from pathlib import Path

from sessiontrove.archive_query import (
    format_freshness_warning,
    require_archive_dir,
    resolve_archive_path,
)
from sessiontrove.cmd_archive import exit_on_termination_signals
from sessiontrove.viewer import serve


def run_view(*, explicit_archive: Path | None, port: int, no_browser: bool) -> int:
    """Serve the archive read-only until interrupted and return the exit code."""
    exit_on_termination_signals()
    try:
        root = require_archive_dir(resolve_archive_path(explicit_archive))
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    warning = format_freshness_warning(root, (), explicit_archive=explicit_archive)
    if warning is not None:
        print(warning, file=sys.stderr)
    try:
        return serve(root, port, open_browser=not no_browser)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
