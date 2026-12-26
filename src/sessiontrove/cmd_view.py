"""Implementation of ``sessiontrove view``."""

from __future__ import annotations

import sys
from pathlib import Path

from sessiontrove.archive_query import (
    UsageError,
    error_exit_code,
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
        if port < 0 or port > 65535:
            raise UsageError(f"--port must be between 0 and 65535, got {port}.")
        root = require_archive_dir(resolve_archive_path(explicit_archive))
    except ValueError as error:
        return error_exit_code(error)
    warning = format_freshness_warning(root, (), explicit_archive=explicit_archive)
    if warning is not None:
        print(warning, file=sys.stderr)
    try:
        return serve(root, port, open_browser=not no_browser)
    except (OSError, ValueError) as error:
        return error_exit_code(error)
