"""Archive location resolution, validation, freshness warnings, and batch pool."""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sessiontrove.harness import Harness
from sessiontrove.private_files import read_last_backup
from sessiontrove.records import Session
from sessiontrove.registry import load_harnesses
from sessiontrove.scan import list_machine_dirs
from sessiontrove.text_format import format_cli_command, sanitize_line

ARCHIVE_ENV_VAR = "SESSIONTROVE_ARCHIVE"
DEFAULT_ARCHIVE = Path("~/.sessiontrove")
# A little more than the longest gap between two scheduled backups.
STALE_ARCHIVE_AGE_S = 21 * 86400.0
_MAX_WORKERS = 6

_WORKER_HARNESSES: dict[str, Harness] = {}


class UsageError(ValueError):
    """Raised for an invalid command-line option value (CLI exit code 2)."""


def resolve_archive_path(
    explicit: Path | str | None, environ: Mapping[str, str] | None = None
) -> Path:
    """Resolve the archive path from flag, ``SESSIONTROVE_ARCHIVE``, or default."""
    if explicit is not None:
        if isinstance(explicit, str):
            if not explicit.strip():
                raise UsageError("--archive must not be empty.")
            return Path(explicit).expanduser()
        return explicit.expanduser()
    env = os.environ if environ is None else environ
    if ARCHIVE_ENV_VAR in env:
        override = env[ARCHIVE_ENV_VAR]
        if not override.strip():
            raise UsageError(
                f"{ARCHIVE_ENV_VAR} is set but empty. "
                "Unset it or set it to a directory path."
            )
        return Path(override).expanduser()
    return DEFAULT_ARCHIVE.expanduser()


def require_archive_dir(path: Path) -> Path:
    """Return resolved ``path`` when it is an existing directory, else raise."""
    if path.is_dir():
        return path.resolve()
    raise ValueError(
        f"archive not found at {path}. "
        "Run 'sessiontrove archive' to create one, or pass --archive PATH."
    )


def check_non_negative(flag: str, value: int) -> None:
    """Raise :class:`UsageError` when an integer option is negative."""
    if value < 0:
        raise UsageError(
            f"{flag} must be 0 or greater, got {value}. Use 0 for no limit."
        )


def validate_agent_names(
    agents: Sequence[str], known_agents: Sequence[str]
) -> frozenset[str] | None:
    """Validate requested ``--agent`` names against ``known_agents``."""
    if not agents:
        return None
    known = set(known_agents)
    unknown = sorted(set(agents) - known)
    if unknown:
        available = ", ".join(sorted(known))
        raise UsageError(
            f"unknown agent: {', '.join(unknown)}. Available agents: {available}."
        )
    return frozenset(agents)


def map_session_batches[S, T](
    items: Sequence[S],
    harnesses: Mapping[str, Harness],
    worker: Callable[[Sequence[S], Mapping[str, Harness]], list[T]],
    *,
    parallel_threshold: int = 16,
    chunks_per_worker: int = 2,
) -> list[T]:
    """Run ``worker`` over ``items``, fanning out across processes for large lists."""
    if not items:
        return []
    if len(items) < parallel_threshold:
        return worker(items, harnesses)
    workers = min(_MAX_WORKERS, os.cpu_count() or 1)
    num_chunks = workers * chunks_per_worker
    chunk_size = max(1, (len(items) + num_chunks - 1) // num_chunks)
    tasks = [
        (worker, tuple(items[i : i + chunk_size]))
        for i in range(0, len(items), chunk_size)
    ]
    results: list[T] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch_result in pool.map(_run_batch_worker, tasks):
            results.extend(batch_result)
    return results


def _run_batch_worker(
    task: tuple[
        Callable[[Sequence[Any], Mapping[str, Harness]], list[Any]],
        tuple[Any, ...],
    ],
) -> list[Any]:
    """Load harnesses once per worker process and invoke ``worker`` on one batch."""
    worker, batch = task
    if not _WORKER_HARNESSES:
        _WORKER_HARNESSES.update({h.name: h for h in load_harnesses()})
    return worker(batch, _WORKER_HARNESSES)


def emit_freshness_warning(
    root: Path,
    sessions: Sequence[Session],
    *,
    explicit_archive: Path | None,
) -> None:
    """Print a note to stderr when the archive is older than three weeks."""
    warning = format_freshness_warning(
        root, sessions, explicit_archive=explicit_archive
    )
    if warning is not None:
        print(warning, file=sys.stderr)


def emit_skipped_warning(skipped: int) -> None:
    """Print one stderr line when damaged or unreadable sessions were skipped."""
    if skipped <= 0:
        return
    noun = "session" if skipped == 1 else "sessions"
    print(f"note: skipped {skipped} damaged or unreadable {noun}", file=sys.stderr)


def silence_broken_pipe() -> None:
    """Redirect stdout to devnull so Python exits quietly after a closed pipe."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, sys.stdout.fileno())
        finally:
            os.close(devnull)
    except OSError, ValueError:
        pass


def error_exit_code(error: Exception) -> int:
    """Print ``error`` to stderr and return 2 for :class:`UsageError`, else 1."""
    print(f"error: {sanitize_line(str(error))}", file=sys.stderr)
    return 2 if isinstance(error, UsageError) else 1


def archive_last_updated(root: Path, sessions: Sequence[Session]) -> float | None:
    """Return the time (epoch seconds) of the newest backup of any machine.

    The modification time of the machine directory stands in until the first
    complete backup leaves a marker. Older versions left none.
    """
    machine_names = {session.machine for session in sessions if session.machine}
    if machine_names:
        directories = [root / name for name in machine_names]
    elif sessions:
        directories = [root]
    else:
        children = [directory for _, directory in list_machine_dirs(root)[1:]]
        directories = children or [root]
    mtimes: list[float] = []
    for directory in directories:
        try:
            mtimes.append(read_last_backup(directory) or os.stat(directory).st_mtime)
        except OSError:
            continue
    return max(mtimes) if mtimes else None


def format_freshness_warning(
    root: Path,
    sessions: Sequence[Session],
    *,
    explicit_archive: Path | None,
    now_s: float | None = None,
) -> str | None:
    """Return a one-line stderr warning if the archive is older than three weeks."""
    last_updated = archive_last_updated(root, sessions)
    if last_updated is None:
        return None
    current_s = time.time() if now_s is None else now_s
    age_s = current_s - last_updated
    if age_s <= STALE_ARCHIVE_AGE_S:
        return None
    stamp = datetime.fromtimestamp(last_updated, UTC).strftime("%Y-%m-%d %H:%M UTC")
    age_label = f"{int(age_s // 86400)} days ago"
    refresh_cmd = format_cli_command(["archive"], explicit_archive=explicit_archive)
    if refresh_cmd is None:
        return f"note: archive last updated {stamp} ({age_label})"
    return (
        f"note: archive last updated {stamp} ({age_label}); "
        f"run '{refresh_cmd}' to refresh"
    )
