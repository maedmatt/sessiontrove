"""Preserving archived copies when a replacement loses data."""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from sessiontrove.private_files import ensure_private_file_mode
from sessiontrove.sqlite_snapshot import has_sqlite_data_loss

_COMPARE_CHUNK_BYTES = 65536

# ENOTSUP and EOPNOTSUPP are one number on Linux and two on macOS, where exFAT
# answers with ENOTSUP.
_HARDLINK_UNSUPPORTED_ERRNOS = frozenset(
    {
        errno.EPERM,
        errno.ENOTSUP,
        errno.EOPNOTSUPP,
        errno.EXDEV,
        errno.EMLINK,
        errno.ENOSYS,
    }
)


def existing_file_stat(path: Path) -> os.stat_result | None:
    """Return ``lstat`` for ``path`` when it is a regular file, else None."""
    try:
        status = os.lstat(path)
    except FileNotFoundError, NotADirectoryError:
        return None
    return status if stat.S_ISREG(status.st_mode) else None


def has_data_loss(
    archived: Path,
    archived_stat: os.stat_result,
    candidate: Path,
    kind: Literal["file", "sqlite"],
) -> bool:
    """Return whether ``candidate`` lost data compared with ``archived``."""
    if kind == "sqlite":
        return has_sqlite_data_loss(archived, candidate)
    try:
        candidate_size = os.lstat(candidate).st_size
    except OSError:
        return True
    if candidate_size < archived_stat.st_size:
        return True
    if archived.suffix.lower() == ".jsonl":
        return not _is_byte_prefix(archived, candidate)
    return False


def _is_byte_prefix(prefix_path: Path, full_path: Path) -> bool:
    """Return whether every byte of ``prefix_path`` begins ``full_path``."""
    try:
        with (
            open(prefix_path, "rb") as prefix_handle,
            open(full_path, "rb") as full_handle,
        ):
            while chunk := prefix_handle.read(_COMPARE_CHUNK_BYTES):
                if full_handle.read(len(chunk)) != chunk:
                    return False
    except OSError:
        return False
    return True


def install_copy(
    temporary: Path,
    destination: Path,
    previous_dir: Path,
    kind: Literal["file", "sqlite"],
    prepare_dir: Callable[[Path], None],
) -> bool:
    """Install ``temporary`` at ``destination``, keeping the old copy on data loss.

    When an existing regular file at ``destination`` would lose data, it is
    moved under ``previous_dir`` with its UTC modification time appended before
    ``temporary`` replaces ``destination``. Returns whether an earlier version
    was kept.
    """
    archived_stat = existing_file_stat(destination)
    if archived_stat is None or not has_data_loss(
        destination, archived_stat, temporary, kind
    ):
        os.replace(temporary, destination)
        return False
    prepare_dir(previous_dir)
    base_name = f"{destination.name}.{format_utc_mtime(archived_stat.st_mtime_ns)}"
    previous_path, linked = _preserve_existing(destination, previous_dir, base_name)
    ensure_private_file_mode(previous_path)
    try:
        os.replace(temporary, destination)
    except BaseException:
        if not linked and not os.path.lexists(destination):
            os.rename(previous_path, destination)
        raise
    return True


def format_utc_mtime(mtime_ns: int) -> str:
    """Format a nanosecond timestamp in UTC, such as ``20261226T101500.123456789Z``."""
    seconds, nanoseconds = divmod(mtime_ns, 1_000_000_000)
    try:
        timestamp = datetime.fromtimestamp(seconds, tz=UTC)
    except OverflowError, OSError, ValueError:
        return str(mtime_ns)
    return f"{timestamp:%Y%m%dT%H%M%S}.{nanoseconds:09d}Z"


def _preserve_existing(
    archived: Path, previous_dir: Path, base_name: str
) -> tuple[Path, bool]:
    """Keep ``archived`` under ``previous_dir`` without overwriting existing files.

    Uses a hard link when supported so ``archived`` stays at its path until
    ``os.replace`` succeeds. Falls back to a non-overwriting rename on
    filesystems without hard links, such as exFAT. Returns the kept path and
    whether it was created as a hard link.
    """
    use_link = True
    counter = 0
    while True:
        name = base_name if counter == 0 else f"{base_name}.{counter}"
        candidate = previous_dir / name
        if use_link:
            try:
                os.link(archived, candidate)
                return candidate, True
            except FileExistsError:
                counter += 1
                continue
            except OSError as error:
                if error.errno not in _HARDLINK_UNSUPPORTED_ERRNOS:
                    raise
                use_link = False
        if not os.path.lexists(candidate):
            os.rename(archived, candidate)
            return candidate, False
        counter += 1
