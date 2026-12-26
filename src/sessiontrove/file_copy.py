"""Writing and updating individual files in an archive."""

from __future__ import annotations

import errno
import os
import shutil
import stat
import tempfile
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Literal

from sessiontrove.mtime import estimate_mtime_step, is_same_mtime, measure_mtime_step
from sessiontrove.sqlite_snapshot import (
    SQLITE_COMPANION_SUFFIXES,
    has_sqlite_data_loss,
    read_sqlite_mtime,
    snapshot_sqlite,
)

TEMPORARY_PREFIX = ".sessiontrove-"
# Age after which a temporary file counts as left behind by a killed run.
_STALE_TEMPORARY_AGE_S = 3600.0
_HARDLINK_UNSUPPORTED_ERRNOS = frozenset(
    {errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV, errno.EMLINK, errno.ENOSYS}
)


@dataclass(frozen=True, slots=True)
class CopyOutcome:
    """Result of copying one file into the archive."""

    copied: bool
    """Whether the file was copied, or would be copied in a dry run."""

    kept_previous: bool = False
    """Whether the replaced archived copy was moved to ``.previous``."""


class ArchiveWriter:
    """Copy session files into one machine directory of an archive."""

    def __init__(
        self,
        machine_dir: Path,
        *,
        dry_run: bool = False,
        mtime_step_ns: int = 1,
        prepared_dirs: set[Path] | None = None,
    ) -> None:
        self.machine_dir = machine_dir
        self.dry_run = dry_run
        self.mtime_step_ns = mtime_step_ns
        self._prepared_dirs: set[Path] = (
            set() if prepared_dirs is None else prepared_dirs
        )

    @classmethod
    def create(
        cls,
        machine_dir: Path,
        *,
        dry_run: bool = False,
        warnings: list[str] | None = None,
    ) -> ArchiveWriter:
        """Prepare ``machine_dir`` for a run and return a writer for it."""
        if dry_run:
            return cls(
                machine_dir,
                dry_run=True,
                mtime_step_ns=estimate_mtime_step(machine_dir),
            )
        _create_machine_dir(machine_dir, warnings)
        remove_stale_temporaries(machine_dir)
        step_ns = measure_mtime_step(machine_dir, temporary_prefix=TEMPORARY_PREFIX)
        return cls(
            machine_dir,
            dry_run=False,
            mtime_step_ns=step_ns,
            prepared_dirs={machine_dir},
        )

    # Methods.

    def copy(
        self,
        source: Path,
        harness_name: str,
        relative: Path,
        kind: Literal["file", "sqlite"] = "file",
    ) -> CopyOutcome:
        """Copy one file with mode 0600 and return what changed.

        The file is written under a temporary name and then renamed, so an
        interrupted run never leaves a partial file under the final name. When
        the new copy loses data compared with an existing archived copy, the
        archived copy is moved under ``.previous`` before being replaced.
        """
        destination = self.machine_dir / harness_name / relative
        if self._is_unchanged(source, destination, kind):
            return CopyOutcome(copied=False)
        if self.dry_run:
            return CopyOutcome(copied=True)
        self._prepare_dir(destination.parent)
        kept_previous = False
        with temporary_path(destination.parent) as temporary:
            if kind == "sqlite":
                mtime_ns = snapshot_sqlite(source, temporary, copy_bytes)
            else:
                mtime_ns = copy_bytes(source, temporary)
            os.utime(temporary, ns=(mtime_ns, mtime_ns))
            kept_previous = self._install_copy(
                temporary, destination, harness_name, relative, kind
            )
        if kind == "sqlite":
            # Log files that an earlier reader of the archived copy left behind
            # belong to the replaced snapshot and would corrupt the new one.
            for suffix in SQLITE_COMPANION_SUFFIXES:
                destination.with_name(destination.name + suffix).unlink(missing_ok=True)
        return CopyOutcome(copied=True, kept_previous=kept_previous)

    # Private methods.

    def _install_copy(
        self,
        temporary: Path,
        destination: Path,
        harness_name: str,
        relative: Path,
        kind: Literal["file", "sqlite"],
    ) -> bool:
        """Install ``temporary`` at ``destination``, keeping the old copy on loss."""
        archived_stat = _existing_file_stat(destination)
        if archived_stat is None or not _has_data_loss(
            destination, archived_stat, temporary, kind
        ):
            os.replace(temporary, destination)
            return False
        previous_dir = self.machine_dir / harness_name / ".previous" / relative.parent
        self._prepare_dir(previous_dir)
        base_name = f"{relative.name}.{_format_utc_mtime(archived_stat.st_mtime_ns)}"
        previous_path, linked = _preserve_existing(destination, previous_dir, base_name)
        try:
            os.replace(temporary, destination)
        except BaseException:
            if linked:
                previous_path.unlink(missing_ok=True)
            else:
                os.rename(previous_path, destination)
            raise
        _ensure_private_file_mode(previous_path)
        return True

    def _is_unchanged(
        self, source: Path, destination: Path, kind: Literal["file", "sqlite"]
    ) -> bool:
        """Return whether the archived copy has the stamp of the source."""
        archived = _existing_file_stat(destination)
        if archived is None:
            return False
        size, mtime_ns = _read_stamp(source, kind)
        if size is not None and size != archived.st_size:
            return False
        return is_same_mtime(mtime_ns, archived.st_mtime_ns, self.mtime_step_ns)

    def _prepare_dir(self, directory: Path) -> None:
        """Make ``directory`` below the machine directory ready to receive a file.

        A missing directory is created with mode 0700. An existing one must not
        be a symlink, because a link would send the file outside the archive,
        and loses the temporary files that a killed run left in it.
        """
        if directory in self._prepared_dirs or directory == directory.parent:
            return
        self._prepare_dir(directory.parent)
        try:
            mode = os.lstat(directory).st_mode
        except FileNotFoundError:
            directory.mkdir(mode=0o700, exist_ok=True)
        else:
            if stat.S_ISLNK(mode):
                raise OSError(f"{directory} in the archive is a symbolic link")
            remove_stale_temporaries(directory)
        self._prepared_dirs.add(directory)


def remove_stale_temporaries(directory: Path) -> None:
    """Delete the temporary files that a killed run left in ``directory``."""
    oldest_kept_s = time.time() - _STALE_TEMPORARY_AGE_S
    with os.scandir(directory) as entries:
        names = [entry.name for entry in entries]
    for name in names:
        if not name.startswith(TEMPORARY_PREFIX):
            continue
        path = directory / name
        try:
            status = os.lstat(path)
            if stat.S_ISREG(status.st_mode) and status.st_mtime < oldest_kept_s:
                os.unlink(path)
        except FileNotFoundError:
            # Another run removed the file first.
            continue


@contextmanager
def temporary_path(directory: Path) -> Generator[Path, None, None]:
    """Yield an empty file with mode 0600 and delete what is left of it."""
    handle, name = tempfile.mkstemp(dir=directory, prefix=TEMPORARY_PREFIX)
    os.close(handle)
    temporary = Path(name)
    try:
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)
        for suffix in SQLITE_COMPANION_SUFFIXES:
            temporary.with_name(temporary.name + suffix).unlink(missing_ok=True)


def copy_bytes(source: Path, temporary: Path, *, must_be_stable: bool = False) -> int:
    """Copy the bytes of ``source`` and return the modification time they match.

    A file that changes while it is read is read once more. If it changes
    again, the copy keeps the time read before the bytes, so the next run
    copies the file again. With ``must_be_stable`` such a copy is an error.
    """
    descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with open(descriptor, "rb") as reader:
        mtime_ns, is_stable = _copy_bytes_once(reader, temporary)
        if not is_stable:
            mtime_ns, is_stable = _copy_bytes_once(reader, temporary)
    if must_be_stable and not is_stable:
        raise OSError("the file changed while it was copied")
    return mtime_ns


def _copy_bytes_once(reader: BinaryIO, temporary: Path) -> tuple[int, bool]:
    """Copy from the start of ``reader`` and report whether the file held still.

    Returns the modification time read before the bytes, and whether the size
    and time were the same after the bytes were read.
    """
    before = os.fstat(reader.fileno())
    reader.seek(0)
    with open(temporary, "wb") as writer:
        shutil.copyfileobj(reader, writer)
        writer.flush()
        # Without the sync, a power loss after the rename can leave an empty
        # file under the final name.
        os.fsync(writer.fileno())
    after = os.fstat(reader.fileno())
    is_stable = (before.st_size, before.st_mtime_ns) == (
        after.st_size,
        after.st_mtime_ns,
    )
    return before.st_mtime_ns, is_stable


def _create_machine_dir(machine_dir: Path, warnings: list[str] | None) -> None:
    """Create the archive and machine directories, readable by the owner only."""
    destination = machine_dir.parent
    destination.mkdir(parents=True, exist_ok=True)
    if os.path.islink(machine_dir):
        raise ValueError(
            f"{machine_dir} is a symbolic link. "
            "The machine directory must be a real directory."
        )
    machine_dir.mkdir(exist_ok=True)
    for directory in (destination, machine_dir):
        try:
            os.chmod(directory, 0o700)
        except OSError as error:
            # Filesystems without POSIX permissions, such as exFAT, refuse chmod.
            if warnings is not None:
                reason = error.strerror or str(error)
                warnings.append(f"cannot limit {directory} to its owner: {reason}")


def _read_stamp(
    source: Path, kind: Literal["file", "sqlite"]
) -> tuple[int | None, int]:
    """Return the size and modification time that identify the source content.

    A SQLite database can have recent changes in a write-ahead log, and its
    snapshot can differ in size from the database file. Its stamp is the newer
    time of the database and the log, and has no size. On an archive
    filesystem that stores times in steps of a second or more, a second write
    within the same step is therefore copied only after the next write.
    """
    if kind == "sqlite":
        return None, read_sqlite_mtime(source)
    status = os.lstat(source)
    return status.st_size, status.st_mtime_ns


def _existing_file_stat(path: Path) -> os.stat_result | None:
    """Return ``lstat`` for ``path`` when it is a regular file, else None."""
    try:
        status = os.lstat(path)
    except FileNotFoundError, NotADirectoryError:
        return None
    return status if stat.S_ISREG(status.st_mode) else None


def _has_data_loss(
    archived: Path,
    archived_stat: os.stat_result,
    candidate: Path,
    kind: Literal["file", "sqlite"],
) -> bool:
    """Return whether ``candidate`` lost data compared with ``archived``."""
    if kind == "sqlite":
        return has_sqlite_data_loss(archived, candidate)
    try:
        return os.lstat(candidate).st_size < archived_stat.st_size
    except OSError:
        return True


def _format_utc_mtime(mtime_ns: int) -> str:
    """Format a nanosecond timestamp in UTC, such as ``20261226T101500.123456789Z``."""
    seconds, nanoseconds = divmod(mtime_ns, 1_000_000_000)
    try:
        timestamp = datetime.fromtimestamp(seconds, tz=timezone.utc)
    except OverflowError, OSError, ValueError:
        return str(mtime_ns)
    return f"{timestamp:%Y%m%dT%H%M%S}.{nanoseconds:09d}Z"


def _preserve_existing(
    archived: Path, previous_dir: Path, base_name: str
) -> tuple[Path, bool]:
    """Keep ``archived`` under ``previous_dir`` without overwriting existing files.

    Returns the kept path and whether it was created as a hard link.
    """
    counter = 0
    while True:
        name = base_name if counter == 0 else f"{base_name}.{counter}"
        candidate = previous_dir / name
        try:
            os.link(archived, candidate)
            return candidate, True
        except FileExistsError:
            counter += 1
        except OSError as error:
            if error.errno not in _HARDLINK_UNSUPPORTED_ERRNOS:
                raise
            return _rename_to_unused(archived, previous_dir, base_name), False


def _rename_to_unused(archived: Path, previous_dir: Path, base_name: str) -> Path:
    """Move ``archived`` to an unused name in ``previous_dir`` without hard links."""
    counter = 0
    while True:
        name = base_name if counter == 0 else f"{base_name}.{counter}"
        candidate = previous_dir / name
        if not os.path.lexists(candidate):
            os.rename(archived, candidate)
            return candidate
        counter += 1


def _ensure_private_file_mode(path: Path) -> None:
    """Set mode 0600 on ``path`` when supported by the filesystem."""
    try:
        if stat.S_IMODE(os.lstat(path).st_mode) != 0o600:
            os.chmod(path, 0o600)
    except OSError:
        pass
