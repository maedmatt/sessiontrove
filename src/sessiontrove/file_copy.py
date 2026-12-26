"""Writing and updating individual files in an archive."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal, Self

from sessiontrove.mtime import estimate_mtime_step, is_same_mtime, measure_mtime_step
from sessiontrove.previous_versions import existing_file_stat, install_copy
from sessiontrove.private_files import (
    TEMPORARY_DIR_NAME,
    clear_temp_dir,
    create_machine_dir,
    lock_machine_dir,
    prepare_dir,
    prepare_temp_dir,
    restrict_machine_dir,
    temporary_path,
    unlock_machine_dir,
)
from sessiontrove.sqlite_snapshot import (
    SQLITE_COMPANION_SUFFIXES,
    read_sqlite_mtime,
    snapshot_sqlite,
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
        warnings: list[str] | None = None,
    ) -> None:
        self.machine_dir = machine_dir
        self.dry_run = dry_run
        self._prepared_dirs: set[Path] = set()
        self._lock_fd: int | None = None
        self._temp_dir = machine_dir / TEMPORARY_DIR_NAME
        self._is_temp_dir_ready = False
        if dry_run:
            self.mtime_step_ns = estimate_mtime_step(machine_dir)
            return
        create_machine_dir(machine_dir)
        self._lock_fd = lock_machine_dir(machine_dir, warnings)
        try:
            restrict_machine_dir(machine_dir, warnings)
            prepare_temp_dir(self._temp_dir, clear=self._lock_fd is not None)
            self._is_temp_dir_ready = True
            with temporary_path(self._temp_dir) as probe:
                self.mtime_step_ns = measure_mtime_step(probe)
        except BaseException:
            self.close()
            raise
        self._prepared_dirs.add(machine_dir)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    # Methods.

    def close(self) -> None:
        """Empty the temporary directory under the lock and release the lock.

        A directory that this run refused to use is left as it is.
        """
        descriptor = self._lock_fd
        self._lock_fd = None
        if descriptor is None:
            return
        try:
            if self._is_temp_dir_ready:
                clear_temp_dir(self._temp_dir)
                self._temp_dir.rmdir()
        except OSError:
            pass
        finally:
            unlock_machine_dir(descriptor)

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
        harness_dir = self.machine_dir / harness_name
        destination = harness_dir / relative
        _refuse_same_file(source, destination)
        if self._is_unchanged(source, destination, kind):
            return CopyOutcome(copied=False)
        if self.dry_run:
            return CopyOutcome(copied=True)
        self._prepare_dir(destination.parent)
        previous_dir = harness_dir / ".previous" / relative.parent
        with temporary_path(self._temp_dir) as temporary:
            if kind == "sqlite":
                mtime_ns = snapshot_sqlite(source, temporary, copy_bytes)
            else:
                mtime_ns = copy_bytes(source, temporary)
            os.utime(temporary, ns=(mtime_ns, mtime_ns))
            _refuse_same_file(source, destination)
            kept_previous = install_copy(
                temporary, destination, previous_dir, kind, self._prepare_dir
            )
        if kind == "sqlite":
            # Log files that an earlier reader of the archived copy left behind
            # belong to the replaced snapshot and would corrupt the new one.
            for suffix in SQLITE_COMPANION_SUFFIXES:
                destination.with_name(destination.name + suffix).unlink(missing_ok=True)
        return CopyOutcome(copied=True, kept_previous=kept_previous)

    # Private methods.

    def _is_unchanged(
        self, source: Path, destination: Path, kind: Literal["file", "sqlite"]
    ) -> bool:
        """Return whether the archived copy has the stamp of the source."""
        archived = existing_file_stat(destination)
        if archived is None:
            return False
        size, mtime_ns = _read_stamp(source, kind)
        if size is not None and size != archived.st_size:
            return False
        return is_same_mtime(mtime_ns, archived.st_mtime_ns, self.mtime_step_ns)

    def _prepare_dir(self, directory: Path) -> None:
        """Ensure ``directory`` exists and holds no symlink."""
        prepare_dir(directory, self._prepared_dirs)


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


def _refuse_same_file(source: Path, destination: Path) -> None:
    """Raise when ``destination`` and ``source`` refer to the same file."""
    archived = existing_file_stat(destination)
    if archived is None:
        return
    try:
        source_stat = os.stat(source)
    except OSError:
        return
    if (source_stat.st_dev, source_stat.st_ino) == (
        archived.st_dev,
        archived.st_ino,
    ):
        raise ValueError(
            f"destination {destination} is the same file as source {source}"
        )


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
