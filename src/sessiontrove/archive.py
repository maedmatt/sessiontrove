"""Copy the session files of each harness into a per-machine archive."""

from __future__ import annotations

import fnmatch
import os
import shutil
import sqlite3
import stat
import tempfile
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Literal

from sessiontrove.harness import Harness, Host, Source, check_directory_name

_TEMPORARY_PREFIX = ".sessiontrove-"
# Age after which a temporary file counts as left behind by a killed run.
_STALE_TEMPORARY_AGE_S = 3600.0
# Files that SQLite can leave next to a database it has opened.
_SQLITE_COMPANION_SUFFIXES = ("-journal", "-wal", "-shm")
_SQLITE_HEADER = b"SQLite format 3\x00"
# Value of header bytes 18 and 19 of a database in write-ahead mode.
_SQLITE_WAL_VERSION = 2
# Time after which a locked database is reported instead of waited for.
_SQLITE_LOCK_TIMEOUT_S = 10.0
# Steps in which filesystems store modification times: 1 ns on APFS and ext4,
# 100 ns on NTFS, 10 ms on exFAT, 1 s on HFS+, 2 s on FAT.
_MTIME_STEPS_NS = (
    1,
    100,
    1_000,
    1_000_000,
    10_000_000,
    1_000_000_000,
    2_000_000_000,
)
# A time with a non-zero digit at every step above and an odd second, so the
# time that the filesystem stores for it shows the step of that filesystem.
_PROBE_MTIME_NS = 1_234_567_891_234_567_891


@dataclass(frozen=True, slots=True)
class Failure:
    """One file or harness that could not be archived."""

    harness: str
    """Name of the harness."""

    path: Path | None
    """File or directory that failed, when the error names one."""

    reason: str
    """Message of the error."""


@dataclass(slots=True)
class ArchiveReport:
    """Outcome of one :func:`archive` run."""

    machine_dir: Path
    """Directory that holds the archive of this machine."""

    num_copied: dict[str, int] = field(default_factory=dict)
    """Number of files copied per harness that has session data on this machine."""

    failures: list[Failure] = field(default_factory=list)
    """Files and harnesses that were skipped because of an error."""

    warnings: list[str] = field(default_factory=list)
    """Problems that did not stop any file from being archived."""


@dataclass(slots=True)
class _Run:
    """State that the copies of one run share."""

    machine_dir: Path
    dry_run: bool

    mtime_step_ns: int = 1
    """Step in which the archive filesystem stores modification times."""

    prepared_dirs: set[Path] = field(default_factory=set)
    """Archive directories that exist, hold no symlink, and were cleaned."""


def archive(
    destination: Path,
    machine: str,
    harnesses: Sequence[Harness],
    *,
    host: Host | None = None,
    dry_run: bool = False,
) -> ArchiveReport:
    """Copy the new and changed session files of ``harnesses`` into the archive.

    Files go to ``destination/machine/<harness name>``. A file is copied when
    its size or modification time differs from the archived copy. Nothing is
    ever deleted from the archive. An error on one file is recorded in the
    report and the run continues with the next file.

    Args:
      destination: Archive directory, created with mode 0700 when missing.
      machine: Directory name that keeps this machine apart from the others.
      harnesses: Harnesses whose sessions are copied.
      host: Computer that the harnesses search. Defaults to the current one.
      dry_run: Count the files that a run would copy, and write nothing.
    """
    check_directory_name("machine", machine)
    for harness in harnesses:
        check_directory_name(f"harness name {harness.name!r}", harness.name)
    host = Host.current() if host is None else host
    destination = _absolute(destination.expanduser())
    report = ArchiveReport(machine_dir=destination / machine)

    sources = _collect_sources(harnesses, host, report)
    _check_destination(report.machine_dir, sources)
    present = _select_present(sources, report)
    if not present:
        return report
    run = _Run(machine_dir=report.machine_dir, dry_run=dry_run)
    if dry_run:
        run.mtime_step_ns = _estimate_mtime_step(report.machine_dir)
    else:
        _create_machine_dir(destination, report)
        _remove_stale_temporaries(report.machine_dir)
        run.mtime_step_ns = _measure_mtime_step(report.machine_dir)
        run.prepared_dirs.add(report.machine_dir)

    for name, source in present:
        report.num_copied.setdefault(name, 0)

        def record_failure(error: OSError, name: str = name) -> None:
            report.failures.append(_to_failure(name, error))

        for path, relative in _list_files(source, record_failure):
            target = report.machine_dir / name / relative
            try:
                report.num_copied[name] += _copy(run, path, target, source.kind)
            except (OSError, sqlite3.Error) as error:
                # A harness may delete a file after it was listed. That file
                # is no longer part of the sessions, so it is not a failure.
                if not _is_missing(path):
                    report.failures.append(_to_failure(name, error, path))
    return report


def _collect_sources(
    harnesses: Sequence[Harness], host: Host, report: ArchiveReport
) -> list[tuple[str, Source]]:
    """Return ``(harness name, source)`` pairs, recording harnesses that fail."""
    sources: list[tuple[str, Source]] = []
    for harness in harnesses:
        try:
            sources += [(harness.name, source) for source in harness.sources(host)]
        except OSError as error:
            report.failures.append(_to_failure(harness.name, error))
    return sources


def _select_present(
    sources: Sequence[tuple[str, Source]], report: ArchiveReport
) -> list[tuple[str, Source]]:
    """Return the sources whose path exists, recording those that cannot be read."""
    present: list[tuple[str, Source]] = []
    for name, source in sources:
        try:
            os.stat(_absolute(source.path))
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as error:
            report.failures.append(_to_failure(name, error, source.path))
            continue
        present.append((name, source))
    return present


def _to_failure(name: str, error: Exception, path: Path | None = None) -> Failure:
    """Return the failure record for ``error``, with the path it is about."""
    if path is None and isinstance(error, OSError) and error.filename:
        path = Path(os.fsdecode(error.filename))
    if isinstance(error, OSError) and error.strerror:
        return Failure(name, path, error.strerror)
    return Failure(name, path, str(error) or type(error).__name__)


def _absolute(path: Path) -> Path:
    """Return ``path`` as an absolute path without resolving symlinks."""
    return Path(os.path.abspath(path))


def _is_missing(path: Path) -> bool:
    """Return whether nothing exists at ``path``, not even a symlink."""
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    return False


def _has_file_type(
    path: Path,
    is_type: Callable[[int], bool],
    record_failure: Callable[[OSError], None],
) -> bool:
    """Return whether ``path`` itself, not a link target, has the file type."""
    try:
        return is_type(os.lstat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as error:
        record_failure(error)
        return False


def _read_identity(path: Path) -> tuple[int, int] | None:
    """Return the device and inode of ``path``, or None when it cannot be read."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    return status.st_dev, status.st_ino


def _read_ancestor_identities(path: Path) -> set[tuple[int, int]]:
    """Return the identity of ``path`` and of each directory that contains it.

    Symlinks in ``path`` are resolved first. Paths that do not exist yet have
    no identity and are left out.
    """
    real_path = Path(os.path.realpath(path))
    identities = (_read_identity(item) for item in (real_path, *real_path.parents))
    return {identity for identity in identities if identity is not None}


def _check_destination(
    machine_dir: Path, sources: Sequence[tuple[str, Source]]
) -> None:
    """Raise when the archive and a copied directory contain one another.

    Directories are compared by device and inode, so a symlink or a different
    spelling of a name on a case-insensitive filesystem does not hide a match.
    """
    archive_identities = _read_ancestor_identities(machine_dir)
    machine_identity = _read_identity(machine_dir)
    for _, source in sources:
        root = _absolute(source.path)
        root_identity = _read_identity(root)
        if root_identity is None or not os.path.isdir(root):
            continue
        if root_identity in archive_identities:
            raise ValueError(f"destination cannot be inside {root}")
        if machine_identity in _read_ancestor_identities(root):
            raise ValueError(f"destination cannot contain {root}")


def _create_machine_dir(destination: Path, report: ArchiveReport) -> None:
    """Create the archive and machine directories, readable by the owner only."""
    destination.mkdir(parents=True, exist_ok=True)
    if os.path.islink(report.machine_dir):
        raise ValueError(
            f"{report.machine_dir} is a symbolic link. "
            "The machine directory must be a real directory."
        )
    report.machine_dir.mkdir(exist_ok=True)
    for directory in (destination, report.machine_dir):
        try:
            os.chmod(directory, 0o700)
        except OSError as error:
            # Filesystems without POSIX permissions, such as exFAT, refuse chmod.
            reason = error.strerror or str(error)
            report.warnings.append(f"cannot limit {directory} to its owner: {reason}")


def _measure_mtime_step(directory: Path) -> int:
    """Return the step in which the filesystem of ``directory`` stores times."""
    with _temporary_path(directory) as probe:
        os.utime(probe, ns=(_PROBE_MTIME_NS, _PROBE_MTIME_NS))
        stored_ns = os.stat(probe).st_mtime_ns
    return _guess_mtime_step(stored_ns)


def _estimate_mtime_step(machine_dir: Path) -> int:
    """Return the time step of the archive filesystem without writing to it.

    A dry run cannot write the probe file. It takes the smallest step that the
    times of the machine directory and of its entries allow, which is exact
    as soon as one of them has a time between two coarse steps.
    """
    try:
        with os.scandir(machine_dir) as entries:
            stored = [
                entry.stat(follow_symlinks=False).st_mtime_ns for entry in entries
            ]
        stored.append(os.lstat(machine_dir).st_mtime_ns)
    except OSError:
        return 1
    return min(_guess_mtime_step(stored_ns) for stored_ns in stored)


def _guess_mtime_step(stored_ns: int) -> int:
    """Return the largest known step that the stored time is a multiple of."""
    return max(step for step in _MTIME_STEPS_NS if stored_ns % step == 0)


def _matches_any(relative: Path, globs: tuple[str, ...]) -> bool:
    """Return whether one glob selects the file at ``relative``."""
    return any(
        fnmatch.fnmatch(relative.as_posix() if "/" in glob else relative.name, glob)
        for glob in globs
    )


def _is_selected(relative: Path, source: Source) -> bool:
    """Return whether the patterns of ``source`` select the file at ``relative``."""
    return _matches_any(relative, source.patterns) and not _matches_any(
        relative, source.exclude_patterns
    )


def _is_excluded_dir(relative: Path, source: Source) -> bool:
    """Return whether every file below the directory at ``relative`` is excluded.

    That holds when the directory matches an exclude glob without its final
    ``/*``, because ``*`` matches the rest of any path below it.
    """
    return any(
        glob.endswith("/*") and fnmatch.fnmatch(relative.as_posix(), glob[:-2])
        for glob in source.exclude_patterns
    )


def _list_files(
    source: Source, record_failure: Callable[[OSError], None]
) -> list[tuple[Path, Path]]:
    """Return ``(file, archive location)`` pairs for the files of one source.

    The archive location is relative to the directory of the harness. The path
    of the source itself may be a symlink. Symlinks below it are skipped, both
    files and directories. A file or directory that cannot be read is passed
    to ``record_failure``.
    """
    link = _absolute(source.path)
    root = Path(os.path.realpath(link))
    try:
        root_mode = os.stat(root).st_mode
    except OSError as error:
        record_failure(error)
        return []
    if stat.S_ISREG(root_mode):
        is_selected = _is_selected(Path(link.name), source)
        return [(root, source.target)] if is_selected else []
    if not stat.S_ISDIR(root_mode):
        return []

    selected: list[tuple[Path, Path]] = []
    for directory, dirnames, filenames in os.walk(root, onerror=record_failure):
        current = Path(directory)
        # Assigning in place stops os.walk from descending into symlinks.
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not _is_excluded_dir((current / name).relative_to(root), source)
            and _has_file_type(current / name, stat.S_ISDIR, record_failure)
        )
        for filename in sorted(filenames):
            path = current / filename
            relative = path.relative_to(root)
            if _is_selected(relative, source) and _has_file_type(
                path, stat.S_ISREG, record_failure
            ):
                selected.append((path, source.target / relative))
    return selected


def _find_write_ahead_log(database: Path) -> Path | None:
    """Return the write-ahead log of a SQLite database if it holds any data."""
    wal = database.with_name(database.name + "-wal")
    try:
        return wal if os.lstat(wal).st_size > 0 else None
    except (FileNotFoundError, NotADirectoryError):
        return None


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
    status = os.lstat(source)
    if kind == "file":
        return status.st_size, status.st_mtime_ns
    wal = _find_write_ahead_log(source)
    wal_mtime_ns = os.lstat(wal).st_mtime_ns if wal is not None else 0
    return None, max(status.st_mtime_ns, wal_mtime_ns)


def _is_same_mtime(source_ns: int, archived_ns: int, step_ns: int) -> bool:
    """Return whether ``archived_ns`` is ``source_ns`` stored in steps of ``step_ns``.

    A filesystem either truncates a time to its step or rounds it, so the
    stored time is the multiple of the step below or above the source time.
    """
    below_ns = source_ns - source_ns % step_ns
    if below_ns == source_ns:
        return archived_ns == source_ns
    return archived_ns in (below_ns, below_ns + step_ns)


def _is_unchanged(
    run: _Run, source: Path, destination: Path, kind: Literal["file", "sqlite"]
) -> bool:
    """Return whether the archived copy has the stamp of the source."""
    try:
        archived = os.lstat(destination)
    except (FileNotFoundError, NotADirectoryError):
        return False
    if not stat.S_ISREG(archived.st_mode):
        return False
    size, mtime_ns = _read_stamp(source, kind)
    if size is not None and size != archived.st_size:
        return False
    return _is_same_mtime(mtime_ns, archived.st_mtime_ns, run.mtime_step_ns)


def _copy(
    run: _Run, source: Path, destination: Path, kind: Literal["file", "sqlite"]
) -> bool:
    """Copy one file with mode 0600 and return whether a copy was needed.

    The file is written under a temporary name and then renamed, so an
    interrupted run never leaves a partial file under the final name.
    """
    if _is_unchanged(run, source, destination, kind):
        return False
    if run.dry_run:
        return True
    _prepare_dir(run, destination.parent)
    with _temporary_path(destination.parent) as temporary:
        if kind == "sqlite":
            mtime_ns = _snapshot_sqlite(source, temporary)
        else:
            mtime_ns = _copy_bytes(source, temporary)
        os.utime(temporary, ns=(mtime_ns, mtime_ns))
        os.replace(temporary, destination)
    if kind == "sqlite":
        # Log files that an earlier reader of the archived copy left behind
        # belong to the replaced snapshot and would corrupt the new one.
        for suffix in _SQLITE_COMPANION_SUFFIXES:
            destination.with_name(destination.name + suffix).unlink(missing_ok=True)
    return True


def _prepare_dir(run: _Run, directory: Path) -> None:
    """Make ``directory`` below the machine directory ready to receive a file.

    A missing directory is created with mode 0700. An existing one must not be
    a symlink, because a link would send the file outside the archive, and
    loses the temporary files that a killed run left in it.
    """
    if directory in run.prepared_dirs or directory == directory.parent:
        return
    _prepare_dir(run, directory.parent)
    try:
        mode = os.lstat(directory).st_mode
    except FileNotFoundError:
        directory.mkdir(mode=0o700, exist_ok=True)
    else:
        if stat.S_ISLNK(mode):
            raise OSError(f"{directory} in the archive is a symbolic link")
        _remove_stale_temporaries(directory)
    run.prepared_dirs.add(directory)


def _remove_stale_temporaries(directory: Path) -> None:
    """Delete the temporary files that a killed run left in ``directory``."""
    oldest_kept_s = time.time() - _STALE_TEMPORARY_AGE_S
    with os.scandir(directory) as entries:
        names = [entry.name for entry in entries]
    for name in names:
        if not name.startswith(_TEMPORARY_PREFIX):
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
def _temporary_path(directory: Path) -> Generator[Path, None, None]:
    """Yield an empty file with mode 0600 and delete what is left of it."""
    handle, name = tempfile.mkstemp(dir=directory, prefix=_TEMPORARY_PREFIX)
    os.close(handle)
    temporary = Path(name)
    try:
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)
        for suffix in _SQLITE_COMPANION_SUFFIXES:
            temporary.with_name(temporary.name + suffix).unlink(missing_ok=True)


def _copy_bytes(source: Path, temporary: Path, *, must_be_stable: bool = False) -> int:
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


def _read_sqlite_mode(database: Path) -> Literal["empty", "rollback", "wal"]:
    """Return the journal mode in the header of a SQLite database file."""
    descriptor = os.open(database, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with open(descriptor, "rb") as handle:
        header = handle.read(20)
    if not header:
        return "empty"
    if len(header) < 20 or not header.startswith(_SQLITE_HEADER):
        raise sqlite3.DatabaseError("file is not a SQLite database")
    is_wal = _SQLITE_WAL_VERSION in (header[18], header[19])
    return "wal" if is_wal else "rollback"


def _snapshot_sqlite(source: Path, temporary: Path) -> int:
    """Copy a SQLite database and return the modification time the copy matches.

    A database in write-ahead mode whose log is empty is complete in its one
    file. Its bytes are copied without SQLite touching its directory, and only
    the journal mode in the header of the copy is changed. Every
    other database is read through the SQLite backup API, which waits for a
    transaction to end and merges the log into the copy. SQLite may update the
    ``-shm`` index file next to a database that has a log. The database and
    its log are opened read-only and stay as they are.
    """
    mode = _read_sqlite_mode(source)
    if mode == "empty":
        return _copy_bytes(source, temporary)
    if mode == "wal" and _find_write_ahead_log(source) is None:
        mtime_ns = _copy_bytes(source, temporary, must_be_stable=True)
        _leave_write_ahead_mode(temporary)
        return mtime_ns
    _, mtime_ns = _read_stamp(source, "sqlite")
    deadline_s = time.monotonic() + _SQLITE_LOCK_TIMEOUT_S

    def stop_when_locked(status: int, remaining: int, total: int) -> None:
        is_locked = status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
        if is_locked and time.monotonic() > deadline_s:
            raise TimeoutError("the database stayed locked")

    read_only_uri = f"{source.as_uri()}?mode=ro"
    with (
        closing(
            sqlite3.connect(read_only_uri, uri=True, timeout=_SQLITE_LOCK_TIMEOUT_S)
        ) as reader,
        closing(sqlite3.connect(temporary)) as writer,
    ):
        reader.backup(writer, progress=stop_when_locked)
    _leave_write_ahead_mode(temporary)
    return mtime_ns


def _leave_write_ahead_mode(snapshot: Path) -> None:
    """Mark an archived database copy as a plain single-file database.

    A copy marked as write-ahead mode gets log files of its own the first time
    something opens it, and cannot be opened in a read-only archive.
    """
    with closing(sqlite3.connect(snapshot)) as connection:
        connection.execute("pragma journal_mode=delete")
